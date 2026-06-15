# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Optional predictor head for the LLM-JEPA "abstraction capabilities" term.

Reference: LLM-JEPA (arXiv:2509.14252) §Encoder. The full objective is

    L = (1 - λ) * d( Pred(Enc(Text)), Enc(Code) ) + λ * SIGReg(Enc(pool))

In our default configuration ``k == 0`` so ``Pred`` is the identity, which
collapses to the alignment loss we already use. Setting ``k > 0`` recovers
the small learnable predictor: ``k`` PRED tokens cross-attend to Enc(Text)
through ``n_layers`` layers, then are averaged and projected back to ``d``.

The predictor is a separate ``nn.Module`` and is **not** part of the vLLM-
loaded policy checkpoint. Its state dict is saved/loaded alongside the LoRA
adapter under a dedicated key.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class JEPAPredictor(nn.Module):
    """k-token predictor on Enc(Text). ``k=0`` is a fast-path identity.

    Args:
        d: input embedding dim (matches the LLM's hidden_size).
        d_pred: predictor hidden dim; defaults to ``d``.
        k: number of learnable PRED tokens. ``0`` → identity (no params,
            no compute, no gradient).
        n_layers: number of (cross-attn + self-attn + FFN) layers. Used only
            when ``k > 0``.
        n_heads: number of attention heads per layer.
        dropout: dropout rate.
    """

    def __init__(
        self,
        d: int,
        d_pred: int | None = None,
        k: int = 0,
        n_layers: int = 2,
        n_heads: int = 8,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.d = int(d)
        self.d_pred = int(d_pred) if d_pred is not None else self.d
        self.k = int(k)
        self.n_layers = max(1, int(n_layers))
        self.n_heads = int(n_heads)

        if self.k == 0:
            # Identity — no learnable parameters, no compute.
            return

        # Project Enc(Text) (d) into the predictor's working dim (d_pred) so
        # the cross-attention keys/values have the same dim as the PRED tokens.
        self.in_proj = nn.Linear(self.d, self.d_pred)

        # Learnable PRED tokens, initialised small.
        self.pred_tokens = nn.Parameter(
            torch.randn(self.k, self.d_pred) * (1.0 / (self.d_pred ** 0.5))
        )

        # Stack of (cross-attn + self-attn + FFN) blocks.
        self.layers = nn.ModuleList()
        for _ in range(self.n_layers):
            self.layers.append(
                nn.ModuleDict(
                    {
                        "norm1": nn.LayerNorm(self.d_pred),
                        "cross_attn": nn.MultiheadAttention(
                            self.d_pred, self.n_heads, dropout=dropout, batch_first=True
                        ),
                        "norm2": nn.LayerNorm(self.d_pred),
                        "self_attn": nn.MultiheadAttention(
                            self.d_pred, self.n_heads, dropout=dropout, batch_first=True
                        ),
                        "norm3": nn.LayerNorm(self.d_pred),
                        "ffn": nn.Sequential(
                            nn.Linear(self.d_pred, 4 * self.d_pred),
                            nn.GELU(),
                            nn.Dropout(dropout),
                            nn.Linear(4 * self.d_pred, self.d_pred),
                        ),
                    }
                )
            )

        self.out_proj = nn.Linear(self.d_pred, self.d)

    # ------------------------------------------------------------------ API --
    def forward(self, enc_q_cot: torch.Tensor) -> torch.Tensor:
        """Apply predictor to Enc(Text).

        Args:
            enc_q_cot: (B, d) Text-side embedding from the LLM's last layer.

        Returns:
            (B, d) predicted embedding for the Code side. If ``k=0``, returns
            ``enc_q_cot`` unchanged.
        """
        if self.k == 0:
            return enc_q_cot

        B = enc_q_cot.shape[0]
        # Context (length-1 sequence) for cross-attention: (B, 1, d_pred).
        ctx = self.in_proj(enc_q_cot).unsqueeze(1)
        # PRED tokens broadcast over the batch: (B, k, d_pred).
        x = self.pred_tokens.unsqueeze(0).expand(B, -1, -1).contiguous()

        # Causal mask over the k PRED tokens (upper-triangular True = blocked).
        causal = torch.triu(
            torch.ones(self.k, self.k, device=x.device, dtype=torch.bool),
            diagonal=1,
        )

        for layer in self.layers:
            # Cross-attention: PRED attends to context.
            h = layer["norm1"](x)
            h, _ = layer["cross_attn"](h, ctx, ctx, need_weights=False)
            x = x + h

            # Causal self-attention over PRED tokens.
            h = layer["norm2"](x)
            h, _ = layer["self_attn"](h, h, h, attn_mask=causal, need_weights=False)
            x = x + h

            # FFN.
            x = x + layer["ffn"](layer["norm3"](x))

        # Mean over the k PRED tokens: (B, d_pred) → (B, d).
        x = x.mean(dim=1)
        return self.out_proj(x)
