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
"""Paper-faithful tied-weights predictor for LLM-JEPA.

Reference: LLM-JEPA paper (arXiv:2509.14252) §3.1, "The predictor":

    "By introducing a special token [PRED] at the end of a given input,
    we allow for further nonlinear processing of the input hereby producing
    Pred(·) at the final embedding of the last layer. By reusing the
    internal weights of the LLM for the prediction task, we greatly reduce
    the training overhead and architectural design choices. Practically, we
    append k ∈ {0, . . . , K} predictor tokens to an input prompt and use
    the embedding of the last predictor token to be Pred(Enc(·)). When
    k = 0, the predictor is trivial, i.e., Pred(x) = x."

This module is **parameter-free** (no learnable parameters of its own).
The ``[PRED]`` token's embedding is part of the LLM's own embedding layer
— that is the "tied weights" property. When ``k = 0`` the predictor is
identity and ``forward`` must not be called; the caller is expected to use
``enc_q_cot`` directly.
"""
from __future__ import annotations

import torch
import torch.nn as nn

# Special token string used by the paper. Added to the tokenizer on
# instantiation (when k > 0).
PRED_TOKEN_STR = "[PRED]"


class JEPAPredictor(nn.Module):
    """Tied-weights LLM-JEPA predictor. Parameter-free by design.

    Args:
        tokenizer: the HuggingFace tokenizer of the policy LLM. We add
            ``[PRED]`` as a special token (when ``k > 0``) and read back
            its integer id.
        llm_module: the policy LLM module (``actor.engine.module``). We
            resize its input embedding in place to accommodate the new
            token. Under FSDP, the underlying embedding tensor is the one
            that grows; FSDP picks up the new shape on the next forward.
        k: number of ``[PRED]`` tokens to append (``0`` → identity).
    """

    def __init__(
        self,
        tokenizer,
        llm_module: nn.Module,
        k: int = 0,
    ) -> None:
        super().__init__()
        self.k = int(k)
        self.tokenizer = tokenizer
        self.llm = llm_module

        if self.k == 0:
            # Identity — no extra tokens, no embedding resize.
            self.pred_token_id = None
            return

        # Add [PRED] as a special token. ``add_special_tokens`` returns the
        # number of NEW tokens added (0 if [PRED] was already present).
        num_added = tokenizer.add_special_tokens(
            {"additional_special_tokens": [PRED_TOKEN_STR]}
        )
        if num_added > 0:
            # Resize the LLM's embedding layer. ``mean_resizing=True``
            # initialises the new rows to the column-wise mean of the
            # existing rows — a sensible starting point for the [PRED]
            # embedding that avoids scale shock on the first step.
            llm_module.resize_token_embeddings(len(tokenizer), mean_resizing=True)

        self.pred_token_id = tokenizer.convert_tokens_to_ids(PRED_TOKEN_STR)

    # ------------------------------------------------------------------ API --
    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Run the tied-weights predictor.

        Appends ``k`` ``[PRED]`` tokens to each row of ``input_ids`` and
        runs the LLM; returns the last-layer hidden state at the last
        ``[PRED]`` token position. That hidden state is ``Pred(Enc(Text))``.

        Args:
            input_ids: (B, L) Text input token ids.
            attention_mask: (B, L) 2D padding mask for the Text input.

        Returns:
            (B, d) ``Pred(Enc(Text))`` — the predictor's output embedding,
            L2-normalised on dim=-1.

        Raises:
            RuntimeError: if called when ``k == 0``. The identity path
                must be handled by the caller (use ``enc_q_cot`` directly).
        """
        if self.k == 0:
            raise RuntimeError(
                "JEPAPredictor.forward must not be called when k=0. "
                "Caller should use the identity (enc_q_cot) directly."
            )

        # Local import to avoid a circular dep with packed_attention at
        # module-import time.
        from verl.experimental.jepa_grpo.packed_attention import (
            capture_last_layer_hidden,
        )

        B, L = input_ids.shape
        device = input_ids.device
        dtype = input_ids.dtype

        # Append k [PRED] tokens. Standard left-alignment: real tokens at
        # [0, L), [PRED] × k at [L, L+k). The 2-D padding mask is extended
        # with ones (the [PRED] tokens are always real, never padding).
        pred_block = torch.full(
            (B, self.k), self.pred_token_id, dtype=dtype, device=device,
        )
        extended_input = torch.cat([input_ids, pred_block], dim=1)   # (B, L+k)
        extended_mask = torch.cat(
            [
                attention_mask,
                torch.ones(
                    (B, self.k),
                    dtype=attention_mask.dtype,
                    device=device,
                ),
            ],
            dim=1,
        )                                                            # (B, L+k)

        # Resolve the last decoder layer (handles FSDP wrapping). This
        # matches the worker's `_last_layer` helper exactly.
        inner = getattr(self.llm, "_fsdp_wrapped_module", self.llm)
        try:
            last_layer = inner.model.model.layers[-1]
        except AttributeError:
            last_layer = inner.model.layers[-1]

        # Forward + capture. We do NOT pass ``output_hidden_states=True``:
        # the forward hook on the last layer is the deliberate replacement
        # for the all-layers materialisation cost.
        with capture_last_layer_hidden(last_layer) as slot:
            self.llm(
                input_ids=extended_input,
                attention_mask=extended_mask,
                use_cache=False,
            )

        last_h = slot["hidden"]
        assert last_h is not None, "last-layer hook did not fire"
        last_h = last_h.float()                                      # (B, L+k, d)

        # The last [PRED] token sits at position L + k - 1, which is the
        # very last position of the extended sequence.
        pred_enc = last_h[:, -1, :]                                   # (B, d)
        return torch.nn.functional.normalize(pred_enc, dim=-1)
