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
"""JEPA-GRPO Ray worker.

Extends ActorRolloutRefWorker with:
  - LLM-JEPA packed [Text; Code] forward (arXiv:2509.14252): a single
    forward pass through the LLM with a block-diagonal attention mask.
    The Code view is detached at the loss boundary so it acts as a target
    without needing an EMA target encoder.
  - Last-layer forward-hook embedding extraction (avoids
    ``output_hidden_states=True``'s cost of materialising hidden states
    for every layer in memory).
  - Optional predictor head (``JEPAPredictor``) for the full LLM-JEPA
    abstraction term. Off by default (k=0 → identity).
  - jepa_update() RPC: JEPA-only forward + backward + optimizer step.
"""

from __future__ import annotations

import contextlib
from typing import Optional

import torch
import torch.nn.functional as F
from tensordict import TensorDict

from verl.single_controller.base.decorator import Dispatch, make_nd_compute_dataproto_dispatch_fn, register
from verl.utils import tensordict_utils as tu
from verl.workers.engine_workers import ActorRolloutRefWorker

from verl.experimental.jepa_grpo.config_ray import JEPARayConfig
from verl.experimental.jepa_grpo.core_algos import lejepa_loss
from verl.experimental.jepa_grpo.packed_attention import (
    build_packed_input_and_mask,
    capture_last_layer_hidden,
    force_non_causal_attention,
)


class JEPAActorRolloutRefWorker(ActorRolloutRefWorker):
    """Extends ActorRolloutRefWorker with packed LLM-JEPA forward.

    The standard GRPO loss (update_actor) is unchanged.  A new ``jepa_update``
    RPC runs a separate backward + optimizer step for the LeJEPA loss,
    keeping the implementation self-contained without touching the FSDP
    engine internals.

    The EMA target encoder has been removed: the packed forward runs under
    live LoRA weights for both views, and the Code-side embeddings are
    detached at the loss boundary so they act as a target. SIGReg is the
    sole anti-collapse mechanism (LeJEPA Theorem 1).
    """

    # ------------------------------------------------------------------ init --
    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def init_model(self):
        super().init_model()
        # Initialised lazily on first jepa_init call so config is available.
        self.predictor = None
        self.jepa_cfg: Optional[JEPARayConfig] = None

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def jepa_init(self, jepa_cfg_dict: dict) -> None:
        """Initialise JEPA config and (optionally) the tied-weights predictor.

        The predictor is the paper-faithful design: it adds a ``[PRED]``
        special token to the tokenizer, resizes the LLM's embedding layer
        in place, and uses the LLM itself (no extra parameters) to compute
        ``Pred(Enc(Text))`` by running a forward over ``[Text; PRED × k]``
        and reading the last ``[PRED]`` token's hidden state.
        """
        self.jepa_cfg = JEPARayConfig(**jepa_cfg_dict)

        cfg = self.jepa_cfg
        if cfg.use_predictor and cfg.predictor_k > 0:
            from verl.experimental.jepa_grpo.predictor import JEPAPredictor

            self.predictor = JEPAPredictor(
                tokenizer=self.tokenizer,
                llm_module=self.actor.engine.module,
                k=cfg.predictor_k,
            )
        else:
            self.predictor = None

    # --------------------------------------------------------------- helpers --
    def _adapter_named_params(self):
        """Yield (name, param) for LoRA adapter parameters only."""
        module = self.actor.engine.module
        # FSDP wraps the module; unwrap to access peft internals.
        inner = getattr(module, "_fsdp_wrapped_module", module)
        for n, p in inner.named_parameters():
            if "lora_" in n:
                yield n, p

    def _last_layer(self) -> torch.nn.Module:
        """Return the last transformer decoder layer of the policy model."""
        module = self.actor.engine.module
        inner = getattr(module, "_fsdp_wrapped_module", module)
        # Handles Qwen2/LLaMA-style naming: model.model.layers or model.layers.
        try:
            return inner.model.model.layers[-1]
        except AttributeError:
            return inner.model.layers[-1]

    def _unwrapped_module(self) -> torch.nn.Module:
        """Return the policy module with any FSDP wrapping removed.

        Used for registering forward hooks (which need to fire on the actual
        layer, not on the FSDP wrapper).
        """
        module = self.actor.engine.module
        return getattr(module, "_fsdp_wrapped_module", module)

    @staticmethod
    def _per_row_dicts(
        input_ids: torch.Tensor,
        attn_mask: torch.Tensor,
        lengths: torch.Tensor,
        device: torch.device,
    ) -> list[dict]:
        """Convert a (B, L) padded batch into the list-of-dicts form expected
        by ``build_packed_input_and_mask``.

        Each row is left-aligned: real tokens at positions [0, length),
        padding at [length, L). The dict's ``seq_length`` carries the actual
        length (not the padded length).
        """
        out: list[dict] = []
        for b in range(input_ids.shape[0]):
            n = int(lengths[b].item())
            ids = input_ids[b, :n].to(device=device).view(-1)
            out.append({"input_ids": ids, "seq_length": n})
        return out

    # ------------------------------------------------ embedding extraction ---
    def _extract_embeddings(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        seq_lengths: torch.Tensor,
        use_ema: bool,
        requires_grad: bool,
    ) -> torch.Tensor:
        """Two-pass variant: kept for the A/B regression mode.

        Uses a forward hook on the last decoder layer — never
        ``output_hidden_states=True`` — so we never materialise hidden states
        for every layer in memory. The packed path (``_extract_packed_embeddings``)
        is the default at runtime; this method only runs when
        ``use_packed_forward=False`` or under ``compare_packed_vs_separate=True``.
        """
        # The ``use_ema`` flag is now a no-op (EMA was removed); kept as a
        # parameter for API symmetry with the packed path and the A/B mode.
        del use_ema
        mb = self.jepa_cfg.embed_micro_batch_size
        device = next(self.actor.engine.module.parameters()).device
        last_layer = self._last_layer()
        all_embs: list[torch.Tensor] = []

        for start in range(0, input_ids.shape[0], mb):
            ids = input_ids[start:start + mb].to(device)
            mask = attention_mask[start:start + mb].to(device)
            lens = seq_lengths[start:start + mb]

            grad_ctx = contextlib.nullcontext() if requires_grad else torch.no_grad()
            with grad_ctx, \
                    torch.autocast(device_type="cuda", dtype=torch.bfloat16), \
                    capture_last_layer_hidden(last_layer) as slot:
                self.actor.engine.module(
                    input_ids=ids,
                    attention_mask=mask,
                    use_cache=False,
                )
            last_h = slot["hidden"]
            assert last_h is not None, "last-layer hook did not fire"
            last_h = last_h.float()  # (B, T, d)
            B = ids.shape[0]
            last_pos = (lens - 1).to(device)
            embs = last_h[torch.arange(B, device=device), last_pos, :]
            embs = F.normalize(embs, dim=-1)
            all_embs.append(embs)

        return torch.cat(all_embs, dim=0)

    def _extract_packed_embeddings(
        self,
        cot_input_ids: torch.Tensor,
        cot_attn_mask: torch.Tensor,
        cot_lengths: torch.Tensor,
        code_input_ids: torch.Tensor,
        code_attn_mask: torch.Tensor,
        code_lengths: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Packed [Text; Code] forward with a block-diagonal attention mask.

        Returns:
            enc_q_cot:  (N, d) L2-normalised Text embeddings, grad-enabled
            enc_a_code: (N, d) L2-normalised Code embeddings, grad-enabled
                        (caller must ``.detach()`` at the loss boundary)
        """
        cfg = self.jepa_cfg
        mb = cfg.embed_micro_batch_size
        device = next(self.actor.engine.module.parameters()).device
        pad_id = int(self.tokenizer.pad_token_id or 0)
        last_layer = self._last_layer()

        all_text_embs: list[torch.Tensor] = []
        all_code_embs: list[torch.Tensor] = []

        for start in range(0, cot_input_ids.shape[0], mb):
            cot_ids = cot_input_ids[start:start + mb]
            cot_lens = cot_lengths[start:start + mb]
            code_ids = code_input_ids[start:start + mb]
            code_lens = code_lengths[start:start + mb]

            cot_dicts = self._per_row_dicts(cot_ids, None, cot_lens, device)
            code_dicts = self._per_row_dicts(code_ids, None, code_lens, device)

            packed = build_packed_input_and_mask(
                pair_cot_encoded=cot_dicts,
                pair_code_encoded=code_dicts,
                pad_id=pad_id,
                device=device,
            )
            input_ids = packed["input_ids"]
            attn_mask_4d = packed["attn_mask_4d"]
            text_last_idx = packed["text_last_idx"]
            code_last_idx = packed["code_last_idx"]

            # Run the model. We disable the implicit causal flag (it would
            # otherwise also block legitimate past-key attention across the
            # pack boundary) and rely on the explicit 4D additive mask for
            # within-view causality + cross-view blocking.
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16), \
                    force_non_causal_attention(self._unwrapped_module()), \
                    capture_last_layer_hidden(last_layer) as slot:
                self.actor.engine.module(
                    input_ids=input_ids,
                    attention_mask=attn_mask_4d,
                    use_cache=False,
                )

            last_h = slot["hidden"]
            assert last_h is not None, "last-layer hook did not fire"
            last_h = last_h.float()  # (B, T, d)
            B = last_h.shape[0]
            ar = torch.arange(B, device=device)
            text_e = last_h[ar, text_last_idx, :]
            code_e = last_h[ar, code_last_idx, :]
            all_text_embs.append(F.normalize(text_e, dim=-1))
            all_code_embs.append(F.normalize(code_e, dim=-1))

        enc_q_cot = torch.cat(all_text_embs, dim=0)
        enc_a_code = torch.cat(all_code_embs, dim=0)
        return enc_q_cot, enc_a_code

    def _predictor_forward(
        self,
        cot_input_ids: torch.Tensor,
        cot_attn_mask: torch.Tensor,
        cot_lengths: torch.Tensor,
    ) -> torch.Tensor:
        """Tied-weights predictor forward.

        For each row, appends ``k`` ``[PRED]`` tokens to the (padded) Text
        input and runs the LLM; takes the last-layer hidden state at the
        last ``[PRED]`` token position. That hidden state is
        ``Pred(Enc(Text))`` — paper-faithful tied-weights design with zero
        extra parameters.

        Returns:
            (N, d) L2-normalised ``Pred(Enc(Text))`` embeddings.
        """
        cfg = self.jepa_cfg
        mb = cfg.embed_micro_batch_size
        device = next(self.actor.engine.module.parameters()).device
        k = cfg.predictor_k
        pred_token_id = self.predictor.pred_token_id
        last_layer = self._last_layer()

        all_preds: list[torch.Tensor] = []

        for start in range(0, cot_input_ids.shape[0], mb):
            ids = cot_input_ids[start:start + mb].to(device)     # (mb, L_cot)
            mask = cot_attn_mask[start:start + mb].to(device)    # (mb, L_cot)

            B = ids.shape[0]
            # Append k [PRED] tokens. The standard 2D padding mask is
            # extended with ones (the [PRED] tokens are always real, never
            # pad).
            pred_block = torch.full(
                (B, k), pred_token_id, dtype=ids.dtype, device=device,
            )
            extended_ids = torch.cat([ids, pred_block], dim=1)   # (mb, L_cot+k)
            extended_mask = torch.cat(
                [
                    mask,
                    torch.ones(
                        (B, k), dtype=mask.dtype, device=device,
                    ),
                ],
                dim=1,
            )                                                   # (mb, L_cot+k)

            # Run the LLM + capture the last layer's hidden state. We do
            # NOT pass ``output_hidden_states=True`` (deliberate — see
            # ``capture_last_layer_hidden``).
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16), \
                    capture_last_layer_hidden(last_layer) as slot:
                self.actor.engine.module(
                    input_ids=extended_ids,
                    attention_mask=extended_mask,
                    use_cache=False,
                )

            last_h = slot["hidden"]
            assert last_h is not None, "last-layer hook did not fire"
            last_h = last_h.float()                             # (mb, L_cot+k, d)
            # The last [PRED] token sits at position L_cot + k - 1, which
            # is the very last position of the extended sequence.
            pred_enc = last_h[:, -1, :]                          # (mb, d)
            all_preds.append(F.normalize(pred_enc, dim=-1))

        return torch.cat(all_preds, dim=0)

    # --------------------------------------------------------- JEPA update ---
    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def jepa_update(self, data: TensorDict) -> TensorDict:
        """Run a JEPA-only forward + backward + optimizer step.

        Args:
            data: TensorDict with keys:
                cot_input_ids  (N, L_cot)   — CoT prompt token ids (padded)
                cot_attn_mask  (N, L_cot)   — CoT attention mask
                cot_lengths    (N,)          — actual CoT sequence lengths
                code_input_ids (N, L_code)  — Code prompt+response token ids
                code_attn_mask (N, L_code)  — Code attention mask
                code_lengths   (N,)         — actual Code sequence lengths
                  where N = number of valid (cot_correct AND code_correct) pairs

        Returns:
            TensorDict with JEPA training metrics.
        """
        assert self.jepa_cfg is not None, "Call jepa_init() before jepa_update()"

        n_pairs = data["cot_input_ids"].shape[0]
        if n_pairs < self.jepa_cfg.min_valid_pairs:
            return TensorDict(
                {"jepa/skipped": torch.tensor(1.0),
                 "jepa/n_valid_pairs": torch.tensor(float(n_pairs))},
                batch_size=[],
            )

        engine = self.actor.engine
        cfg = self.jepa_cfg

        with engine.train_mode():
            engine.optimizer_zero_grad()

            if cfg.use_packed_forward:
                enc_q_cot, enc_a_code = self._extract_packed_embeddings(
                    data["cot_input_ids"], data["cot_attn_mask"], data["cot_lengths"],
                    data["code_input_ids"], data["code_attn_mask"], data["code_lengths"],
                )
            else:
                # Two-pass fallback. ``use_ema`` is now a no-op; both passes
                # use the live LoRA weights.
                enc_q_cot = self._extract_embeddings(
                    data["cot_input_ids"], data["cot_attn_mask"], data["cot_lengths"],
                    use_ema=False, requires_grad=True,
                )
                enc_a_code = self._extract_embeddings(
                    data["code_input_ids"], data["code_attn_mask"], data["code_lengths"],
                    use_ema=False, requires_grad=False,
                )

            # Optional A/B regression: run the other path and compare losses.
            extra_metrics: dict[str, float] = {}
            if cfg.compare_packed_vs_separate:
                # The other path's embeddings are *only* used for loss
                # comparison; we do not backpropagate them.
                with torch.no_grad():
                    if cfg.use_packed_forward:
                        enc_q_cot_sep = self._extract_embeddings(
                            data["cot_input_ids"], data["cot_attn_mask"], data["cot_lengths"],
                            use_ema=False, requires_grad=False,
                        )
                        enc_a_code_sep = self._extract_embeddings(
                            data["code_input_ids"], data["code_attn_mask"], data["code_lengths"],
                            use_ema=False, requires_grad=False,
                        )
                    else:
                        enc_q_cot_sep, enc_a_code_sep = self._extract_packed_embeddings(
                            data["cot_input_ids"], data["cot_attn_mask"], data["cot_lengths"],
                            data["code_input_ids"], data["code_attn_mask"], data["code_lengths"],
                        )
                    pool_sep = torch.cat([enc_q_cot_sep, enc_a_code_sep], dim=0)
                    loss_sep, _ = lejepa_loss(
                        enc_q_cot=enc_q_cot_sep,
                        enc_a_code=enc_a_code_sep,
                        all_embeddings=pool_sep,
                        lambda_=cfg.sigreg_lambda,
                        M=cfg.n_projections,
                        t_min=cfg.t_min,
                        t_max=cfg.t_max,
                        s=cfg.epps_pulley_s,
                    )
                    extra_metrics["jepa/loss_separate"] = float(loss_sep.detach().cpu())

            # Optional predictor head on the Text side. When k=0 the
            # predictor is the identity (no extra forward) and the Text
            # side flows through unchanged. When k>0 we run a separate
            # tied-weights forward over [Text; PRED × k] and take the
            # last [PRED] token's hidden state as Pred(Enc(Text)).
            enc_q_cot_for_loss = enc_q_cot
            if self.predictor is not None and cfg.predictor_k > 0:
                enc_q_cot_for_loss = self._predictor_forward(
                    data["cot_input_ids"], data["cot_attn_mask"], data["cot_lengths"]
                )

            # -- LeJEPA loss --
            # The Code side is detached at the loss boundary so it acts as a
            # fixed target — under packed forward, gradients would otherwise
            # flow through the live LoRA on both views.
            enc_a_code_target = enc_a_code.detach()
            all_pool = torch.cat([enc_q_cot_for_loss, enc_a_code_target], dim=0)
            loss, jepa_metrics = lejepa_loss(
                enc_q_cot=enc_q_cot_for_loss,
                enc_a_code=enc_a_code_target,
                all_embeddings=all_pool,
                lambda_=cfg.sigreg_lambda,
                M=cfg.n_projections,
                t_min=cfg.t_min,
                t_max=cfg.t_max,
                s=cfg.epps_pulley_s,
            )

            scaled_loss = cfg.alpha * loss
            scaled_loss.backward()
            grad_norm = engine.optimizer_step()

        out = {
            "jepa/lejepa_loss": torch.tensor(loss.detach().item()),
            "jepa/n_valid_pairs": torch.tensor(float(n_pairs)),
            "jepa/skipped": torch.tensor(0.0),
            "jepa/grad_norm": torch.tensor(float(grad_norm) if grad_norm is not None else 0.0),
        }
        for k, v in extra_metrics.items():
            out[k] = torch.tensor(float(v))
        out.update({f"jepa/{k}": torch.tensor(float(v)) for k, v in jepa_metrics.items()})
        return TensorDict(out, batch_size=[])

    # --------------------------------------------------- predictor checkpoint --
    def jepa_save_state(self) -> dict:
        """Return the predictor state for inclusion in a checkpoint.

        The paper-faithful tied-weights predictor is **parameter-free** —
        its only trainable parameters are the LLM's own (saved with the
        policy checkpoint) and the ``[PRED]`` token's embedding row (also
        part of the LLM's embedding). Nothing predictor-specific to save
        beyond the ``pred_token_id`` (an integer, derived from the
        tokenizer).
        """
        if self.predictor is None or self.predictor.k == 0:
            return {}
        return {
            "k": int(self.predictor.k),
            "pred_token_id": int(self.predictor.pred_token_id),
        }

    def jepa_load_state(self, state: dict) -> None:
        """Load the predictor state. The tied-weights predictor has nothing
        to load besides ``k`` and the ``[PRED]`` token id, both of which
        are re-derived from the tokenizer at ``jepa_init`` time.

        The ``[PRED]`` token's embedding row is restored automatically as
        part of the LLM's embedding checkpoint (since we resized it in
        ``jepa_init``).
        """
        if not state:
            if self.predictor is not None and self.predictor.k > 0:
                import logging
                logging.getLogger(__name__).warning(
                    "jepa_load_state: checkpoint has no predictor state but predictor "
                    "is configured; [PRED] token's embedding will be re-initialised "
                    "from the LLM checkpoint's embedding row."
                )
            return
        # Nothing else to do — the [PRED] token's embedding is part of the
        # LLM's embedding layer and is restored by the standard
        # checkpoint-loading path. k and pred_token_id are re-derived
        # from the tokenizer in jepa_init.
        return
