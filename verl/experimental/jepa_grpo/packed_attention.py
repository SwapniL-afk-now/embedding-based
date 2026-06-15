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
"""LLM-JEPA packing utilities for JEPA-GRPO.

Implements the LLM-JEPA encoder invocation pattern (arXiv:2509.14252):
pack the CoT (Text) view and the Code view into a single context window
per row, with an additive block-diagonal attention mask that allows
within-view causal attention but blocks cross-view attention. One forward
pass through the LLM produces both embeddings.

Provides:
    build_packed_input_and_mask  — builds the packed input + 4D additive mask
    force_non_causal_attention   — context manager: turn off HF's is_causal flag
    capture_last_layer_hidden    — context manager: forward hook on the last
                                   decoder layer (avoids materialising hidden
                                   states for every layer, which is what
                                   ``output_hidden_states=True`` would do)

Scope:
    The Ray/FSDP path in ``worker.py`` uses these utilities for the JEPA
    forward. The single-GPU path (``trainer.py``) is unchanged in this
    revision and still uses two separate forward passes; porting it is a
    follow-up.
"""
from __future__ import annotations

import contextlib
from typing import Iterator

import torch


@contextlib.contextmanager
def force_non_causal_attention(model: torch.nn.Module) -> Iterator[None]:
    """Temporarily set ``is_causal = False`` on every submodule that has it.

    Required because the packed sequence is **not** causally structured:
    within each view it is causal, but a Code token at position i may legally
    attend to a Text token at position j < i (in the code-prefix portion) —
    no, actually it cannot, by construction. But because the LLM's built-in
    causal flag would otherwise also block a Text token at position i from
    attending to its own past Text tokens, we keep per-view causality in the
    *mask* and disable the model's implicit causal flag.

    The HF ``_flash_attention_forward`` (transformers ≥ 4.40) honours the
    ``is_causal`` attribute on the attention module, so toggling it off is
    the supported way to opt out of implicit causal masking.
    """
    saved: list[tuple[torch.nn.Module, bool]] = []
    for module in model.modules():
        cur = getattr(module, "is_causal", None)
        if cur is None:
            continue
        saved.append((module, cur))
        module.is_causal = False
    try:
        yield
    finally:
        for module, val in saved:
            module.is_causal = val


@contextlib.contextmanager
def capture_last_layer_hidden(
    layer_module: torch.nn.Module,
) -> Iterator[dict[str, torch.Tensor | None]]:
    """Forward-hook context manager: capture the last decoder layer's output.

    This is a deliberate replacement for ``output_hidden_states=True`` in the
    HuggingFace model call. The latter materialises a hidden-state tensor for
    **every** layer in memory (B, T, n_layers, d) and we only need the last.
    A forward hook on the last decoder layer captures exactly the (B, T, d)
    tensor we want, with no extra memory cost beyond the final layer itself.

    Args:
        layer_module: the last transformer decoder layer of the policy model.

    Yields:
        A dict with a single ``"hidden"`` key. After the ``with`` block exits
        (i.e. the forward has run), read ``slot["hidden"]`` to obtain the
        (B, T, d) hidden state at the layer's output.
    """
    slot: dict[str, torch.Tensor | None] = {"hidden": None}

    def _hook(_module, _inputs, output):
        # Transformer layer output is a tuple whose first element is the
        # hidden states. Some custom layers may return a plain tensor — be
        # defensive.
        slot["hidden"] = output[0] if isinstance(output, tuple) else output

    handle = layer_module.register_forward_hook(_hook)
    try:
        yield slot
    finally:
        handle.remove()


def build_packed_input_and_mask(
    pair_cot_encoded: list[dict],
    pair_code_encoded: list[dict],
    pad_id: int,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """Pack [TEXT_b ; CODE_b] per row with a 4D block-diagonal attention mask.

    Layout (per row b):
        positions [0, L_text)             : Text view (left-aligned real tokens
                                            at [0, text_lengths[b]), pad at the
                                            right end of the view)
        positions [L_text, L_text+L_code) : Code view (left-aligned real tokens
                                            at [0, code_lengths[b]))

    The 4D additive mask is (B, 1, T, T) with ``0.0`` for allowed attention
    and ``-inf`` for blocked. Three logical layers:
        1. Within-view causality: token i can attend to j <= i in its own view.
        2. Padding: keys past ``text_lengths[b]`` or ``code_lengths[b]`` are -inf.
        3. Cross-view: text queries cannot attend to code keys and vice versa.

    Args:
        pair_cot_encoded: list of dicts each with keys
            ``input_ids`` (shape (1, L_text_var)) and ``seq_length`` (int, the
            actual number of real text tokens).
        pair_code_encoded: same shape for the Code view.
        pad_id: token id used to pad.
        device: device for the output tensors.

    Returns:
        dict with:
            input_ids:     (B, T) long, T = L_text + L_code
            text_lengths:  (B,) long
            code_lengths:  (B,) long
            attn_mask_4d:  (B, 1, T, T) float
            text_last_idx: (B,) long — index of last non-pad text token per row
            code_last_idx: (B,) long — index of last non-pad code token per row
    """
    B = len(pair_cot_encoded)
    if B == 0:
        empty_long = torch.zeros((0,), dtype=torch.long, device=device)
        empty_f = torch.zeros((0, 1, 0, 0), dtype=torch.float32, device=device)
        return {
            "input_ids": torch.zeros((0, 0), dtype=torch.long, device=device),
            "text_lengths": empty_long.clone(),
            "code_lengths": empty_long.clone(),
            "attn_mask_4d": empty_f.clone(),
            "text_last_idx": empty_long.clone(),
            "code_last_idx": empty_long.clone(),
        }
    assert B == len(pair_code_encoded), "cot/code lists must have equal length"

    L_text = max(int(item["seq_length"]) for item in pair_cot_encoded)
    L_code = max(int(item["seq_length"]) for item in pair_code_encoded)
    T = L_text + L_code

    # ----- input_ids and lengths --------------------------------------------
    input_ids = torch.full((B, T), pad_id, dtype=torch.long, device=device)
    text_lengths = torch.zeros((B,), dtype=torch.long, device=device)
    code_lengths = torch.zeros((B,), dtype=torch.long, device=device)

    for b in range(B):
        t_ids = pair_cot_encoded[b]["input_ids"].to(device=device).view(-1)
        n_t = int(pair_cot_encoded[b]["seq_length"])
        input_ids[b, :n_t] = t_ids[:n_t]
        text_lengths[b] = n_t

        c_ids = pair_code_encoded[b]["input_ids"].to(device=device).view(-1)
        n_c = int(pair_code_encoded[b]["seq_length"])
        input_ids[b, L_text:L_text + n_c] = c_ids[:n_c]
        code_lengths[b] = n_c

    text_last_idx = text_lengths - 1                 # last real text token
    code_last_idx = L_text + code_lengths - 1        # last real code token

    # ----- 4D block-diagonal additive attention mask -----------------------
    # Build per-row block mask of shape (B, T, T) bool; True = blocked.
    # Allocate input mask in fp32 (the smallest dtype that holds -inf cleanly
    # without becoming NaN under subtraction; we use the standard -inf value).
    neg_inf = float("-inf")

    i_idx = torch.arange(T, device=device).unsqueeze(1)   # (T, 1) — query index
    j_idx = torch.arange(T, device=device).unsqueeze(0)   # (1, T) — key index

    # 1. Cross-view blocking (constant across batch and per-row lengths).
    cross_view = torch.zeros((T, T), dtype=torch.bool, device=device)
    cross_view[:L_text, L_text:] = True   # text queries → code keys
    cross_view[L_text:, :L_text] = True   # code queries → text keys

    # 2. Within-view causal: future keys are blocked (j > i within view).
    text_causal = (j_idx[:, :L_text] > i_idx[:L_text, :])  # (L_text, L_text)
    code_causal = (j_idx[:, L_text:] > i_idx[L_text:, :])  # (L_code, L_code)

    # 3. Per-row pad-key blocking: real text occupies [0, n_text); text pad is
    #    [n_text, L_text); real code is [L_text, L_text+n_code); code pad is
    #    [L_text+n_code, T). Pad positions are -inf as keys for every query.
    j_range = torch.arange(T, device=device).unsqueeze(0)  # (1, T)
    text_pad_key = (j_range >= text_lengths.unsqueeze(1)) & (j_range < L_text)
    code_pad_key = j_range >= (L_text + code_lengths).unsqueeze(1)
    pad_key = text_pad_key | code_pad_key                   # (B, T)

    # Combine. ``block`` is (B, T, T) bool.
    block = torch.zeros((B, T, T), dtype=torch.bool, device=device)
    block |= cross_view.unsqueeze(0)                        # (1, T, T) → (B, T, T)
    block[:, :L_text, :L_text] |= text_causal               # text ↔ text
    block[:, L_text:, L_text:] |= code_causal               # code ↔ code
    block |= pad_key.unsqueeze(1)                           # (B, 1, T) → (B, T, T)

    attn_mask_4d = torch.where(block, neg_inf, 0.0).to(torch.float32).unsqueeze(1)

    return {
        "input_ids": input_ids,
        "text_lengths": text_lengths,
        "code_lengths": code_lengths,
        "attn_mask_4d": attn_mask_4d,
        "text_last_idx": text_last_idx,
        "code_last_idx": code_last_idx,
    }
