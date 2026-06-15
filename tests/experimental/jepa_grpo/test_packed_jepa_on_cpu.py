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
"""Tests for the LLM-JEPA packing utilities and predictor head.

Covers:
    1. Mask construction (within-view causal, padding, cross-view blocking).
    2. Last-index extraction (text_last_idx, code_last_idx).
    3. force_non_causal_attention context manager (toggle + restore).
    4. capture_last_layer_hidden context manager (no leak after exit).
    5. JEPAPredictor identity when k=0; shape and gradient flow when k>0.
    6. End-to-end LeJEPA loss on a tiny synthetic example (no model).
"""
from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F

from verl.experimental.jepa_grpo.packed_attention import (
    build_packed_input_and_mask,
    capture_last_layer_hidden,
    force_non_causal_attention,
)
from verl.experimental.jepa_grpo.predictor import JEPAPredictor


# ---------------------------------------------------------------- mask tests --

def _to_pair_dicts(input_ids: torch.Tensor, lengths: torch.Tensor) -> list[dict]:
    return [
        {"input_ids": input_ids[b, : int(lengths[b].item())], "seq_length": int(lengths[b].item())}
        for b in range(input_ids.shape[0])
    ]


def test_pack_input_layout_left_aligned():
    """input_ids[b, :n_text] = text tokens, [L_text:L_text+n_code] = code."""
    cot_ids = torch.tensor([[10, 11, 12, 13, 0]], dtype=torch.long)   # 4 real + 1 pad
    code_ids = torch.tensor([[20, 21, 0, 0]], dtype=torch.long)      # 2 real + 2 pad
    cot_lens = torch.tensor([4])
    code_lens = torch.tensor([2])
    pad_id = 0

    cot_dicts = _to_pair_dicts(cot_ids, cot_lens)
    code_dicts = _to_pair_dicts(code_ids, code_lens)

    packed = build_packed_input_and_mask(
        pair_cot_encoded=cot_dicts,
        pair_code_encoded=code_dicts,
        pad_id=pad_id,
        device=cot_ids.device,
    )

    # L_text = 4 (max real len), L_code = 2, T = 6
    assert packed["input_ids"].shape == (1, 6)
    assert torch.equal(packed["input_ids"][0, :4], torch.tensor([10, 11, 12, 13]))
    assert torch.equal(packed["input_ids"][0, 4:6], torch.tensor([20, 21]))
    # Last indices
    assert packed["text_last_idx"].tolist() == [3]
    assert packed["code_last_idx"].tolist() == [4 + 1]  # L_text + n_code - 1
    assert packed["text_lengths"].tolist() == [4]
    assert packed["code_lengths"].tolist() == [2]


def test_pack_within_view_causal():
    """Within text: j > i is blocked; j <= i is allowed (where j is a real key)."""
    cot_ids = torch.tensor([[1, 2, 3]], dtype=torch.long)
    code_ids = torch.tensor([[4, 5]], dtype=torch.long)
    cot_lens = torch.tensor([3])
    code_lens = torch.tensor([2])
    packed = build_packed_input_and_mask(
        _to_pair_dicts(cot_ids, cot_lens),
        _to_pair_dicts(code_ids, code_lens),
        pad_id=0, device=cot_ids.device,
    )
    m = packed["attn_mask_4d"][0, 0]  # (T, T) = (5, 5)
    # Text query i=0: allowed keys j=0 only; j=1,2 are future → -inf.
    assert m[0, 0] == 0.0
    assert torch.isinf(m[0, 1]) and m[0, 1] < 0
    assert torch.isinf(m[0, 2]) and m[0, 2] < 0
    # Text query i=2: allowed j in {0,1,2}; j=3,4 (code) → -inf.
    assert m[2, 0] == 0.0 and m[2, 1] == 0.0 and m[2, 2] == 0.0
    assert torch.isinf(m[2, 3]) and m[2, 3] < 0
    assert torch.isinf(m[2, 4]) and m[2, 4] < 0
    # Code query i=3 (first code): only j=3 allowed; j=4 is future.
    assert torch.isinf(m[3, 0]) and m[3, 0] < 0   # cross-view
    assert torch.isinf(m[3, 1]) and m[3, 1] < 0
    assert torch.isinf(m[3, 2]) and m[3, 2] < 0
    assert m[3, 3] == 0.0
    assert torch.isinf(m[3, 4]) and m[3, 4] < 0
    # Code query i=4: j=3,4 allowed; j=0,1,2 → -inf.
    for j in (0, 1, 2):
        assert torch.isinf(m[4, j]) and m[4, j] < 0
    assert m[4, 3] == 0.0 and m[4, 4] == 0.0


def test_pack_padding_keys_blocked():
    """Pad positions in either view are -inf as keys for all queries.

    Use a batch with two rows of different lengths so that L_text > n_text
    and L_code > n_code for at least one row, creating real pad positions.
    """
    # Row 0: text 2 real / 3 padded; code 2 real / 4 padded
    # Row 1: text 3 real / 3 padded; code 4 real / 4 padded
    cot_ids = torch.tensor([[1, 2, 0], [3, 4, 5]], dtype=torch.long)
    code_ids = torch.tensor([[6, 7, 0, 0], [8, 9, 10, 11]], dtype=torch.long)
    cot_lens = torch.tensor([2, 3])
    code_lens = torch.tensor([2, 4])
    packed = build_packed_input_and_mask(
        _to_pair_dicts(cot_ids, cot_lens),
        _to_pair_dicts(code_ids, code_lens),
        pad_id=0, device=cot_ids.device,
    )
    # L_text = 3, L_code = 4, T = 7.
    assert packed["attn_mask_4d"].shape == (2, 1, 7, 7)
    m0 = packed["attn_mask_4d"][0, 0]   # row 0
    # Row 0 text pad key: position 2 (n_text=2, L_text=3).
    for i in range(7):
        assert torch.isinf(m0[i, 2]) and m0[i, 2] < 0, \
            f"row 0: text-pad key 2 should be -inf at query {i}"
    # Row 0 code pad keys: positions 5,6 (n_code=2, code real at [L_text, L_text+n_code) = [3, 5)).
    for j in (5, 6):
        for i in range(7):
            assert torch.isinf(m0[i, j]) and m0[i, j] < 0, \
                f"row 0: code-pad key {j} should be -inf at query {i}"
    # Row 0 code real key 4 is allowed (with causal) for code queries at i >= 4.
    # Cross-view from text queries (i<3) → position 4 is still -inf.
    for i in (0, 1, 2):
        assert torch.isinf(m0[i, 4]) and m0[i, 4] < 0, \
            f"row 0: cross-view text→code key 4 should be -inf at text query {i}"


def test_pack_cross_view_blocked():
    """Text queries cannot attend to code keys and vice versa."""
    cot_ids = torch.tensor([[1, 2]], dtype=torch.long)
    code_ids = torch.tensor([[3, 4]], dtype=torch.long)
    cot_lens = torch.tensor([2])
    code_lens = torch.tensor([2])
    packed = build_packed_input_and_mask(
        _to_pair_dicts(cot_ids, cot_lens),
        _to_pair_dicts(code_ids, code_lens),
        pad_id=0, device=cot_ids.device,
    )
    m = packed["attn_mask_4d"][0, 0]  # (4, 4)
    # Text queries (i=0,1) → code keys (j=2,3) blocked.
    for i in (0, 1):
        for j in (2, 3):
            assert torch.isinf(m[i, j]) and m[i, j] < 0
    # Code queries (i=2,3) → text keys (j=0,1) blocked.
    for i in (2, 3):
        for j in (0, 1):
            assert torch.isinf(m[i, j]) and m[i, j] < 0


def test_pack_empty_batch():
    """Empty input returns empty tensors with the right dtypes."""
    packed = build_packed_input_and_mask([], [], pad_id=0, device=torch.device("cpu"))
    assert packed["input_ids"].shape == (0, 0)
    assert packed["text_lengths"].shape == (0,)
    assert packed["code_lengths"].shape == (0,)
    assert packed["attn_mask_4d"].shape == (0, 1, 0, 0)
    assert packed["text_last_idx"].shape == (0,)
    assert packed["code_last_idx"].shape == (0,)


def test_pack_batch_broadcast():
    """Different per-row lengths are honoured correctly across the batch."""
    cot_ids = torch.tensor([[1, 2, 0], [3, 4, 5]], dtype=torch.long)
    code_ids = torch.tensor([[6, 7, 0, 0], [8, 9, 10, 11]], dtype=torch.long)
    cot_lens = torch.tensor([2, 3])
    code_lens = torch.tensor([2, 4])
    packed = build_packed_input_and_mask(
        _to_pair_dicts(cot_ids, cot_lens),
        _to_pair_dicts(code_ids, code_lens),
        pad_id=0, device=cot_ids.device,
    )
    # L_text = 3, L_code = 4, T = 7.
    assert packed["input_ids"].shape == (2, 7)
    assert packed["text_last_idx"].tolist() == [1, 2]      # n_text-1 per row
    assert packed["code_last_idx"].tolist() == [3 + 1, 3 + 3]  # L_text + n_code - 1
    # Row 0: text pad keys are position 2; code pad keys are positions 5,6.
    m0 = packed["attn_mask_4d"][0, 0]
    assert torch.isinf(m0[0, 2]) and m0[0, 2] < 0          # text-pad key
    assert torch.isinf(m0[0, 5]) and m0[0, 5] < 0          # code-pad key
    assert torch.isinf(m0[0, 6]) and m0[0, 6] < 0


# ----------------------------------------------- force_non_causal_attention --

def test_force_non_causal_toggles_and_restores():
    """The context manager flips is_causal to False, then restores the prior
    value on exit (including values that are not True)."""
    class TinyAttn(torch.nn.Module):
        def __init__(self, val: bool):
            super().__init__()
            self.is_causal = val
        def forward(self, x):
            return x

    class TinyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.attn = TinyAttn(True)
            self.other = TinyAttn(False)

    model = TinyModel()
    assert model.attn.is_causal is True
    assert model.other.is_causal is False
    with force_non_causal_attention(model):
        assert model.attn.is_causal is False
        assert model.other.is_causal is False
    # Restored on exit.
    assert model.attn.is_causal is True
    assert model.other.is_causal is False


def test_force_non_causal_skips_submodules_without_attr():
    """Submodules without an ``is_causal`` attribute are left alone."""
    class Plain(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.is_causal = True
    class NoAttr(torch.nn.Module):
        def forward(self, x):
            return x

    model = torch.nn.Sequential(Plain(), NoAttr())
    with force_non_causal_attention(model):
        assert model[0].is_causal is False
        # No exception for the NoAttr module.


# ----------------------------------------------- capture_last_layer_hidden --

def test_capture_returns_last_layer_output():
    """A forward hook on a tiny layer captures its (B, T, d) output."""
    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = torch.nn.Linear(4, 4)
        def forward(self, x):
            return self.lin(x)

    layer = Tiny()
    x = torch.randn(2, 3, 4)
    with capture_last_layer_hidden(layer) as slot:
        out = layer(x)
    assert slot["hidden"] is not None
    assert slot["hidden"].shape == (2, 3, 4)
    # The captured value equals the layer's actual output.
    assert torch.equal(slot["hidden"], out)


def test_capture_hook_removed_after_exit():
    """After the context manager exits, the layer has no forward hooks."""
    layer = torch.nn.Linear(2, 2)
    with capture_last_layer_hidden(layer):
        pass
    # If the hook were still registered, this would error or have n>0 handles.
    handles = layer._forward_hooks.keys()
    assert len(handles) == 0


# ---------------------------------------------------------- JEPAPredictor --

def test_predictor_k0_is_identity():
    p = JEPAPredictor(d=8, k=0)
    x = torch.randn(3, 8)
    y = p(x)
    assert torch.equal(x, y)
    # No parameters registered when k=0.
    assert list(p.parameters()) == []


def test_predictor_k0_input_does_not_create_graph():
    p = JEPAPredictor(d=8, k=0)
    x = torch.randn(3, 8, requires_grad=True)
    y = p(x)
    # Identity returns the input; grad should flow through it like a normal op.
    y.sum().backward()
    assert x.grad is not None
    assert torch.isfinite(x.grad).all()


def test_predictor_kpos_shape_and_grad():
    torch.manual_seed(0)
    d = 16
    p = JEPAPredictor(d=d, d_pred=d, k=4, n_layers=2, n_heads=4)
    x = torch.randn(3, d, requires_grad=True)
    y = p(x)
    assert y.shape == (3, d)
    y.sum().backward()
    # Input grad flows.
    assert x.grad is not None and torch.isfinite(x.grad).all()
    # All predictor params get a gradient.
    for name, param in p.named_parameters():
        assert param.grad is not None, f"predictor.{name} has no grad"
        assert torch.isfinite(param.grad).all(), f"predictor.{name} has non-finite grad"


def test_predictor_output_normalisable():
    """Predictor output is finite — callers may L2-normalise it."""
    torch.manual_seed(1)
    p = JEPAPredictor(d=8, d_pred=8, k=2, n_layers=1, n_heads=2)
    x = torch.randn(2, 8)
    y = p(x)
    assert torch.isfinite(y).all()
    # L2-normalise must not produce NaN.
    yn = F.normalize(y, dim=-1)
    assert torch.isfinite(yn).all()
    assert torch.allclose(yn.norm(dim=-1), torch.ones(2), atol=1e-5)


# -------------------------------------------- end-to-end LeJEPA on synthetic --

def test_lejepa_loss_finite_on_synthetic():
    """Smoke test: LeJEPA loss runs on a synthetic embedding pool and returns
    finite, scalar, grad-enabled output."""
    from verl.experimental.jepa_grpo.core_algos import lejepa_loss

    torch.manual_seed(2)
    B, d = 4, 16
    enc_q = F.normalize(torch.randn(B, d, requires_grad=True), dim=-1)
    enc_a = F.normalize(torch.randn(B, d), dim=-1)
    pool = torch.cat([enc_q, enc_a], dim=0)

    loss, metrics = lejepa_loss(
        enc_q_cot=enc_q, enc_a_code=enc_a, all_embeddings=pool,
        lambda_=0.1, M=64, n_freq=8, t_min=-3.0, t_max=3.0, s=1.0,
    )
    assert loss.shape == ()
    assert torch.isfinite(loss)
    # Backward through align only; enc_q is the leaf, so .grad is populated.
    enc_q.retain_grad()
    loss.backward()
    assert enc_q.grad is not None
    assert torch.isfinite(enc_q.grad).all()
    # Metric keys are present and finite.
    for k in ("jepa/align_loss", "jepa/sigreg_loss", "jepa/lejepa_loss",
              "jepa/lambda", "jepa/n_pairs", "jepa/pool_size"):
        assert k in metrics
        v = metrics[k]
        if isinstance(v, float):
            assert math.isfinite(v), f"{k} is not finite"


# --------------------------------------------------- n_pairs_to_pool_ratio --

def test_pack_pool_size_reasonable():
    """Sanity check: per-row lengths sum to a sensible T per row."""
    cot_ids = torch.randint(1, 100, (3, 8), dtype=torch.long)
    code_ids = torch.randint(1, 100, (3, 12), dtype=torch.long)
    cot_lens = torch.tensor([5, 7, 6])
    code_lens = torch.tensor([10, 11, 9])
    packed = build_packed_input_and_mask(
        _to_pair_dicts(cot_ids, cot_lens),
        _to_pair_dicts(code_ids, code_lens),
        pad_id=0, device=cot_ids.device,
    )
    # Max text len is 7, max code len is 11 → T = 18.
    assert packed["input_ids"].shape == (3, 18)
    # Per-row last indices are within the packed sequence.
    assert (packed["text_last_idx"] < 7).all()
    assert (packed["code_last_idx"] < 18).all()
    assert (packed["code_last_idx"] >= 7).all()
