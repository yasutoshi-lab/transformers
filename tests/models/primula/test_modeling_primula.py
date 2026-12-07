# Copyright 2026 yasutoshi-lab and The HuggingFace Inc. team. All rights reserved.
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
"""Unit tests for Primula (design v2.1, stage-0 TODO §8).

* TBPTT の境界（R = 2, 3, 4）を手で組んだ参照実装と照合する
* packing の因果性（未来・別文書を書き換えても logits が変わらない）
* 一括 prefill と逐次デコードの logits の一致（通常の KV キャッシュ）
* fused linear cross-entropy と通常の cross-entropy の勾配の一致（共有埋め込みを含む）
* DDP（gloo・2 rank）で loss 対象トークン数が rank・micro-step ごとに違うときの global token mean
* 初期化の性質（G と H の初期出力の一致、型パラメータが学習開始時に同じ関数であること）
"""

import os
from pathlib import Path
import tempfile

import pytest
import torch
import torch.nn.functional as F

from transformers import AutoConfig, AutoModelForCausalLM, PrimulaConfig, PrimulaForCausalLM
from transformers.models.primula.modeling_primula import (
    PIN,
    THRUM,
    AttnMeta,
    fused_linear_cross_entropy,
    initial_state_noise,
    make_loop_seed,
    sample_num_loops,
)


ARMS = {
    "B": dict(type_params=False, thrum_window=None, pollination=False, readout="last"),
    "C": dict(type_params=True, thrum_window=None, pollination=False, readout="last"),
    "D": dict(type_params=True, thrum_window=3, pollination=False, readout="last"),
    "F": dict(type_params=True, thrum_window=3, pollination=True, readout="last"),
    "G": dict(type_params=True, thrum_window=3, pollination=True, readout="corolla"),
    "H": dict(type_params=True, thrum_window=3, pollination=True, readout="mean"),
}


def tiny_config(**kw):
    base = dict(
        vocab_size=61, hidden_size=32, intermediate_size=64, num_attention_heads=4, num_key_value_heads=2,
        head_dim=8, rosette_layers=1, scape_layers=2, corolla_layers=1, gated_norm_rank=4, thrum_window=3,
        rope_theta=1e4, partial_rotary_factor=0.5,
    )
    base.update(kw)
    return PrimulaConfig(**base)


def perturb(model, scale=0.05, seed=0):
    """Move all parameters away from their (symmetric) init so that tests are not trivially satisfied."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in model.parameters():
            p.add_(torch.randn(p.shape, generator=g) * scale)
    return model


def make(arm="G", seed=0, **kw):
    torch.manual_seed(seed)
    cfg = tiny_config(**ARMS[arm], **kw)
    return perturb(PrimulaForCausalLM(cfg).eval().double(), seed=seed)


# ---------------------------------------------------------------------------
# config / auto / save
# ---------------------------------------------------------------------------


def test_auto_and_roundtrip():
    cfg = tiny_config()
    model = AutoModelForCausalLM.from_config(cfg)
    assert isinstance(model, PrimulaForCausalLM)
    assert model.lm_head.weight.data_ptr() == model.model.embed_tokens.weight.data_ptr()
    with tempfile.TemporaryDirectory() as d:
        model.save_pretrained(d)
        assert AutoConfig.from_pretrained(d).readout == "corolla"
        re = PrimulaForCausalLM.from_pretrained(d)
    x = torch.randint(0, 61, (1, 7))
    torch.testing.assert_close(model(x).logits, re(x).logits)


def test_roundtrip_keeps_trained_values():
    """from_pretrained must not re-initialise loaded parameters (injection.delta / gate_bias were reset by fill_)."""
    torch.manual_seed(0)
    model = PrimulaForCausalLM(tiny_config())
    with torch.no_grad():
        for p in model.parameters():
            p.add_(torch.randn_like(p))
    with tempfile.TemporaryDirectory() as d:
        model.save_pretrained(d)
        re = PrimulaForCausalLM.from_pretrained(d)
    sd = re.state_dict()
    for k, v in model.state_dict().items():
        assert torch.equal(sd[k], v), k


def test_config_validation():
    with pytest.raises(ValueError):
        tiny_config(readout="first")
    with pytest.raises(ValueError):
        tiny_config(num_loops=1)


def test_full_size_param_count():
    with torch.device("meta"):
        m = PrimulaForCausalLM(PrimulaConfig())
    n = sum(p.numel() for p in m.parameters())
    assert 2.05e9 < n < 2.08e9  # design §2.2: ~2.067B


# ---------------------------------------------------------------------------
# init properties
# ---------------------------------------------------------------------------


def test_init_corolla_equals_mean():
    torch.manual_seed(0)
    g = PrimulaForCausalLM(tiny_config(readout="corolla")).eval()
    h = PrimulaForCausalLM(tiny_config(readout="mean")).eval()
    h.load_state_dict({k: v for k, v in g.state_dict().items() if "w_d" not in k}, strict=True)
    x = torch.randint(0, 61, (2, 9))
    for R in (2, 3, 4):
        torch.testing.assert_close(g(x, num_loops=R).logits, h(x, num_loops=R).logits)
        torch.testing.assert_close(g(x, num_loops=R).logits, g(x, num_loops=R, zero_corolla_diff=True).logits)


def test_init_by_name_aligns_arms():
    """G (corolla) と H (mean) を別々に作っても、名前で初期化すれば共通パラメータが一致する（Codex high-3）。"""
    torch.manual_seed(0)
    g = PrimulaForCausalLM(tiny_config(readout="corolla")).eval()
    torch.manual_seed(123)
    h = PrimulaForCausalLM(tiny_config(readout="mean")).eval()
    g.init_weights_by_name(7)
    h.init_weights_by_name(7)
    sg, sh = g.state_dict(), h.state_dict()
    assert set(sg) - set(sh) == {"model.readout.w_d.weight"}
    for k in sh:
        torch.testing.assert_close(sg[k], sh[k], rtol=0, atol=0)
    assert torch.count_nonzero(sg["model.readout.w_d.weight"]) == 0
    x = torch.randint(0, 61, (2, 9))
    for R in (2, 3, 4):
        torch.testing.assert_close(g(x, num_loops=R).logits, h(x, num_loops=R).logits)
    g2 = PrimulaForCausalLM(tiny_config(readout="corolla"))
    g2.init_weights_by_name(8)
    assert not torch.equal(g2.state_dict()["model.embed_tokens.weight"], sg["model.embed_tokens.weight"])
    assert g.lm_head.weight.data_ptr() == g.model.embed_tokens.weight.data_ptr()


def test_init_types_are_same_function():
    torch.manual_seed(0)
    c = PrimulaForCausalLM(tiny_config(**ARMS["C"])).eval()
    b = PrimulaForCausalLM(tiny_config(**ARMS["B"])).eval()
    sd = c.state_dict()
    for k, v in b.state_dict().items():
        if sd[k].shape != v.shape:  # type-specific params: (2, ...) -> (...) or (1, ...)
            sd[k] = sd[k][0].reshape(v.shape)
    b.load_state_dict(sd)
    x = torch.randint(0, 61, (2, 9))
    torch.testing.assert_close(c(x, num_loops=3).logits, b(x, num_loops=3).logits)


def test_init_values():
    m = PrimulaForCausalLM(tiny_config())
    inj = m.model.injection
    a_bar, b_bar = inj.coefficients()
    assert torch.allclose(a_bar, torch.full_like(a_bar, 0.5), atol=1e-3)
    assert torch.allclose(b_bar, torch.full_like(b_bar, 0.693), atol=1e-3)
    gn = m.model.scape[0].attn_norm
    assert torch.all(gn.gate_up.weight == 0) and torch.all(gn.gate_bias == 4.0)
    assert torch.all(gn.norm.weight == 0) and gn.norm.weight.shape[0] == 2
    assert torch.equal(m.model.readout.w_m.weight, torch.eye(32))
    assert torch.all(m.model.readout.w_d.weight == 0)
    assert all(p.dtype == torch.float32 for p in m.parameters())


# ---------------------------------------------------------------------------
# randomness
# ---------------------------------------------------------------------------


def test_noise_and_seeds_deterministic():
    s = torch.tensor([make_loop_seed(1, 2, 0, 3)])
    pos = torch.arange(10)[None]
    doc = torch.zeros_like(pos)
    a = initial_state_noise(s, doc, pos, 64)
    b = initial_state_noise(s, doc[:, 4:], pos[:, 4:], 64)
    torch.testing.assert_close(a[:, 4:], b)
    assert abs(float(a.mean())) < 0.1 and abs(float(a.std()) - 1) < 0.1
    assert make_loop_seed(1, 2, 0, 3) != make_loop_seed(1, 2, 1, 3)
    rs = [sample_num_loops(make_loop_seed(7, st, 0, 0)) for st in range(4000)]
    freq = [rs.count(r) / len(rs) for r in (2, 3, 4)]
    assert abs(freq[0] - 0.60) < 0.03 and abs(freq[1] - 0.25) < 0.03 and abs(freq[2] - 0.15) < 0.03


# ---------------------------------------------------------------------------
# masks
# ---------------------------------------------------------------------------


def test_sdpa_mask():
    idx = torch.arange(6)[None]
    doc = torch.tensor([[0, 0, 0, 1, 1, 1]])
    m = AttnMeta(idx, idx, doc, doc).sdpa_mask(2)[0, 0]
    exp = torch.zeros(6, 6, dtype=torch.bool)
    for q in range(6):
        for k in range(6):
            exp[q, k] = k <= q and doc[0, q] == doc[0, k] and q - k < 2
    assert torch.equal(m, exp)


# ---------------------------------------------------------------------------
# packing / causality
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("arm", ["B", "D", "G"])
def test_packing_causality(arm):
    m = make(arm)
    T = 14
    x = torch.randint(0, 61, (1, T))
    pos = torch.tensor([list(range(6)) + list(range(8))])  # doc0: 0..5, doc1: 6..13
    for R in (2, 3):
        ref = m(x, position_ids=pos, num_loops=R, loop_seed=5).logits
        # future tokens of doc1 do not change earlier positions of doc1
        y = x.clone()
        y[0, 11:] = (y[0, 11:] + 1) % 61
        out = m(y, position_ids=pos, num_loops=R, loop_seed=5).logits
        torch.testing.assert_close(out[:, :11], ref[:, :11])
        # doc0 content does not change doc1
        z = x.clone()
        z[0, :6] = (z[0, :6] + 7) % 61
        out = m(z, position_ids=pos, num_loops=R, loop_seed=5).logits
        torch.testing.assert_close(out[:, 6:], ref[:, 6:])
        # doc0 inside the pack equals doc0 alone
        alone = m(x[:, :6], num_loops=R, loop_seed=5).logits
        torch.testing.assert_close(ref[:, :6], alone)


def test_doc_boundary_label_masked():
    m = make("G")
    x = torch.randint(0, 61, (1, 10))
    pos = torch.tensor([list(range(4)) + list(range(6))])
    out = m(x, labels=x, position_ids=pos)
    assert int(out.num_loss_tokens) == 8  # 9 shifted targets minus the first token of doc1


# ---------------------------------------------------------------------------
# prefill vs incremental decode
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("arm", list(ARMS))
@pytest.mark.parametrize("R", [2, 3, 4])
def test_prefill_matches_decode(arm, R):
    m = make(arm)
    x = torch.randint(0, 61, (2, 11))
    full = m(x, num_loops=R).logits
    # token by token
    out = m(x[:, :1], num_loops=R, use_cache=True)
    cache, steps = out.past_key_values, [out.logits]
    for t in range(1, 11):
        out = m(x[:, t : t + 1], num_loops=R, past_key_values=cache, use_cache=True)
        steps.append(out.logits)
    torch.testing.assert_close(torch.cat(steps, 1), full)
    # prefill 6, then chunk of 5
    out = m(x[:, :6], num_loops=R, use_cache=True)
    out2 = m(x[:, 6:], num_loops=R, past_key_values=out.past_key_values, use_cache=True)
    torch.testing.assert_close(torch.cat([out.logits, out2.logits], 1), full)


@pytest.mark.parametrize("arm", ["D", "F", "G"])
def test_cache_keeps_only_thrum_window(arm):
    """Codex M3: the slots read by thrum loops keep only the last w-1 positions, and decoding still matches."""
    m = make(arm)
    R = 4
    x = torch.randint(0, 61, (2, 13))
    full = m(x, num_loops=R).logits
    out = m(x[:, :7], num_loops=R, use_cache=True)
    cache, steps = out.past_key_values, [out.logits]
    for t in range(7, 13):
        out = m(x[:, t : t + 1], num_loops=R, past_key_values=cache, use_cache=True)
        steps.append(out.logits)
    torch.testing.assert_close(torch.cat(steps, 1), full)
    w = m.config.thrum_window
    for r, layers in enumerate(cache.scape, start=1):
        for slot in layers:
            n = slot.k.shape[2]
            assert n == (w - 1 if r % 2 == 0 else 13), (r, n)


def test_decode_does_not_use_flex(monkeypatch):
    """Codex M4: cached calls use SDPA, so Flex does not rebuild block masks for every new key length."""
    import transformers.models.primula.modeling_primula as mp

    torch.manual_seed(0)
    m = perturb(PrimulaForCausalLM(tiny_config(**ARMS["G"], attn_backend="flex")).eval())
    x = torch.randint(0, 61, (1, 6))
    with torch.no_grad():  # the prefill keeps Flex (no backward on CPU)
        out = m(x[:, :3], use_cache=True)

    def boom(*a, **k):
        raise AssertionError("flex used while decoding")

    monkeypatch.setattr(mp, "_flex_compiled", boom)
    m(x[:, 3:4], past_key_values=out.past_key_values, use_cache=True)


@pytest.mark.parametrize("arm", ["B", "D", "G"])
def test_left_padding_matches_unpadded(arm):
    """Codex L1: left padding with attention_mask gives the same logits / loss as the unpadded rows."""
    m = make(arm)
    R = 3
    a = torch.randint(3, 61, (1, 9))
    b = torch.randint(3, 61, (1, 6))
    pad = torch.zeros(1, 3, dtype=torch.long)
    x = torch.cat([a, torch.cat([pad, b], 1)], 0)
    mask = torch.ones_like(x)
    mask[1, :3] = 0
    o = m(x, attention_mask=mask, num_loops=R)
    assert torch.isfinite(o.logits).all()
    torch.testing.assert_close(o.logits[0], m(a, num_loops=R).logits[0])
    torch.testing.assert_close(o.logits[1, 3:], m(b, num_loops=R).logits[0])
    # loss ignores the padding targets
    lb = m(b, labels=b, num_loops=R, loss_reduction="sum")
    lp = m(x[1:], labels=x[1:], attention_mask=mask[1:], num_loops=R, loss_reduction="sum")
    torch.testing.assert_close(lp.loss, lb.loss)
    assert int(lp.num_loss_tokens) == int(lb.num_loss_tokens)


def test_left_padding_decode():
    """Prefill a left-padded batch, then decode with the growing mask; matches each row decoded alone."""
    m = make("G")
    R = 4
    b = torch.randint(3, 61, (1, 8))
    x = torch.cat([torch.zeros(1, 2, dtype=torch.long), b[:, :4]], 1)
    mask = torch.tensor([[0, 0, 1, 1, 1, 1]])
    out = m(x, attention_mask=mask, num_loops=R, use_cache=True)
    steps = [out.logits[:, 2:]]
    for t in range(4, 8):
        mask = torch.cat([mask, torch.ones(1, 1, dtype=torch.long)], 1)
        out = m(b[:, t : t + 1], attention_mask=mask, num_loops=R, past_key_values=out.past_key_values, use_cache=True)
        steps.append(out.logits)
    torch.testing.assert_close(torch.cat(steps, 1), m(b, num_loops=R).logits)


def test_window_starting_mid_document_with_mask():
    """Codex: a training window that begins mid-document keeps its documents apart when a mask is given."""
    m = make("G")
    x = torch.randint(3, 61, (1, 8))
    pos = torch.tensor([[5, 6, 0, 1, 2, 0, 1, 2]])
    ref = m(x, position_ids=pos, num_loops=3).logits
    got = m(x, position_ids=pos, attention_mask=torch.ones_like(x), num_loops=3).logits
    torch.testing.assert_close(got, ref)
    # changing the first document must not change the later ones
    x2 = x.clone()
    x2[0, :2] = (x2[0, :2] + 1) % 61
    got2 = m(x2, position_ids=pos, attention_mask=torch.ones_like(x), num_loops=3).logits
    torch.testing.assert_close(got2[:, 2:], got[:, 2:])


@pytest.mark.parametrize("full_mask", [False, True])
def test_padding_only_chunk_then_tokens(full_mask):
    """A cache whose first chunk is all padding: the first real token is position 0 of document 0."""
    m = make("G")
    R = 4
    b = torch.randint(3, 61, (1, 5))
    mask = torch.zeros(1, 2, dtype=torch.long)
    out = m(torch.zeros(1, 2, dtype=torch.long), attention_mask=mask, num_loops=R, use_cache=True)
    steps = []
    for t in range(5):
        mask = torch.cat([mask, torch.ones(1, 1, dtype=torch.long)], 1)
        am = mask if full_mask else torch.ones(1, 1, dtype=torch.long)
        out = m(b[:, t : t + 1], attention_mask=am, num_loops=R, past_key_values=out.past_key_values, use_cache=True)
        steps.append(out.logits)
    torch.testing.assert_close(torch.cat(steps, 1), m(b, num_loops=R).logits)


@pytest.mark.parametrize("mode", ["current", "none"])
def test_cache_keeps_last_real_position(mode):
    """A trailing padding token in the prefill does not reset the next position (current-chunk mask / no mask).

    窓のない構成で確かめる（行の途中の padding は thrum の窓の位置を 1 つ占めるので、窓ありでは対応外）。
    """
    m = make("C")
    R = 3
    x = torch.randint(3, 61, (1, 4))
    pos = torch.tensor([[5, 6]])
    ref = m(x[:, :2], position_ids=pos, num_loops=R, use_cache=True)
    refs = []
    c = ref.past_key_values
    for t in range(2, 4):
        o = m(x[:, t : t + 1], num_loops=R, past_key_values=c, use_cache=True)
        c = o.past_key_values
        refs.append(o.logits)
    out = m(torch.cat([x[:, :2], torch.zeros(1, 1, dtype=torch.long)], 1), position_ids=torch.tensor([[5, 6, 0]]),
            attention_mask=torch.tensor([[1, 1, 0]]), num_loops=R, use_cache=True)
    got = []
    c = out.past_key_values
    for t in range(2, 4):
        am = torch.ones(1, 1, dtype=torch.long) if mode == "current" else None
        o = m(x[:, t : t + 1], attention_mask=am, num_loops=R, past_key_values=c, use_cache=True)
        c = o.past_key_values
        got.append(o.logits)
    torch.testing.assert_close(torch.cat(got, 1), torch.cat(refs, 1))


def test_padding_only_prefill_then_no_mask():
    m = make("G")
    b = torch.randint(3, 61, (1, 3))
    out = m(torch.zeros(1, 2, dtype=torch.long), attention_mask=torch.zeros(1, 2, dtype=torch.long), num_loops=4,
            use_cache=True)
    got = m(b, num_loops=4, past_key_values=out.past_key_values, use_cache=True).logits
    torch.testing.assert_close(got, m(b, num_loops=4).logits)


def test_full_mask_must_match_cache():
    m = make("G")
    x = torch.randint(3, 61, (1, 4))
    out = m(x, num_loops=3, use_cache=True)
    bad = torch.tensor([[0, 1, 1, 1, 1]])
    with pytest.raises(ValueError, match="prefill again"):
        m(x[:, :1], attention_mask=bad, num_loops=3, past_key_values=out.past_key_values, use_cache=True)


def test_cache_tail_owns_its_storage():
    """Codex: the trimmed thrum slot does not keep the whole prefill buffer alive."""
    m = make("G")
    out = m(torch.randint(0, 61, (1, 40)), num_loops=4, use_cache=True)
    slot = out.past_key_values.scape[1][0]  # loop 2 (thrum)
    assert slot.k.shape[2] == m.config.thrum_window - 1
    assert slot.k.untyped_storage().nbytes() == slot.k.numel() * slot.k.element_size()


def test_dense_arm_a():
    m = PrimulaForCausalLM(tiny_config(scape_layers=0, rosette_layers=2, corolla_layers=2)).eval()
    x = torch.randint(0, 61, (1, 8))
    full = m(x).logits
    out = m(x[:, :5], use_cache=True)
    out2 = m(x[:, 5:], past_key_values=out.past_key_values, use_cache=True)
    torch.testing.assert_close(torch.cat([out.logits, out2.logits], 1), full)
    assert not hasattr(m.model, "scape")


# ---------------------------------------------------------------------------
# TBPTT boundary (design §2.1) against a hand-written reference
# ---------------------------------------------------------------------------


def reference_loss(model, x, R, tbptt, seed):
    """Hand-written forward of Primula with explicit detach points.

    窓の外（ループ 1..R-tbptt）の最終状態と、そのループが射影した K/V を detach して渡す。R - tbptt < 1 なら
    窓の外はなく、ループ 1 の pin が読む Rosette の花粉にも勾配が流れる。
    """
    pm = model.model
    cfg = pm.config
    B, T = x.shape
    pos = torch.arange(T)[None].expand(B, T)
    doc = torch.zeros_like(pos)
    meta = AttnMeta(pos, pos, doc, doc)
    rope = pm.rotary(pos)
    h = pm.embed_tokens(x).to(torch.float64)
    for layer in pm.rosette:
        h = layer(h, rope, meta)
    e = pm.prelude_norm(h)
    s = initial_state_noise(torch.tensor([seed]).expand(B), doc, pos, cfg.hidden_size).to(e.dtype)
    kv = [layer.kv_of(e, THRUM, rope) for layer in pm.scape]
    boundary = R - tbptt  # last loop outside the window
    last = {}
    for r in range(1, R + 1):
        tau = PIN if r % 2 else THRUM
        win = cfg.thrum_window if tau == THRUM else None
        s = pm.injection(s, e)
        outs = []
        for l, layer in enumerate(pm.scape):
            s, kvo = layer(s, tau, kv[l], rope, meta, win, True, False)
            outs.append(kvo)
        if r == boundary:
            s = s.detach()
            outs = [(k.detach(), v.detach()) for k, v in outs]
        kv = outs
        last[tau] = s
    h = pm.readout(s, last[PIN], last[THRUM])
    for layer in pm.corolla:
        h = layer(h, rope, meta)
    logits = model.lm_head(pm.norm(h))
    return F.cross_entropy(logits[:, :-1].reshape(-1, logits.size(-1)), x[:, 1:].reshape(-1))


def grads(model, loss):
    model.zero_grad(set_to_none=True)
    loss.backward()
    return {n: (p.grad.clone() if p.grad is not None else torch.zeros_like(p)) for n, p in model.named_parameters()}


@pytest.mark.parametrize("R", [2, 3, 4])
def test_tbptt_matches_reference(R):
    m = make("G")
    m.train()
    x = torch.randint(0, 61, (2, 9))
    got = grads(m, m(x, labels=x, num_loops=R, loop_seed=3, fused_loss=False).loss)
    exp = grads(m, reference_loss(m, x, R, tbptt=2, seed=3))
    for n in exp:
        torch.testing.assert_close(got[n], exp[n], msg=n)
    # full backprop == reference without a window boundary
    got = grads(m, m(x, labels=x, num_loops=R, loop_seed=3, full_backprop=True, fused_loss=False).loss)
    exp = grads(m, reference_loss(m, x, R, tbptt=R, seed=3))
    for n in exp:
        torch.testing.assert_close(got[n], exp[n], msg=n)
    if R == 2:
        return
    # with a boundary, the Rosette gets gradient only through e injected inside the window, and the
    # thrum-type gate bias of the pollen projection path is still reached through later loops.
    tb = grads(m, m(x, labels=x, num_loops=R, loop_seed=3, fused_loss=False).loss)
    fb = grads(m, m(x, labels=x, num_loops=R, loop_seed=3, full_backprop=True, fused_loss=False).loss)
    k = "model.scape.0.attn.k_proj.weight"
    assert not torch.allclose(tb[k], fb[k])


def test_gradient_checkpointing_same_grads():
    m = make("G")
    m.train()
    x = torch.randint(0, 61, (1, 9))
    a = grads(m, m(x, labels=x, num_loops=3, fused_loss=False).loss)
    m.gradient_checkpointing_enable()
    b = grads(m, m(x, labels=x, num_loops=3, fused_loss=False).loss)
    for n in a:
        torch.testing.assert_close(a[n], b[n], msg=n)


# ---------------------------------------------------------------------------
# fused linear cross-entropy (design §5.3)
# ---------------------------------------------------------------------------


def test_fused_ce_matches_reference():
    torch.manual_seed(0)
    h = torch.randn(37, 16, dtype=torch.float64, requires_grad=True)
    w = torch.randn(23, 16, dtype=torch.float64, requires_grad=True)
    y = torch.randint(0, 23, (37,))
    a = fused_linear_cross_entropy(h, w, y, chunk_size=8) * 0.7
    a.backward()
    gh, gw = h.grad.clone(), w.grad.clone()
    h.grad = w.grad = None
    b = F.cross_entropy(h @ w.t(), y, reduction="sum") * 0.7
    b.backward()
    torch.testing.assert_close(a, b)
    torch.testing.assert_close(gh, h.grad)
    torch.testing.assert_close(gw, w.grad)


def test_fused_loss_in_model_with_tied_embedding():
    m = make("G")
    m.train()
    x = torch.randint(0, 61, (2, 9))
    pos = torch.tensor([[0, 1, 2, 0, 1, 2, 3, 4, 5]] * 2)
    a = m(x, labels=x, position_ids=pos, num_loops=3, fused_loss=True)
    ga = grads(m, a.loss)
    b = m(x, labels=x, position_ids=pos, num_loops=3, fused_loss=False)
    gb = grads(m, b.loss)
    torch.testing.assert_close(a.loss, b.loss)
    for n in ga:
        torch.testing.assert_close(ga[n], gb[n], msg=n)


# ---------------------------------------------------------------------------
# dtype (design §5.1)
# ---------------------------------------------------------------------------


def _rel(a, b):
    return float((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-30))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA (bf16 autocast)")
def test_fused_ce_bf16_cuda():
    """Codex M5: under bf16 autocast on CUDA, the fused CE is as close to fp32 as the unfused bf16 CE is."""
    torch.manual_seed(0)
    dev = "cuda"
    N, d, V = 3000, 256, 8192
    h0 = torch.randn(N, d, device=dev) * 0.5
    w0 = torch.randn(V, d, device=dev) * 0.05
    y = torch.randint(0, V, (N,), device=dev)

    def run(kind):
        h = h0.clone().requires_grad_()
        w = w0.clone().requires_grad_()
        if kind == "fp32":
            loss = F.cross_entropy(h @ w.t(), y, reduction="sum")
        else:
            with torch.autocast(dev, dtype=torch.bfloat16):
                if kind == "fused":
                    loss = fused_linear_cross_entropy(h, w, y, chunk_size=1024)
                else:
                    loss = F.cross_entropy((h @ w.t()).float(), y, reduction="sum")
        loss.backward()
        return loss.detach(), h.grad, w.grad

    ref = run("fp32")
    fused = run("fused")
    plain = run("plain")
    for i, name in enumerate(("loss", "grad_h", "grad_w")):
        e_fused, e_plain = _rel(fused[i], ref[i]), _rel(plain[i], ref[i])
        assert e_fused <= 1.5 * e_plain + 1e-4, (name, e_fused, e_plain)
        assert e_fused < 2e-2, (name, e_fused)
    assert fused[1].dtype == torch.float32 and fused[2].dtype == torch.float32


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA (bf16 autocast)")
def test_fused_loss_in_model_bf16_cuda():
    """The model's fused loss and the unfused loss give the same loss and gradients under bf16 autocast."""
    torch.manual_seed(0)
    m = perturb(PrimulaForCausalLM(tiny_config(**ARMS["G"], vocab_size=512))).cuda()
    x = torch.randint(0, 512, (2, 64), device="cuda")
    grads = []
    for fused in (True, False):
        m.zero_grad()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = m(x, labels=x, num_loops=3, loss_reduction="sum", fused_loss=fused)
        out.loss.backward()
        grads.append((out.loss.detach(), {n: q.grad.clone() for n, q in m.named_parameters() if q.grad is not None}))
    assert _rel(grads[0][0], grads[1][0]) < 5e-3
    for n, g in grads[1][1].items():
        assert _rel(grads[0][1][n], g) < 3e-2, n


def test_residual_stream_stays_fp32_under_autocast():
    m = PrimulaForCausalLM(tiny_config())
    x = torch.randint(0, 61, (1, 8))
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out = m(x, labels=x, num_loops=3, output_loop_states=True)
    assert all(s.dtype == torch.float32 for s in out.loop_states)
    out.loss.backward()
    assert all(p.grad is None or p.grad.dtype == torch.float32 for p in m.parameters())
    assert m.model.scape[0].attn_norm.norm.weight.grad.abs().sum() > 0


# ---------------------------------------------------------------------------
# DDP loss normalisation (design §2.1)
# ---------------------------------------------------------------------------


def _ddp_worker(rank, world, port, state, batches, result):
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel as DDP

    os.environ["MASTER_ADDR"], os.environ["MASTER_PORT"] = "127.0.0.1", str(port)
    dist.init_process_group("gloo", rank=rank, world_size=world)
    torch.manual_seed(0)
    m = PrimulaForCausalLM(tiny_config()).double()
    m.load_state_dict(state)
    ddp = DDP(m)
    mine = batches[rank]
    # global loss-token count of the step, computed before the micro-steps (design §2.1)
    n_local = torch.tensor(sum(int((lab[:, 1:] != -100).sum()) for _, lab, _ in mine), dtype=torch.float64)
    dist.all_reduce(n_local)
    for i, (x, lab, R) in enumerate(mine):
        ctx = ddp.no_sync() if i < len(mine) - 1 else torch.enable_grad()
        with ctx:
            out = ddp(x, labels=lab, num_loops=R, loss_reduction="sum", loop_seed=i)
            (out.loss * world / n_local).backward()
    if rank == 0:
        result.update({n: p.grad.clone() for n, p in m.named_parameters() if p.grad is not None})
    dist.destroy_process_group()


def test_ddp_global_token_mean():
    import socket

    import torch.multiprocessing as mp

    torch.manual_seed(0)
    m = PrimulaForCausalLM(tiny_config()).double()
    state = {k: v.clone() for k, v in m.state_dict().items()}
    g = torch.Generator().manual_seed(1)
    batches = []
    for rank in range(2):
        mb = []
        for i in range(2):
            x = torch.randint(0, 61, (1, 8), generator=g)
            lab = x.clone()
            lab[0, : 1 + 2 * rank + 3 * i] = -100  # different loss-token counts per rank / micro-step
            mb.append((x, lab, 2 + (rank + i) % 2))
        batches.append(mb)
    # single-process reference: global token mean over everything
    m.zero_grad()
    total = sum(int((lab[:, 1:] != -100).sum()) for mb in batches for _, lab, _ in mb)
    for mb in batches:
        for i, (x, lab, R) in enumerate(mb):
            (m(x, labels=lab, num_loops=R, loss_reduction="sum", loop_seed=i).loss / total).backward()
    ref = {n: p.grad.clone() for n, p in m.named_parameters() if p.grad is not None}

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    manager = mp.Manager()
    result = manager.dict()
    mp.spawn(_ddp_worker, args=(2, port, state, batches, result), nprocs=2, join=True)
    for n, v in ref.items():
        torch.testing.assert_close(result[n], v, msg=n)


# ---------------------------------------------------------------------------
# FP8 (design §5.2); CPU tests use the dequantising emulation, the CUDA test the kernels
# ---------------------------------------------------------------------------


def test_fp8_quantisers():
    import transformers.models.primula.modeling_primula as mp

    torch.manual_seed(0)
    x = torch.randn(64, 96) * 3
    for fmt, tol in ((torch.float8_e4m3fn, 0.04), (torch.float8_e5m2, 0.08)):
        q, inv = mp._quant_tensor(x, fmt)
        assert _rel(q.float() * inv, x) < tol
        assert float(q.float().abs().max()) == mp._fp8_max(fmt)  # the amax maps to the format maximum
        q, sc = mp._quant_mx(x, fmt)
        assert sc.shape == (64, 3)
        assert torch.equal(torch.exp2(torch.log2(sc).round()), sc)  # powers of two
        deq = (q.float().view(64, 3, 32) * sc[..., None]).view(64, 96)
        assert _rel(deq, x) < tol


def test_fp8_to_blocked_matches_torch_reference():
    import ast
    import inspect

    import transformers.models.primula.modeling_primula as mp

    # torch's reference (torch/testing/_internal/common_quantized.py) without importing that module, which
    # pulls in test-only dependencies
    src = Path(inspect.getfile(torch)).parent / "testing" / "_internal" / "common_quantized.py"
    tree = ast.parse(src.read_text())
    funcs = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in ("ceil_div", "to_blocked")]
    ns = {"torch": torch}
    exec(compile(ast.Module(body=funcs, type_ignores=[]), str(src), "exec"), ns)
    to_blocked = ns["to_blocked"]

    s = torch.rand(200, 7)
    torch.testing.assert_close(mp._to_blocked(s), to_blocked(s).flatten())


@pytest.mark.parametrize("recipe", ["tensor", "mx"])
def test_fp8_linear_close_to_fp32(recipe):
    import transformers.models.primula.modeling_primula as mp

    torch.manual_seed(0)
    x = torch.randn(64, 96, requires_grad=True)
    w = (torch.randn(128, 96) * 0.1).requires_grad_()
    y = mp._FP8Linear.apply(x, w, recipe, "t")
    gy = torch.randn_like(y.float())
    (y.float() * gy).sum().backward()
    gx, gw = x.grad.clone(), w.grad.clone()
    x.grad = w.grad = None
    y0 = x @ w.t()
    (y0 * gy).sum().backward()
    assert _rel(y.float(), y0) < 0.05
    assert _rel(gx, x.grad) < 0.1 and _rel(gw, w.grad) < 0.1
    assert y.dtype == torch.bfloat16 and gx.dtype == x.dtype and gw.dtype == w.dtype


def test_convert_to_fp8_targets_and_off_switch():
    import transformers.models.primula.modeling_primula as mp

    torch.manual_seed(0)
    m = perturb(PrimulaForCausalLM(tiny_config(**ARMS["G"]))).eval()
    x = torch.randint(0, 61, (1, 32))
    ref = m(x, num_loops=3).logits
    keys = list(m.state_dict())
    names = mp.convert_to_fp8(m, "tensor")
    assert keys == list(m.state_dict())
    assert all(n.split(".")[-1] in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
               for n in names)
    assert not any(n.endswith("attn.gate_proj") for n in names)  # the attention output gate stays in fp32
    assert type(m.model.scape[0].attn.gate_proj) is torch.nn.Linear
    assert type(m.lm_head) is torch.nn.Linear
    n_layers = 1 + 2 + 1  # rosette + scape + corolla
    assert len(names) == 7 * n_layers
    out = m(x, num_loops=3).logits
    assert _rel(out, ref) < 0.1 and not torch.equal(out, ref)
    mp.convert_to_fp8(m, None)
    torch.testing.assert_close(m(x, num_loops=3).logits, ref)


def test_fp8_model_grads_and_recompute():
    """FP8 training step on CPU: close to fp32, and activation checkpointing reproduces the same gradients."""
    import transformers.models.primula.modeling_primula as mp

    torch.manual_seed(0)
    m = perturb(PrimulaForCausalLM(tiny_config(**ARMS["G"])))
    x = torch.randint(0, 61, (1, 32))

    def grads(ckpt):
        m.zero_grad()
        m.model.gradient_checkpointing = ckpt
        out = m(x, labels=x, num_loops=4, full_backprop=True, loss_reduction="sum")
        out.loss.backward()
        return out.loss.detach(), {n: q.grad.clone() for n, q in m.named_parameters() if q.grad is not None}

    l32, g32 = grads(False)
    mp.convert_to_fp8(m, "mx")
    l8, g8 = grads(False)
    l8c, g8c = grads(True)
    assert _rel(l8, l32) < 0.02
    assert _rel(torch.cat([g.flatten() for g in g8.values()]), torch.cat([g.flatten() for g in g32.values()])) < 0.15
    torch.testing.assert_close(l8c, l8, rtol=0, atol=0)
    for n in g8:
        torch.testing.assert_close(g8c[n], g8[n], rtol=0, atol=0)
    m.model.gradient_checkpointing = False


def test_fp8_monitor_rows():
    import transformers.models.primula.modeling_primula as mp

    torch.manual_seed(0)
    m = perturb(PrimulaForCausalLM(tiny_config(**ARMS["G"])))
    mp.convert_to_fp8(m, "tensor")
    x = torch.randint(0, 61, (1, 32))
    mp.FP8_MONITOR.update(on=True, rows=[])
    try:
        m(x, labels=x, num_loops=4, full_backprop=True).loss.backward()
        rows = list(mp.FP8_MONITOR["rows"])
    finally:
        mp.FP8_MONITOR.update(on=False, rows=[])
    wheres = {r["where"] for r in rows}
    assert {"rosette", "corolla", "loop1/pin", "loop2/thrum", "loop4/thrum"} <= wheres
    assert {"x", "w", "dy", "wt", "dyt", "xt"} <= {r["kind"] for r in rows}
    assert all(0 <= r["underflow"] <= 1 and 0 <= r["saturated"] <= 1 for r in rows)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA (FP8 kernels)")
@pytest.mark.parametrize("recipe", ["tensor", "mx"])
def test_fp8_kernels_match_emulation_cuda(recipe):
    """The cuBLAS FP8 kernels give the emulated result (same quantised inputs, fp32 accumulation)."""
    import transformers.models.primula.modeling_primula as mp

    torch.manual_seed(0)
    x = torch.randn(4096, 2048, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    w = (torch.randn(6144, 2048, device="cuda") * 0.02).requires_grad_()
    y = mp._FP8Linear.apply(x, w, recipe, "t")
    gy = torch.randn_like(y)
    y.backward(gy)
    gx, gw = x.grad.clone(), w.grad.clone()
    xc = x.detach().cpu().float().requires_grad_()
    wc = w.detach().cpu().requires_grad_()
    yc = mp._FP8Linear.apply(xc, wc, recipe, "t")
    yc.float().backward(gy.cpu().float())
    assert _rel(y.float().cpu(), yc.float()) < 1e-2
    assert _rel(gx.float().cpu(), xc.grad) < 1e-2 and _rel(gw.cpu(), wc.grad) < 1e-2


def test_fp8_monitor_tags_with_checkpointing():
    """With activation checkpointing the tags of the recomputed layers stay right, and dropping the forward
    rows recorded during backward (as train_primula.py does) leaves exactly the rows of a run without it."""
    import collections

    import transformers.models.primula.modeling_primula as mp

    torch.manual_seed(0)
    m = perturb(PrimulaForCausalLM(tiny_config(**ARMS["G"])))
    mp.convert_to_fp8(m, "tensor")
    x = torch.randint(0, 61, (1, 32))

    def rows(ckpt):
        m.zero_grad()
        m.model.gradient_checkpointing = ckpt
        mp.FP8_MONITOR.update(on=True, rows=[])
        try:
            o = m(x, labels=x, num_loops=4, full_backprop=True)
            n_fwd = len(mp.FP8_MONITOR["rows"])
            o.loss.backward()
            r = mp.FP8_MONITOR["rows"]
            r = r[:n_fwd] + [q for q in r[n_fwd:] if q["kind"] not in ("x", "w")]
        finally:
            mp.FP8_MONITOR.update(on=False, rows=[])
            m.model.gradient_checkpointing = False
        return collections.Counter((q["name"], q["where"], q["kind"]) for q in r)

    assert rows(True) == rows(False)


def test_fp8_linear_compiles_once_for_all_layers():
    """Layers differ only in `fp8_name`: one compiled graph serves all (no per-layer recompile up to dynamo's limit)."""
    import torch._dynamo
    from torch._dynamo.testing import CompileCounter

    import transformers.models.primula.modeling_primula as mp

    torch._dynamo.reset()
    layers = []
    for i in range(3):
        lin = torch.nn.Linear(32, 32, bias=False)
        lin.__class__ = mp.PrimulaFP8Linear
        lin.fp8_recipe, lin.fp8_name = "tensor", f"layer{i}"
        layers.append(lin)
    cnt = CompileCounter()
    fn = torch.compile(lambda lin, x: lin(x), backend=cnt)
    x = torch.randn(16, 32, requires_grad=True)
    for lin in layers:
        fn(lin, x).sum().backward()
    assert cnt.frame_count == 1
    torch._dynamo.reset()


def test_fp8_mx_zero_block_has_a_normal_scale():
    """An all-zero block gets a normal fp32 scale (2^-126): compiled kernels flush 2^-127 to zero (0 / 0 = NaN)."""
    import transformers.models.primula.modeling_primula as mp

    x = torch.zeros(2, 64)
    x[1, 32:] = torch.randn(32)
    q, s = mp._quant_mx(x, torch.float8_e4m3fn)
    assert torch.isfinite(q.float()).all()
    assert float(s.min()) >= 2.0**-126
    qc, sc = torch.compile(mp._quant_mx)(x, torch.float8_e4m3fn)
    assert torch.isfinite(qc.float()).all() and torch.equal(sc, s)
