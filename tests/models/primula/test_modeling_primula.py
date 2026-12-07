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
