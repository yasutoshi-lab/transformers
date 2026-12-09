#!/usr/bin/env python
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
"""Re-check of the adopted configuration in the production shape (design §3.5 "本番への移し方", §8 θ).

本番の事前学習の序盤（約 0.5B トークン）の checkpoint を読み、代理モデル（Scape 8 層）で確かめた性質を
本番の形（Scape 24 層）で確かめ直す。学習は止めない。GPU を 1 枚使うので、学習が GPU を使っていない
時間（停止枠）に Curator の指示を受けて回す。

パート（`--parts` で選ぶ。結果は 1 つの JSON にまとめる）:

* `pos`: 4K の検証窓で、位置帯ごとの NLL（R ごと）。§8 の θ（1×10⁷・partial RoPE 32 次元）の確認。
  位置は文書内の位置（position_ids）で、予測する側のトークンの位置で帯に分ける。帯ごとの和を全体で割り戻した
  値が、モデル自身の loss（labels を渡した経路）と一致することを確かめる（`check_abs_diff`）
* `loop`: §6.2 の収束と周期の指標（`train_primula.loop_stats`）を、複数の検証窓で平均と最大にまとめる
  （学習中の `loop_stats.jsonl` は 1 窓だけ）
* `corolla`: §6.2 の Corolla の使われ方。W_d / W_m のノルム比、差 d の大きさ（‖d‖/‖m‖）と読み出しへの寄与
  （‖W_d d‖/‖W_m m‖）、評価時に d を 0 にしたときの NLL の悪化（R ごと）
* `grad`: 学習のその step のサンプル（`fp8_compare.training_samples` で再現。同じ R・同じ初期状態の乱数）で
  前向き・逆向きに通し、型ごとのパラメータ（pin / thrum）の勾配のノルムと、勾配が 0 のテンソルの数、
  部位ごとの勾配のノルムを集める。全ループ逆伝播か TBPTT かは学習と同じ（checkpoint の step で決まる）
* `kv`: 逐次デコードでの終端共有の KV の劣化（`eval_kv_share.decode`。§2.6・Q2 と同じ測り方）を、
  位置帯ごとにも出す。`--kv-check` 本の文書で、通常方式の逐次デコードが並列 forward と一致するかも確かめる
* `ctx`: 長い文脈を使えているかの切り分け（2026-12-09 追加）。`pos` の位置帯は帯ごとに中のトークンが違うので、
  遠い帯の NLL が高くても RoPE のせいか文書の違いかを区別できない。そこで同じトークンを、窓の全文脈で予測した
  NLL と、直前 `--ctx-keep` トークンに切った文脈で予測した NLL で比べる（切った側は切り口を文書の先頭として位置を
  振り直す）。対象は、文書内の位置が `--ctx-cuts` 以降で、文書の先頭が切り口より前にある（切ると文脈が実際に
  減る）予測だけ。`gain` = 切ったときの NLL − 全文脈の NLL（正なら、削った遠い文脈を使えている）。
  初期状態の乱数は（seed・窓の中の文書の番号・文書内の位置）から決まるので、切った側では同じトークンでも別の乱数を
  引く。そこで両側とも `--ctx-seeds` 通りの seed で平均し、全文脈のまま seed だけを変えたときの NLL の差
  （`seed_spread`）を、乱数だけで動く大きさの目安として併記する

各パートは独立に回し、1 つがメモリ不足で落ちても `error` を記録して次へ進む。

Usage:
    python eval_pt_recheck.py --ckpt ~/primula-work/recheck/ckpt-0000500/state.pt \
        --out ~/primula-work/recheck/recheck-0000500.json
    python eval_pt_recheck.py --ckpt ... --parts pos corolla --windows 8 --out quick.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_kv_share as kvs  # noqa: E402
import fp8_compare as fc  # noqa: E402
import train_primula as tp  # noqa: E402

from transformers.models.primula.modeling_primula import _rms  # noqa: E402

PARTS = ("pos", "loop", "corolla", "kv", "ctx", "grad")
AMP = {"device": "cuda"}  # autocast device type (`--device cpu` for a logic smoke test on a small model)
DEFAULT_BANDS = (0, 64, 256, 1024, 2048, 4096)


def _bands(edges: list[int]) -> list[tuple[int, int]]:
    return list(zip(edges[:-1], edges[1:]))


def _band_name(lo: int, hi: int) -> str:
    return f"{lo}-{hi}"


def _val_sets(run: dict, names: list[str], windows: int) -> dict:
    """Validation windows of the run (the same windows as the training-time evaluation, first `windows` of each)."""
    T = int(run["seq_len"])
    out = {}
    for n in names:
        ds = tp.PackedSubset(Path(run["data"]) / n / "validation", T)
        ds.num_windows = min(ds.num_windows, windows)
        out[n] = ds
    return out


# ---------------------------------------------------------------------------
# pos: NLL per position band (+ the zero-d NLL for the corolla part)
# ---------------------------------------------------------------------------


@torch.no_grad()
def part_pos(m, val: dict, loops: list[int], seed: int, edges: list[int], dev, zero_diff: bool) -> dict:
    """NLL per subset, R and position band on the validation windows.

    検証窓ごとに logits を出し、トークンごとの NLL を、予測される側のトークンの文書内の位置で帯に分けて集計する。
    loss の対象は学習と同じ（次の文書の先頭は予測しない）。

    Args:
        m: PrimulaForCausalLM in eval mode.
        val (dict): Subset name -> PackedSubset.
        loops (list[int]): Values of R.
        seed (int): Initial-state seed (the run seed, as in the training-time evaluation).
        edges (list[int]): Band edges in positions, e.g. `[0, 64, 256, 1024, 2048, 4096]`.
        dev: CUDA device.
        zero_diff (bool): Also evaluate with the Corolla difference term set to 0.

    Returns:
        dict: `{subset/R{R}: {"nll", "tokens", "bands": {band: {"nll", "tokens"}}, "check_abs_diff",
        ["nll_zero_diff", "zero_diff_worsening"]}}`.

    Raises:
        RuntimeError: If the band sums do not add up to the model's own loss.
    """
    bands = _bands(edges)
    res = {}
    variants = (False, True) if zero_diff else (False,)
    for name, ds in val.items():
        for R in loops:
            acc = {zd: {"sum": torch.zeros(len(bands), dtype=torch.float64), "cnt": torch.zeros(len(bands), dtype=torch.int64),
                        "model_sum": 0.0, "model_cnt": 0} for zd in variants}
            for w in range(ds.num_windows):
                ids, pos = ds.window(w)
                ids, pos = ids[None].to(dev), pos[None].to(dev)
                for zd in variants:
                    with torch.autocast(AMP["device"], dtype=torch.bfloat16):
                        o = m(ids, labels=ids, position_ids=pos, num_loops=R, loop_seed=seed, loss_reduction="sum",
                              return_logits=True, zero_corolla_diff=zd)
                    lg = o.logits[0, :-1].float()
                    tgt = ids[0, 1:]
                    tpos = pos[0, 1:]
                    nll = F.cross_entropy(lg, tgt, reduction="none").double()
                    ok = tpos != 0
                    a = acc[zd]
                    for i, (lo, hi) in enumerate(bands):
                        sel = ok & (tpos >= lo) & (tpos < hi)
                        a["sum"][i] += float(nll[sel].sum())
                        a["cnt"][i] += int(sel.sum())
                    a["model_sum"] += float(o.loss)
                    a["model_cnt"] += int(o.num_loss_tokens)
                    del o, lg, nll
            row = {}
            for zd in variants:
                a = acc[zd]
                tot, cnt = float(a["sum"].sum()), int(a["cnt"].sum())
                if cnt != a["model_cnt"]:
                    raise RuntimeError(f"{name}/R{R}: band tokens {cnt} != model loss tokens {a['model_cnt']} "
                                       f"(a position beyond the last band edge {edges[-1]}?)")
                mean = tot / max(cnt, 1)
                if not zd:
                    row.update({
                        "nll": mean, "tokens": cnt,
                        "check_abs_diff": abs(mean - a["model_sum"] / max(a["model_cnt"], 1)),
                        "bands": {_band_name(lo, hi): {"nll": (float(a["sum"][i]) / int(a["cnt"][i])) if int(a["cnt"][i]) else None,
                                                        "tokens": int(a["cnt"][i])} for i, (lo, hi) in enumerate(bands)},
                    })
                else:
                    row["nll_zero_diff"] = mean
                    row["zero_diff_worsening"] = mean - row["nll"]
            res[f"{name}/R{R}"] = row
            print(json.dumps({"pos": f"{name}/R{R}", "nll": row["nll"], "check_abs_diff": row["check_abs_diff"],
                              **({"zero_diff_worsening": row["zero_diff_worsening"]} if zero_diff else {}),
                              "bands": {k: (None if v["nll"] is None else round(v["nll"], 4))
                                        for k, v in row["bands"].items()}}), flush=True)
    return res


# ---------------------------------------------------------------------------
# loop: §6.2 statistics over several windows
# ---------------------------------------------------------------------------


@torch.no_grad()
def part_loop(m, val: dict, seed: int, loops: int, dev) -> dict:
    """`train_primula.loop_stats` on every window, summarised as mean / min / max over the windows.

    Args:
        m: PrimulaForCausalLM.
        val (dict): Subset name -> PackedSubset.
        seed (int): Initial-state seed.
        loops (int): Largest loop index examined (`loop_stats(loops=...)`).
        dev: CUDA device.

    Returns:
        dict: `{subset: {key: {"mean", "min", "max"}}, "all": {...}}`.
    """
    per, allv = {}, {}
    for name, ds in val.items():
        vals = {}
        for w in range(ds.num_windows):
            ids, pos = ds.window(w)
            st = tp.loop_stats(m, ids[None].to(dev), pos[None].to(dev), seed, loops=loops)
            for k, v in st.items():
                vals.setdefault(k, []).append(v)
                allv.setdefault(k, []).append(v)
        per[name] = {k: {"mean": sum(v) / len(v), "min": min(v), "max": max(v)} for k, v in vals.items()}
        print(json.dumps({"loop": name, **{k: round(v["mean"], 4) for k, v in per[name].items()
                                           if k.startswith(("state_", "k_same", "v_same"))}}), flush=True)
    per["all"] = {k: {"mean": sum(v) / len(v), "min": min(v), "max": max(v)} for k, v in allv.items()}
    return per


# ---------------------------------------------------------------------------
# corolla: how the readout uses the difference term
# ---------------------------------------------------------------------------


@torch.no_grad()
def part_corolla(m, val: dict, loops: list[int], seed: int, dev) -> dict:
    """Weight-norm ratio and the size / contribution of d = (p - t) / 2 in the Corolla readout.

    `output_loop_states` で最後の pin / thrum の状態を取り、読み出しと同じ rms 正規化をかけて m・d を作る。
    ‖d‖/‖m‖ と ‖W_d d‖/‖W_m m‖ は、トークンごとの比の平均と、窓全体のノルムの比の両方を出す。

    Args:
        m: PrimulaForCausalLM.
        val (dict): Subset name -> PackedSubset.
        loops (list[int]): Values of R (R >= 2: both a pin and a thrum loop exist).
        seed (int): Initial-state seed.
        dev: CUDA device.

    Returns:
        dict: Weight norms and `{subset/R{R}: {...}}` (empty if the readout is not "corolla").
    """
    ro = m.model.readout
    if getattr(ro, "mode", None) != "corolla":
        return {}
    out = {"norm_w_m": float(ro.w_m.weight.norm()), "norm_w_d": float(ro.w_d.weight.norm())}
    out["ratio_w_d_over_w_m"] = out["norm_w_d"] / out["norm_w_m"]
    eps = ro.eps
    for name, ds in val.items():
        for R in loops:
            if R < 2:
                continue
            tok_dm, tok_c, n_tok = 0.0, 0.0, 0
            sq = {"d": 0.0, "m": 0.0, "wd": 0.0, "wm": 0.0}
            for w in range(ds.num_windows):
                ids, pos = ds.window(w)
                with torch.autocast(AMP["device"], dtype=torch.bfloat16):
                    o = m.model(ids[None].to(dev), position_ids=pos[None].to(dev), num_loops=R, loop_seed=seed,
                                output_loop_states=True)
                st = o.loop_states
                last_pin = st[R - 1] if R % 2 == 1 else st[R - 2]
                last_thrum = st[R - 1] if R % 2 == 0 else st[R - 2]
                p, t = _rms(last_pin.float(), eps), _rms(last_thrum.float(), eps)
                mm, dd = (p + t) / 2, (p - t) / 2
                wm = mm @ ro.w_m.weight.float().T
                wd = dd @ ro.w_d.weight.float().T
                nd, nm, nwd, nwm = (x.norm(dim=-1).double() for x in (dd, mm, wd, wm))
                tok_dm += float((nd / nm.clamp_min(1e-30)).sum())
                tok_c += float((nwd / nwm.clamp_min(1e-30)).sum())
                n_tok += nd.numel()
                for k, v in (("d", nd), ("m", nm), ("wd", nwd), ("wm", nwm)):
                    sq[k] += float((v**2).sum())
                del o, st, p, t, mm, dd, wm, wd
            row = {"d_over_m_token_mean": tok_dm / n_tok, "d_over_m_global": (sq["d"] / sq["m"]) ** 0.5,
                   "wd_d_over_wm_m_token_mean": tok_c / n_tok, "wd_d_over_wm_m_global": (sq["wd"] / sq["wm"]) ** 0.5}
            out[f"{name}/R{R}"] = row
            print(json.dumps({"corolla": f"{name}/R{R}", **{k: round(v, 4) for k, v in row.items()}}), flush=True)
    return out


# ---------------------------------------------------------------------------
# grad: per-type gradients on the training samples of the checkpoint's step
# ---------------------------------------------------------------------------


def _is_type_param(name: str, p: torch.Tensor) -> bool:
    """Type-indexed parameter of a Scape layer (leading dim 2 = pin / thrum), as `train_primula.model_stats`."""
    return p.dim() >= 1 and p.shape[0] == 2 and ("norm.weight" in name or "gate_bias" in name)


def _kind(name: str) -> str:
    """Parameter kind with the layer index removed, e.g. `scape.3.attn_norm.norm.weight` -> `attn_norm.norm.weight`."""
    parts = name.split(".")
    i = parts.index("scape") if "scape" in parts else -1
    return ".".join(parts[i + 2:]) if i >= 0 else name


def part_grad(m, st: dict, samples: int, dev) -> dict:
    """Per-type gradient norms on the training samples of step `st["step"]`.

    学習と同じサンプル・R・初期状態で前向き・逆向きを 1 サンプルずつ行う（optimizer は動かさない）。
    全ループ逆伝播の区間では、学習と同じく activation checkpointing をかける。

    Args:
        m: PrimulaForCausalLM.
        st (dict): The loaded `state.pt` (needs "run" and "step").
        samples (int): Number of training samples (rank 0 / 1 alternately).
        dev: CUDA device.

    Returns:
        dict: Per sample `{subset, R, loss, type: {kind: [pin, thrum]}, zero: {kind: [pin, thrum]}, group: {...}}`
        and the summary over the samples (`type_ratio_thrum_over_pin`).
    """
    run, step = st["run"], int(st["step"])
    full = step < int(run["full_backprop_steps"])
    m.train()
    m.model.gradient_checkpointing = full
    rows = []
    try:
        for name, ids, pos, seed, R in fc.training_samples(run, step, samples):
            ids, pos = ids[None].to(dev), pos[None].to(dev)
            m.zero_grad(set_to_none=True)
            with torch.autocast(AMP["device"], dtype=torch.bfloat16):
                o = m(ids, labels=ids, position_ids=pos, num_loops=R, loop_seed=seed, full_backprop=full,
                      loss_reduction="sum")
            (o.loss / o.num_loss_tokens).backward()
            sq, zero, grp = {}, {}, {}
            for n, p in m.named_parameters():
                if p.grad is None:
                    continue
                g = p.grad.detach().float()
                gk = fc.group(n)
                grp[gk] = grp.get(gk, 0.0) + float(g.pow(2).sum())
                if ".scape." in f".{n}" and _is_type_param(n, p):
                    k = _kind(n)
                    per = g.reshape(2, -1).pow(2).sum(dim=1)
                    s = sq.setdefault(k, [0.0, 0.0])
                    z = zero.setdefault(k, [0, 0])
                    for ti in (0, 1):
                        s[ti] += float(per[ti])
                        z[ti] += int(per[ti] == 0)
            row = {"subset": name, "R": R, "loss": float(o.loss.detach()) / float(o.num_loss_tokens), "full_backprop": full,
                   "type": {k: [v[0] ** 0.5, v[1] ** 0.5] for k, v in sq.items()}, "zero": zero,
                   "group": {k: v ** 0.5 for k, v in grp.items()}}
            rows.append(row)
            print(json.dumps({"grad": name, "R": R, "loss": round(row["loss"], 4),
                              "type": {k: [round(x, 6) for x in v] for k, v in row["type"].items()},
                              "zero": zero}), flush=True)
            del o
    finally:
        m.zero_grad(set_to_none=True)
        m.model.gradient_checkpointing = False
        m.eval()
    ratio = {}
    for r in rows:
        for k, (gp, gt) in r["type"].items():
            ratio.setdefault(k, []).append(gt / gp if gp > 0 else float("inf"))
    return {"step": step, "full_backprop": full, "samples": rows,
            "type_ratio_thrum_over_pin": {k: {"mean": sum(v) / len(v), "min": min(v), "max": max(v)}
                                          for k, v in ratio.items()},
            "zero_grad_tensors": {k: [sum(r["zero"][k][i] for r in rows) for i in (0, 1)] for k in ratio}}


# ---------------------------------------------------------------------------
# kv: terminal KV sharing in decoding, per position band
# ---------------------------------------------------------------------------


@torch.no_grad()
def part_kv(m, pack: Path, langs: list[str], loops: list[int], docs: int, length: int, batch: int, check: int,
            edges: list[int], dev) -> dict:
    """Degradation of terminal KV sharing (`eval_kv_share.decode`, route a: from the first token), per position band.

    `eval_kv_share` と同じ文書（検証の先頭から、`length` 以上の長さの文書の先頭 `length` トークン）を使う。
    文書の途中で切らないので、位置はそのまま文書内の位置になる。

    Args:
        m: PrimulaForCausalLM in eval mode.
        pack (Path): Pack root.
        langs (list[str]): Subsets.
        loops (list[int]): Values of R.
        docs (int): Number of documents.
        length (int): Tokens per document.
        batch (int): Documents per decode batch.
        check (int): Documents for comparing the normal decode with the parallel forward (0 = skip).
        edges (list[int]): Position-band edges.
        dev: CUDA device.

    Returns:
        dict: `{lang/R{R}: {"nll_normal", "nll_terminal", "degradation", "bands": {...}, "seconds", ["check"]}}`.
    """
    bands = [(lo, min(hi, length)) for lo, hi in _bands(edges) if lo < length]
    out = {}
    for lang in langs:
        dd = kvs.load_docs(pack, lang, docs, length)
        for R in loops:
            t0 = time.time()
            row = {}
            if check:
                ids = dd[:check].to(dev)
                ref_nll, ref_lg = kvs.decode(m, ids, R, switch=length, keep_logits=True)
                par = m(ids, num_loops=R, return_logits=True).logits.float()  # fp32, as the decode (eval_kv_share)
                row["check"] = {"max_abs_logit_diff": float((par - ref_lg).abs().max()),
                                "nll_parallel": float(kvs.nll_from_logits(par, ids).mean()),
                                "nll_decode_normal": float(ref_nll.mean())}
                del par, ref_lg
            sums = {"normal": torch.zeros(length - 1, dtype=torch.float64),
                    "terminal": torch.zeros(length - 1, dtype=torch.float64)}
            n = 0
            for b in range(0, docs, batch):
                ids = dd[b:b + batch].to(dev)
                ref, _ = kvs.decode(m, ids, R, switch=length)
                ter, _ = kvs.decode(m, ids, R, switch=0)
                sums["normal"] += ref.double().sum(0).cpu()
                sums["terminal"] += ter.double().sum(0).cpu()
                n += ids.shape[0]
            # nll[:, t] predicts the token at position t + 1
            tpos = torch.arange(1, length)
            bres = {}
            for lo, hi in bands:
                sel = (tpos >= lo) & (tpos < hi)
                if sel.any():
                    a = float(sums["normal"][sel].sum()) / (n * int(sel.sum()))
                    b_ = float(sums["terminal"][sel].sum()) / (n * int(sel.sum()))
                    bres[_band_name(lo, hi)] = {"nll_normal": a, "nll_terminal": b_, "degradation": b_ - a}
            nn_ = float(sums["normal"].sum()) / (n * (length - 1))
            tn = float(sums["terminal"].sum()) / (n * (length - 1))
            row.update({"docs": n, "length": length, "nll_normal": nn_, "nll_terminal": tn, "degradation": tn - nn_,
                        "bands": bres, "seconds": time.time() - t0})
            out[f"{lang}/R{R}"] = row
            print(json.dumps({"kv": f"{lang}/R{R}", "degradation": round(row["degradation"], 5),
                              "bands": {k: round(v["degradation"], 5) for k, v in bres.items()},
                              **({"check": row["check"]} if "check" in row else {}),
                              "seconds": round(row["seconds"], 1)}), flush=True)
    return out


# ---------------------------------------------------------------------------
# ctx: the same predictions with the full window context vs a truncated context
# ---------------------------------------------------------------------------


def _nll(m, ids: torch.Tensor, pos: torch.Tensor, R: int, seed: int) -> torch.Tensor:
    """`(T-1,)` fp64 NLL of predicting ids[t+1] from position t (one window, no target masking)."""
    with torch.autocast(AMP["device"], dtype=torch.bfloat16):
        o = m(ids[None], position_ids=pos[None], num_loops=R, loop_seed=seed, return_logits=True)
    lg = o.logits[0, :-1].float()
    out = F.cross_entropy(lg, ids[1:], reduction="none").double()
    del o, lg
    return out


@torch.no_grad()
def part_ctx(m, val: dict, loops: list[int], seed: int, cuts: list[int], keeps: list[int], span: int, dev,
             seeds: int = 2) -> dict:
    """NLL of the same predictions with the full window context and with only the last `keep` tokens.

    切り口 s・保持長 k ごとに、窓の [s-k, s+span) を切り出し、切り口より前に始まった文書の位置を s-k から
    振り直して forward する。予測位置 i ∈ [s, s+span-1) のうち、次のトークンが同じ文書にあり（学習の loss 対象）、
    文書が s-k より前に始まっている（pos[i] > i-(s-k)）ものだけを、全文脈の forward の同じ予測と比べる。

    Args:
        m: PrimulaForCausalLM in eval mode.
        val (dict): Subset name -> PackedSubset (4K windows).
        loops (list[int]): Values of R.
        seed (int): Initial-state seed.
        cuts (list[int]): Window offsets s where the compared predictions start.
        keeps (list[int]): Context lengths k kept before s.
        span (int): Predictions per cut.
        dev: Device.
        seeds (int): Initial-state seeds averaged on both sides (seed, seed+1, ...).

    Returns:
        dict: `{subset/R{R}: {"s{s}_k{k}": {"tokens", "nll_full", "nll_trunc", "gain", "seed_spread",
        "ctx_full_mean", "ctx_trunc_mean"}}}`. `seed_spread` is the mean |NLL(full, seed j) − NLL(full, seed 0)|
        over j ≥ 1, taken on the same predictions.
    """
    res = {}
    for name, ds in val.items():
        T = ds.T
        for R in loops:
            acc = {}
            for w in range(ds.num_windows):
                ids, pos = ds.window(w)
                ids, pos = ids.to(dev), pos.to(dev)
                fulls = [_nll(m, ids, pos, R, seed + j) for j in range(seeds)]
                full = sum(fulls) / seeds
                for s in cuts:
                    e = min(s + span, T)
                    if s >= e:
                        continue
                    for k in keeps:
                        a = s - k
                        if a < 0:
                            continue
                        idx = torch.arange(a, e, device=dev)
                        npos = torch.minimum(pos[a:e], idx - a)  # the slice start becomes a document start
                        i = torch.arange(s, e - 1, device=dev)
                        sel = (pos[i + 1] != 0) & (pos[i] > i - a)
                        key = f"s{s}_k{k}"
                        c = acc.setdefault(key, {"n": 0, "full": 0.0, "trunc": 0.0, "cf": 0.0, "ct": 0.0,
                                                 "spread": [0.0] * max(seeds - 1, 0)})
                        if not bool(sel.any()):
                            continue
                        tr = sum(_nll(m, ids[a:e], npos, R, seed + j) for j in range(seeds)) / seeds
                        ii = i[sel]
                        for j in range(1, seeds):
                            c["spread"][j - 1] += float((fulls[j][ii] - fulls[0][ii]).sum())
                        c["n"] += int(sel.sum())
                        c["full"] += float(full[ii].sum())
                        c["trunc"] += float(tr[ii - a].sum())
                        c["cf"] += float((pos[ii] + 1).double().sum())
                        c["ct"] += float((npos[ii - a] + 1).double().sum())
                        del tr
                del full, fulls
            row = {}
            for key, c in acc.items():
                n = c["n"]
                row[key] = ({"tokens": n, "nll_full": c["full"] / n, "nll_trunc": c["trunc"] / n,
                             "gain": (c["trunc"] - c["full"]) / n,
                             "seed_spread": (sum(abs(x) for x in c["spread"]) / len(c["spread"]) / n
                                             if c["spread"] else None),
                             "ctx_full_mean": c["cf"] / n,
                             "ctx_trunc_mean": c["ct"] / n} if n else {"tokens": 0})
            res[f"{name}/R{R}"] = row
            print(json.dumps({"ctx": f"{name}/R{R}", **{k: ({"n": v["tokens"], "gain": round(v["gain"], 4),
                                                            "spread": v["seed_spread"] and round(v["seed_spread"], 4)}
                                                           if v["tokens"] else {"n": 0}) for k, v in row.items()}}),
                  flush=True)
    return res


# ---------------------------------------------------------------------------


def main() -> None:
    """Parse arguments, run the selected parts and write one JSON (rewritten after every part)."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", type=Path, required=True, help="state.pt of the run")
    p.add_argument("--parts", nargs="+", choices=PARTS, default=list(PARTS))
    p.add_argument("--subsets", nargs="+", default=["ja", "en", "math", "code"], help="pos / corolla")
    p.add_argument("--loop-subsets", nargs="+", default=["ja", "en"], help="loop")
    p.add_argument("--windows", type=int, default=32, help="validation windows per subset (training eval: 32)")
    p.add_argument("--loop-windows", type=int, default=8)
    p.add_argument("--loops", nargs="+", type=int, default=[2, 3, 4])
    p.add_argument("--bands", nargs="+", type=int, default=list(DEFAULT_BANDS))
    p.add_argument("--grad-samples", type=int, default=16)
    p.add_argument("--kv-langs", nargs="+", default=["ja", "en"])
    p.add_argument("--kv-docs", type=int, default=64)
    p.add_argument("--kv-length", type=int, default=1024)
    p.add_argument("--kv-batch", type=int, default=32)
    p.add_argument("--kv-check", type=int, default=2)
    p.add_argument("--ctx-subsets", nargs="+", default=["ja", "en", "math", "code"])
    p.add_argument("--ctx-cuts", nargs="+", type=int, default=[2048, 3072])
    p.add_argument("--ctx-keeps", nargs="+", type=int, default=[256, 1024])
    p.add_argument("--ctx-span", type=int, default=1024)
    p.add_argument("--ctx-seeds", type=int, default=2)
    p.add_argument("--backend", default="flex", choices=["flex", "sdpa"], help="attention of the parallel forward")
    p.add_argument("--device", default="cuda", help="cpu only for a smoke test of the logic on a small model")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    dev = torch.device(a.device)
    AMP["device"] = dev.type
    t0 = time.time()
    m, st = fc.load(a.ckpt, dev, a.backend)
    m.eval()
    run, seed = st["run"], int(st["run"]["seed"])
    if a.bands[-1] < int(run["seq_len"]):
        raise SystemExit(f"the last band edge {a.bands[-1]} must cover seq_len {run['seq_len']}")
    res = {"ckpt": str(a.ckpt), "step": int(st["step"]), "tokens": int(st["step"]) * int(run["global_batch"]) * int(run["seq_len"]),
           "rope_theta": m.config.rope_theta, "partial_rotary_factor": m.config.partial_rotary_factor,
           "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(a).items()}, "seconds": {}}
    del st["model"]
    st.pop("optimizer", None)
    print(f"[load] {a.ckpt} step={res['step']}", flush=True)

    def save() -> None:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        tmp = a.out.with_suffix(".tmp")
        tmp.write_text(json.dumps(res, indent=1))
        tmp.replace(a.out)

    def run_part(part: str) -> None:
        if part == "pos":
            res["pos"] = part_pos(m, _val_sets(run, a.subsets, a.windows), a.loops, seed, a.bands, dev,
                                  zero_diff="corolla" in a.parts)
        elif part == "loop":
            res["loop"] = part_loop(m, _val_sets(run, a.loop_subsets, a.loop_windows), seed, max(a.loops), dev)
        elif part == "corolla":
            res["corolla"] = part_corolla(m, _val_sets(run, a.subsets, a.loop_windows), a.loops, seed, dev)
        elif part == "grad":
            res["grad"] = part_grad(m, st, a.grad_samples, dev)
        elif part == "kv":
            res["kv"] = part_kv(m, Path(run["data"]), a.kv_langs, a.loops, a.kv_docs, a.kv_length, a.kv_batch,
                                a.kv_check, a.bands, dev)
        elif part == "ctx":
            res["ctx"] = part_ctx(m, _val_sets(run, a.ctx_subsets, a.windows), a.loops, seed, a.ctx_cuts,
                                  a.ctx_keeps, a.ctx_span, dev, a.ctx_seeds)

    for part in PARTS:
        if part not in a.parts:
            continue
        t = time.time()
        try:
            run_part(part)
        except torch.OutOfMemoryError as e:  # record and go on with the other parts
            m.zero_grad(set_to_none=True)
            m.model.gradient_checkpointing = False
            m.eval()
            res[part] = {"error": f"OutOfMemoryError: {str(e)[:300]}"}
            print(f"[{part}] out of memory, skipped", flush=True)
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        res["seconds"][part] = time.time() - t
        if dev.type == "cuda":
            res["peak_mem_gib"] = torch.cuda.max_memory_allocated() / 2**30
        save()
        print(f"[{part}] done in {res['seconds'][part]:.0f}s", flush=True)
    res["seconds"]["total"] = time.time() - t0
    save()
    print("RECHECK_DONE", flush=True)


if __name__ == "__main__":
    main()
