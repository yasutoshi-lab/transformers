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
"""FP8 branch comparison of design §5.2.

* `layers`: 分岐点の同じ checkpoint を bf16 と FP8 で前向き・逆向きに通し、ループごとの状態・K/V・loss・
  勾配の差と、1 GPU での速度（前向き＋逆向きの tok/s）を測る。サンプルと R は学習の step `--step` のものを使う
* `branch`: 本線と FP8 の枝の train.jsonl を `--from`+1..`--to` の全 step で比べる（loss の差・tok/s の比。
  欠けた step があれば止める）。tok/s は学習の step（前向き・逆向き・optimizer）の時間で、監視・評価・保存を
  含まない。両方の終点の checkpoint を共通の bf16 で評価し（検証 NLL・§6.2 の指標）、採用の条件
  （実験前に固定）の判定材料を出す。終端共有の KV での NLL の劣化は、両方の終点に `eval_kv_share.py --ckpt` を
  同じ引数で走らせ、R=3・4 の劣化の差を取る

Usage:
    python fp8_compare.py layers --ckpt <out>/milestones/ckpt-0003000/state.pt --recipe mx --out cmp-layers.json
    python fp8_compare.py branch --main <out> --branch <fp8-out> --from 3000 --to 3500 --out cmp-branch.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_primula as tp  # noqa: E402

from transformers import PrimulaConfig, PrimulaForCausalLM  # noqa: E402
from transformers.models.primula.modeling_primula import (  # noqa: E402
    convert_to_fp8,
    make_loop_seed,
    sample_num_loops,
)


def _rel(a, b) -> float:
    return float((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-30))


def load(state: Path, dev, backend: str = "flex") -> tuple[PrimulaForCausalLM, dict]:
    cfg = PrimulaConfig.from_json_file(str(state.parent / "config.json"))
    cfg.attn_backend = backend
    st = torch.load(state, map_location="cpu", weights_only=False)
    m = PrimulaForCausalLM(cfg)
    m.load_state_dict(st["model"])
    return m.to(dev), st


def training_samples(run: dict, step: int, n: int, world: int = 2):
    """The first `n` samples (rank 0 and 1 alternately) of training step `step`, with their R and seed."""
    ratios = json.loads(run["ratios"])
    data = Path(run["data"])
    T, gb = int(run["seq_len"]), int(run["global_batch"])
    train = {k: tp.PackedSubset(data / k / "train", T) for k in ratios}
    mix = tp.Mixture(train, ratios, int(run["total_steps"]) * gb, int(run["seed"]))
    choices = tuple(int(x) for x in run["loop_choices"].split(","))
    probs = tuple(float(x) for x in run["loop_probs"].split(","))
    out = []
    for i in range(n):
        micro, rank = divmod(i, world)
        g = step * gb + micro * world + rank
        name, ids, pos = mix.get(g)
        seed = make_loop_seed(int(run["seed"]), step, rank, micro)
        out.append((name, ids, pos, seed, sample_num_loops(seed, choices, probs)))
    return out


def fwd_bwd(m, ids, pos, seed, R, full: bool):
    m.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        o = m(ids, labels=ids, position_ids=pos, num_loops=R, loop_seed=seed, full_backprop=full,
              loss_reduction="sum", output_loop_states=True)
    o.loss.backward()
    grads = {n: q.grad.detach().float().cpu() for n, q in m.named_parameters() if q.grad is not None}
    states = [s.detach().float().cpu() for s in o.loop_states]
    kvs = [None if kv is None else [(k.detach().float().cpu(), v.detach().float().cpu()) for k, v in kv]
           for kv in o.loop_kvs]
    return float(o.loss) / float(o.num_loss_tokens), states, kvs, grads


def group(name: str) -> str:
    for g in ("rosette", "scape", "corolla", "readout", "injection", "embed_tokens"):
        if f".{g}" in name or name.startswith(g):
            return g
    return "other"


def cmd_layers(a) -> dict:
    dev = torch.device("cuda")
    m, st = load(a.ckpt, dev)
    run = st["run"]
    step = st["step"]
    full = step < int(run["full_backprop_steps"])
    samples = training_samples(run, step, a.samples)
    res = {"ckpt": str(a.ckpt), "step": step, "recipe": a.recipe, "samples": []}
    for name, ids, pos, seed, R in samples:
        ids, pos = ids[None].to(dev), pos[None].to(dev)
        convert_to_fp8(m, None)
        l0, s0, k0, g0 = fwd_bwd(m, ids, pos, seed, R, full)
        convert_to_fp8(m, a.recipe)
        l1, s1, k1, g1 = fwd_bwd(m, ids, pos, seed, R, full)
        row = {"subset": name, "R": R, "loss_bf16": l0, "loss_fp8": l1, "loss_diff": l1 - l0}
        for r in range(len(s0)):
            row[f"state/{r + 1}"] = _rel(s1[r], s0[r])
            if k0[r] is not None:
                dk = [_rel(x[0], y[0]) for x, y in zip(k1[r], k0[r])]
                dv = [_rel(x[1], y[1]) for x, y in zip(k1[r], k0[r])]
                row[f"k/{r + 1}"] = {"mean": sum(dk) / len(dk), "max": max(dk)}
                row[f"v/{r + 1}"] = {"mean": sum(dv) / len(dv), "max": max(dv)}
        gg = {}
        for n in g0:
            gg.setdefault(group(n), []).append(_rel(g1[n], g0[n]))
        row["grad"] = {k: {"mean": sum(v) / len(v), "max": max(v)} for k, v in gg.items()}
        res["samples"].append(row)
        print(json.dumps({k: v for k, v in row.items() if not isinstance(v, dict)}), flush=True)
    # speed: forward + backward of one 4K sample at the most common R (2), after warmup, compiled blocks
    m.model.compile_blocks()
    name, ids, pos, seed, _ = samples[0]
    ids, pos = ids[None].to(dev), pos[None].to(dev)
    speed = {}
    for rec in (None, a.recipe):
        convert_to_fp8(m, rec)
        for i in range(a.warmup + a.iters):
            if i == a.warmup:
                torch.cuda.synchronize()
                t0 = time.perf_counter()
            m.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                o = m(ids, labels=ids, position_ids=pos, num_loops=2, loop_seed=seed, loss_reduction="sum")
            o.loss.backward()
        torch.cuda.synchronize()
        speed[rec or "bf16"] = ids.numel() * a.iters / (time.perf_counter() - t0)
    speed["ratio"] = speed[a.recipe] / speed["bf16"]
    res["speed_tok_s"] = speed
    print(json.dumps({"speed": speed}), flush=True)
    return res


def _train_rows(out: Path) -> dict[int, dict]:
    """Step rows of train.jsonl. A step re-run after a crash is logged again: the later line wins.

    クラッシュで途中まで書かれた行は飛ばす。
    """
    rows = {}
    for line in (out / "train.jsonl").read_text().splitlines():
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if "loss" in r:
            rows[r["step"]] = r
    return rows


def _ckpt_at(out: Path, step: int) -> Path:
    for d in (out / f"ckpt-{step:07d}", out / "milestones" / f"ckpt-{step:07d}"):
        if (d / "state.pt").exists():
            return d / "state.pt"
    raise SystemExit(f"no checkpoint of step {step} under {out}")


def cmd_branch(a) -> dict:
    dev = torch.device("cuda")
    main, br = _train_rows(a.main), _train_rows(a.branch)
    want = range(a.from_ + 1, a.to + 1)
    lost = {tag: [s for s in want if s not in rows] for tag, rows in (("main", main), ("fp8", br))}
    if any(lost.values()) and not a.allow_missing:
        raise SystemExit(f"steps missing from train.jsonl: { {k: v[:10] for k, v in lost.items() if v} }")
    steps = [s for s in want if s in main and s in br]
    if not steps:
        raise SystemExit("no overlapping steps")
    d = [br[s]["loss"] - main[s]["loss"] for s in steps]
    tail = steps[-min(50, len(steps)) :]
    res = {
        "steps": [steps[0], steps[-1], len(steps)],
        "train_loss_diff_mean": sum(d) / len(d),
        "train_loss_diff_last50": sum(br[s]["loss"] - main[s]["loss"] for s in tail) / len(tail),
        "tok_s_ratio_median": sorted(br[s]["tok_s"] / main[s]["tok_s"] for s in steps)[len(steps) // 2],
        # R and the samples are functions of (seed, step, rank, micro), so rank 0's R histogram is a fingerprint
        "same_R": all(br[s].get("R_rank0") == main[s].get("R_rank0") for s in steps),
        "missing_steps": {k: len(v) for k, v in lost.items()},
    }
    evals = {}
    for tag, out in (("main", a.main), ("fp8", a.branch)):
        ck = _ckpt_at(out, a.to)
        m, st = load(ck, dev)
        run = st["run"]
        T = int(run["seq_len"])
        val = {}
        for n in json.loads(run["ratios"]):
            vp = Path(run["data"]) / n / "validation"
            ds = tp.PackedSubset(vp, T)
            ds.num_windows = min(ds.num_windows, a.val_windows)
            val[n] = ds
        ev = tp.evaluate(m, val, [2, 3, 4], int(run["seed"]), dev)
        ids, pos = val[sorted(val)[0]].window(0)
        ls = tp.loop_stats(m, ids[None].to(dev), pos[None].to(dev), int(run["seed"]))
        evals[tag] = {"ckpt": str(ck), "eval": ev, "loop_stats": ls}
        del m
        torch.cuda.empty_cache()
    res["eval"] = evals
    me, fe = evals["main"]["eval"], evals["fp8"]["eval"]
    res["val_nll_diff"] = {k: fe[k] - me[k] for k in me}
    ml, fl = evals["main"]["loop_stats"], evals["fp8"]["loop_stats"]
    res["loop_stats_rel_change"] = {k: (fl[k] - ml[k]) / max(abs(ml[k]), 1e-12) for k in ml if k in fl}
    print(json.dumps({k: v for k, v in res.items() if k != "eval"}, indent=1), flush=True)
    return res


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    pl = sub.add_parser("layers")
    pl.add_argument("--ckpt", type=Path, required=True)
    pl.add_argument("--recipe", choices=["tensor", "mx"], required=True)
    pl.add_argument("--samples", type=int, default=4)
    pl.add_argument("--warmup", type=int, default=3)
    pl.add_argument("--iters", type=int, default=5)
    pl.add_argument("--out", type=Path, required=True)
    pb = sub.add_parser("branch")
    pb.add_argument("--main", type=Path, required=True)
    pb.add_argument("--branch", type=Path, required=True)
    pb.add_argument("--from", dest="from_", type=int, default=3000)
    pb.add_argument("--to", type=int, default=3500)
    pb.add_argument("--val-windows", type=int, default=32)
    pb.add_argument("--allow-missing", action="store_true", help="compare only the steps both logs have")
    pb.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    res = cmd_layers(a) if a.cmd == "layers" else cmd_branch(a)
    a.out.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
