#!/usr/bin/env python
"""Q3 の補助評価: Corolla の差の項 d を 0 にしたときの検証 NLL の悪化と、W_d / W_m のノルム比（設計書 §6.2）。

学習時と同じ検証窓・初期状態のシードで、`zero_corolla_diff` の有無を比べる（d=0 は H と同じ形の読み出しになる）。
"""
import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_primula as tp  # noqa: E402

from transformers import PrimulaConfig, PrimulaForCausalLM  # noqa: E402


@torch.no_grad()
def run(model, val, loops, seed, dev, zero):
    res = {}
    for name, ds in val.items():
        for R in loops:
            tot, cnt = 0.0, 0
            for w in range(ds.num_windows):
                ids, pos = ds.window(w)
                ids, pos = ids[None].to(dev), pos[None].to(dev)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    o = model(ids, labels=ids, position_ids=pos, num_loops=R, loop_seed=seed, loss_reduction="sum",
                              zero_corolla_diff=zero)
                tot += float(o.loss)
                cnt += int(o.num_loss_tokens)
            res[f"{name}/R{R}"] = tot / max(cnt, 1)
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--data", type=Path, default=Path("~/primula-work/pack").expanduser())
    p.add_argument("--loops", default="2,3,4,5,6")
    p.add_argument("--val-windows", type=int, default=32)
    p.add_argument("--seed", type=int, default=20261204)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    dev = torch.device("cuda")
    ck = sorted(a.run.glob("ckpt-*/state.pt"), key=lambda q: int(q.parent.name.split("-")[1]))[-1]
    cfg = PrimulaConfig.from_json_file(str(ck.parent / "config.json"))
    cfg.attn_backend = "flex"
    m = PrimulaForCausalLM(cfg)
    m.load_state_dict(torch.load(ck, map_location="cpu", weights_only=False)["model"])
    m = m.to(dev).eval()
    val = {}
    for n in ("ja", "en", "math", "code"):
        ds = tp.PackedSubset(a.data / n / "validation", 4096)
        ds.num_windows = min(ds.num_windows, a.val_windows)
        val[n] = ds
    loops = [int(x) for x in a.loops.split(",")]
    base = run(m, val, loops, a.seed, dev, False)
    zero = run(m, val, loops, a.seed, dev, True)
    ro = m.model.readout
    out = {"ckpt": str(ck), "nll": base, "nll_zero_diff": zero,
           "worsening": {k: zero[k] - base[k] for k in base},
           "norm_w_d": float(ro.w_d.weight.norm()), "norm_w_m": float(ro.w_m.weight.norm()),
           "ratio_w_d_over_w_m": float(ro.w_d.weight.norm() / ro.w_m.weight.norm())}
    a.out.write_text(json.dumps(out, indent=1))
    for k in base:
        print(f"{k:10s} nll={base[k]:.4f} zero_diff={zero[k]:.4f} worse={zero[k] - base[k]:+.4f}", flush=True)
    print(json.dumps({k: out[k] for k in ("norm_w_d", "norm_w_m", "ratio_w_d_over_w_m")}), flush=True)
    print("COROLLA_DONE", flush=True)


if __name__ == "__main__":
    main()
