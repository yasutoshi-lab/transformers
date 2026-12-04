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
"""GPU smoke of Primula: backend equivalence, throughput and peak memory (design §3.1, §5.3).

1 GPU で次を測る。

* `equiv`: 小さいモデルで SDPA（参照）と FlexAttention の logits・勾配が一致するか（packing・窓・R=2..4）
* `speed`: 本番形状（既定 2B）で、系列長・R・逆伝播の方式・checkpointing ごとの tok/s とピークメモリ
  （AdamW の optimizer step まで含める）

Usage:
    python smoke_primula.py equiv
    python smoke_primula.py speed --seq 4096 --loops 2 3 4 --backend flex --steps 6
"""

from __future__ import annotations

import argparse
import json
import time

import torch

from transformers import PrimulaConfig, PrimulaForCausalLM


def equiv(args) -> None:
    """Compare SDPA and FlexAttention on a small packed batch."""
    torch.manual_seed(0)
    base = dict(vocab_size=1000, hidden_size=256, intermediate_size=512, num_attention_heads=4, num_key_value_heads=2,
                head_dim=64, rosette_layers=1, scape_layers=2, corolla_layers=1, gated_norm_rank=32, thrum_window=128)
    dev = "cuda"
    T = 1024
    x = torch.randint(0, 1000, (1, T), device=dev)
    pos = torch.cat([torch.arange(300), torch.arange(500), torch.arange(224)])[None].to(dev)
    report = {}
    for arm in ({"pollination": True, "readout": "corolla"}, {"pollination": False, "readout": "last"}):
        ms = {}
        for be in ("sdpa", "flex"):
            torch.manual_seed(0)
            m = PrimulaForCausalLM(PrimulaConfig(**base, **arm, attn_backend=be)).to(dev)
            ms[be] = m
        ms["flex"].load_state_dict(ms["sdpa"].state_dict())
        for R in (2, 3, 4):
            out, grads = {}, {}
            for be, m in ms.items():
                m.zero_grad()
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=not args.fp32):
                    o = m(x, labels=x, position_ids=pos, num_loops=R, loop_seed=1, fused_loss=False, return_logits=True)
                o.loss.backward()
                out[be] = o.logits.float()
                grads[be] = torch.cat([p.grad.flatten().float() for p in m.parameters() if p.grad is not None])
            dl = (out["sdpa"] - out["flex"]).abs().max().item()
            dg = ((grads["sdpa"] - grads["flex"]).norm() / grads["sdpa"].norm()).item()
            report[f"pollination={arm['pollination']} R={R}"] = {"max_abs_logit_diff": dl, "rel_grad_diff": dg}
    print(json.dumps(report, indent=1))


def speed(args) -> None:
    """Measure tok/s and peak memory of training steps on the production shape."""
    dev = "cuda"
    cfg = PrimulaConfig(attn_backend=args.backend, **json.loads(args.config))
    torch.manual_seed(0)
    model = PrimulaForCausalLM(cfg).to(dev)
    if args.ckpt:
        model.gradient_checkpointing_enable()
    if args.compile:
        model.model.compile_blocks()
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-5, fused=True)
    nparam = sum(p.numel() for p in model.parameters())
    T = args.seq
    results = []
    for R in args.loops:
        for full in args.full_backprop:
            torch.cuda.reset_peak_memory_stats()
            times = []
            static = torch.cuda.memory_allocated() / 2**30
            for step in range(args.steps):
                x = torch.randint(0, cfg.vocab_size, (1, T), device=dev)
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    out = model(x, labels=x, num_loops=R, full_backprop=bool(full), loop_seed=step)
                out.loss.backward()
                opt.step()
                opt.zero_grad(set_to_none=True)
                torch.cuda.synchronize()
                times.append(time.perf_counter() - t0)
            warm = times[args.warmup:] or times
            dt = sum(warm) / len(warm)
            row = {"seq": T, "R": R, "full_backprop": bool(full), "ckpt": args.ckpt, "compile": args.compile, "backend": args.backend,
                   "tok_s": T / dt, "step_s": dt, "peak_gib": torch.cuda.max_memory_allocated() / 2**30, "static_gib": static,
                   "loss": float(out.loss), "params_b": nparam / 1e9}
            print(json.dumps(row), flush=True)
            results.append(row)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["equiv", "speed"])
    p.add_argument("--seq", type=int, default=4096)
    p.add_argument("--loops", type=int, nargs="+", default=[2, 3, 4])
    p.add_argument("--full-backprop", type=int, nargs="+", default=[0])
    p.add_argument("--backend", default="flex")
    p.add_argument("--ckpt", action="store_true")
    p.add_argument("--compile", action="store_true", help="speed: torch.compile the MLP and the pre-norms of each layer")
    p.add_argument("--fp32", action="store_true", help="equiv: run without autocast")
    p.add_argument("--steps", type=int, default=6)
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--config", default="{}", help="JSON overrides of PrimulaConfig")
    args = p.parse_args()
    {"equiv": equiv, "speed": speed}[args.mode](args)


if __name__ == "__main__":
    main()
