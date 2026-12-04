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
"""Pretrain Primula with DDP (design v2.1 §2.1, §3.2, §3.5, §5.1).

* データ: `pack_primula_data.py` の出力（サブセットごとの uint32 トークン列）を、系列長 T の窓に切って使う。
  窓の先頭と文書の先頭で position_ids を 0 に戻す（モデルは位置 0 を予測するラベルを loss から除く）。
  サブセットの混合比どおりの窓を、シードから決まる順序で並べる。サンプル番号は (step, micro-step, rank) の関数なので、
  checkpoint からの再開で同じ系列が出る
* 1 系列 / micro-step / GPU。R と h_0 のシードは「グローバルシード・step・rank・micro-step」から決める
* loss の正規化: step の開始時に全 rank・全 micro-step の loss 対象トークン数 N を all-reduce し、各 micro-step の
  loss の和に W/N を掛ける（DDP の勾配平均を打ち消して global token mean にする）
* 最初の `--full-backprop-steps` は全ループに逆伝播し（checkpointing あり）、以降は TBPTT（checkpointing なし）
* 学習率: warmup のあと、`--schedule wsd` は一定（`--decay-steps` > 0 なら最後に 0 まで線形に減衰）、
  `cosine` は 0 まで cosine
* §5.1 の監視（`--monitor-every`）: テンソルごとの「fp32 の原本で値が変わらなかった要素の割合」・更新量の分位点・
  bf16 で値が変わった要素の割合・ゼロ中心 norm の実効倍率が 1 から動いた割合、型ごとの勾配ノルム、入力注入の係数、
  Corolla の W_d / W_m のノルム比
* 停止枠（`primula_schedule.py`）: 停止枠の `--blackout-margin` 秒前になったら checkpoint を保存して終了コード 0 で
  抜け、`out/PAUSED` を置く。再開は launcher（`run_primula.sh`）が行う

Usage:
    torchrun --nproc_per_node 2 train_primula.py --model-config configs/primula-2b.json \
        --data ~/primula-work/pack --out ~/primula-work/runs/2b
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

sys.path.insert(0, str(Path(__file__).resolve().parent))
import primula_schedule  # noqa: E402

from transformers import PrimulaConfig, PrimulaForCausalLM  # noqa: E402
from transformers.models.primula.modeling_primula import (  # noqa: E402
    PrimulaAttention,
    PrimulaGatedNorm,
    PrimulaInjection,
    PrimulaRMSNorm,
    make_loop_seed,
    sample_num_loops,
)


# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------


class PackedSubset:
    """Flat token stream of one subset (all pack files in manifest order), cut into windows of length T.

    1 サブセットのトークン列（pack のファイルを manifest の順に連結）を、長さ T の重ならない窓として読む。

    Args:
        root (Path): Pack directory with `manifest.json`.
        seq_len (int): Window length T.
    """

    def __init__(self, root: Path, seq_len: int):
        self.root = Path(root)
        self.T = seq_len
        man = json.loads((self.root / "manifest.json").read_text())
        self.toks, starts, offs = [], [], [0]
        for f in man["files"]:
            stem = Path(f["file"]).stem
            t = np.memmap(self.root / f"{stem}.tok", dtype=np.uint32, mode="r")
            lens = np.fromfile(self.root / f"{stem}.len", dtype=np.uint32).astype(np.int64)
            self.toks.append(t)
            starts.append(offs[-1] + np.concatenate([[0], np.cumsum(lens)[:-1]]))
            offs.append(offs[-1] + len(t))
        self.file_off = np.asarray(offs, dtype=np.int64)
        self.doc_starts = np.concatenate(starts)
        self.num_windows = int(self.file_off[-1] // self.T)

    def _read(self, a: int, b: int) -> np.ndarray:
        out, i = [], int(np.searchsorted(self.file_off, a, side="right") - 1)
        while a < b:
            lo, hi = self.file_off[i], self.file_off[i + 1]
            take = min(b, hi)
            out.append(np.asarray(self.toks[i][a - lo : take - lo]))
            a, i = take, i + 1
        return np.concatenate(out)

    def window(self, w: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(input_ids, position_ids)` of window `w` as int64 tensors of shape `(T,)`."""
        a, b = w * self.T, (w + 1) * self.T
        ids = torch.from_numpy(self._read(a, b).astype(np.int64))
        idx = np.arange(a, b)
        last = self.doc_starts[np.searchsorted(self.doc_starts, idx, side="right") - 1]
        pos = idx - np.maximum(last, a)
        return ids, torch.from_numpy(pos.astype(np.int64))


class Mixture:
    """Deterministic order of (subset, window) samples following the mixture ratios.

    混合比どおりに各サブセットの窓を割り当て、シードで並べ替えた順序。サンプル番号 g から (subset, window) が決まる。

    Args:
        subsets (dict[str, PackedSubset]): Subset name -> data.
        ratios (dict[str, float]): Subset name -> ratio (sums to 1).
        total (int): Number of samples of the whole run.
        seed (int): Order seed.

    Raises:
        ValueError: If a subset does not have enough windows.
    """

    def __init__(self, subsets: dict, ratios: dict, total: int, seed: int):
        self.names = list(subsets)
        self.subsets = subsets
        counts = [int(round(total * ratios[n])) for n in self.names]
        counts[-1] = total - sum(counts[:-1])
        rng = np.random.default_rng(seed)
        self.counts = dict(zip(self.names, counts))
        for n, c in self.counts.items():
            if c > subsets[n].num_windows:
                raise ValueError(f"subset {n} has {subsets[n].num_windows} windows but {c} are needed")
        label = np.concatenate([np.full(c, i, dtype=np.int8) for i, c in enumerate(counts)])
        rng.shuffle(label)
        self.label = label
        occ = np.zeros(total, dtype=np.int64)
        for i in range(len(self.names)):
            m = label == i
            occ[m] = np.arange(int(m.sum()))
        self.occurrence = occ
        self.perm = [rng.permutation(subsets[n].num_windows)[:c] for n, c in zip(self.names, counts)]

    def __len__(self):
        return len(self.label)

    def get(self, g: int) -> tuple[str, torch.Tensor, torch.Tensor]:
        i = int(self.label[g])
        n = self.names[i]
        ids, pos = self.subsets[n].window(int(self.perm[i][self.occurrence[g]]))
        return n, ids, pos


def loss_tokens(pos: torch.Tensor) -> int:
    """Loss-target count of one window: T-1 shifted targets minus those at a document start."""
    return int((pos[1:] != 0).sum())


# ---------------------------------------------------------------------------
# optimisation helpers
# ---------------------------------------------------------------------------


def param_groups(model: PrimulaForCausalLM, wd: float) -> list[dict]:
    """AdamW groups. No decay for norms, embeddings, type params, injection, GatedNorm gates and gate biases."""
    no_decay = set()
    for mod in model.modules():
        if isinstance(mod, (PrimulaRMSNorm, PrimulaGatedNorm, PrimulaInjection)):
            no_decay.update(id(p) for p in mod.parameters())
        if isinstance(mod, PrimulaAttention):
            no_decay.add(id(mod.gate_bias))
    no_decay.add(id(model.model.embed_tokens.weight))
    dec = [p for p in model.parameters() if id(p) not in no_decay]
    nod = [p for p in model.parameters() if id(p) in no_decay]
    return [{"params": dec, "weight_decay": wd}, {"params": nod, "weight_decay": 0.0}]


def lr_at(step: int, a) -> float:
    """Learning rate of `step` (0-based) for the warmup + WSD / cosine schedules."""
    if step < a.warmup_steps:
        return a.lr * (step + 1) / a.warmup_steps
    if a.schedule == "cosine":
        prog = (step - a.warmup_steps) / max(1, a.total_steps - a.warmup_steps)
        return a.lr * 0.5 * (1 + math.cos(math.pi * min(prog, 1.0)))
    if a.decay_steps > 0 and step >= a.total_steps - a.decay_steps:
        return a.lr * max(0.0, (a.total_steps - step) / a.decay_steps)
    return a.lr


# ---------------------------------------------------------------------------
# monitoring (design §5.1, §6.2)
# ---------------------------------------------------------------------------


_ZC_SUFFIXES = ("norm.weight", "q_norm.weight", "k_norm.weight")


@torch.no_grad()
def update_stats(model, before: dict[str, torch.Tensor], sample: int = 1 << 20) -> dict:
    """Per-tensor statistics of the optimizer update that just happened."""
    out = {}
    for n, p in model.named_parameters():
        prev = before[n]
        d = (p - prev).flatten()
        row = {
            "unchanged_fp32": float((d == 0).float().mean()),
            "changed_bf16": float((p.bfloat16() != prev.bfloat16()).float().mean()),
        }
        ad = d.abs()
        if ad.numel() > sample:
            ad = ad[torch.randint(0, ad.numel(), (sample,), device=ad.device)]
        q = torch.quantile(ad.float(), torch.tensor([0.5, 0.99], device=ad.device))
        row["delta_p50"], row["delta_p99"] = float(q[0]), float(q[1])
        if n.endswith(_ZC_SUFFIXES):
            row["scale_moved_bf16"] = float(((1 + p).bfloat16() != 1).float().mean())
        out[n] = row
    return out


@torch.no_grad()
def model_stats(model) -> dict:
    """Injection coefficients, type-param gradient norms and Corolla readout norms."""
    m = model.model
    out = {}
    if hasattr(m, "injection"):
        a, b = m.injection.coefficients()
        out["inj_A_bar"] = [float(a.min()), float(a.mean()), float(a.max())]
        out["inj_B_bar"] = [float(b.min()), float(b.mean()), float(b.max())]
        tg = {}
        for n, p in m.scape.named_parameters():
            if p.dim() >= 1 and p.shape[0] == 2 and ("norm.weight" in n or "gate_bias" in n) and p.grad is not None:
                g = p.grad.reshape(2, -1).norm(dim=1)
                tg[n] = [float(g[0]), float(g[1])]
        out["type_grad_norm"] = tg
        ro = m.readout
        out["readout_w_m_norm"] = float(ro.w_m.weight.norm())
        if hasattr(ro, "w_d"):
            out["readout_w_d_norm"] = float(ro.w_d.weight.norm())
    return out


@torch.no_grad()
def evaluate(model, val: dict, loops: list[int], seed: int, dev) -> dict:
    """Validation loss per subset and R (fixed initial-state seed)."""
    model.eval()
    res = {}
    for name, ds in val.items():
        for R in loops:
            tot, cnt = 0.0, 0
            for w in range(ds.num_windows):
                ids, pos = ds.window(w)
                ids, pos = ids[None].to(dev), pos[None].to(dev)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    o = model(ids, labels=ids, position_ids=pos, num_loops=R, loop_seed=seed, loss_reduction="sum")
                tot += float(o.loss)
                cnt += int(o.num_loss_tokens)
            res[f"{name}/R{R}"] = tot / max(cnt, 1)
    model.train()
    return res


# ---------------------------------------------------------------------------
# checkpoints
# ---------------------------------------------------------------------------


def latest_ckpt(out: Path) -> Path | None:
    c = sorted(out.glob("ckpt-*/state.pt"), key=lambda p: int(p.parent.name.split("-")[1]))
    return c[-1] if c else None


RUN_KEYS = ("data", "ratios", "seq_len", "global_batch", "total_steps", "lr", "warmup_steps", "schedule",
            "decay_steps", "full_backprop_steps", "loop_choices", "loop_probs", "seed", "weight_decay", "clip")


def run_signature(a, world: int, model) -> dict:
    """Settings that must not change across a resume (sample order, R / h0 draws, schedule, model)."""
    sig = {k: str(getattr(a, k)) for k in RUN_KEYS}
    sig["world"] = world
    cfg = {k: v for k, v in model.config.to_diff_dict().items() if k not in ("transformers_version", "_name_or_path")}
    sig["model"] = json.dumps(cfg, sort_keys=True, default=str)
    return sig


def save_ckpt(out: Path, step: int, model, opt, keep: int, run: dict | None = None) -> None:
    d = out / f"ckpt-{step:07d}"
    if (d / "state.pt").exists():  # same step already saved (e.g. pause right after a periodic save)
        return
    tmp = out / f".tmp-ckpt-{step:07d}"
    tmp.mkdir(parents=True, exist_ok=True)
    torch.save({"step": step, "model": model.state_dict(), "opt": opt.state_dict(), "run": run}, tmp / "state.pt")
    model.config.save_pretrained(tmp)
    if d.exists():  # leftover without state.pt
        import shutil

        shutil.rmtree(d)
    tmp.rename(d)
    olds = sorted(out.glob("ckpt-*"), key=lambda p: int(p.name.split("-")[1]))
    for o in olds[:-keep]:
        if int(o.name.split("-")[1]) % 5000 == 0:  # keep milestones
            continue
        import shutil

        shutil.rmtree(o)


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model-config", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True, help="dir with <subset>/train and <subset>/validation packs")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--ratios", default='{"ja": 0.4, "en": 0.4, "math": 0.1, "code": 0.1}')
    p.add_argument("--seq-len", type=int, default=4096)
    p.add_argument("--global-batch", type=int, default=256, help="sequences per optimizer step")
    p.add_argument("--total-steps", type=int, default=40_055)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--warmup-steps", type=int, default=2000)
    p.add_argument("--schedule", choices=["wsd", "cosine"], default="wsd")
    p.add_argument("--decay-steps", type=int, default=0, help="wsd: final linear decay (0 = none, decay in Mid)")
    p.add_argument("--beta1", type=float, default=0.9)
    p.add_argument("--beta2", type=float, default=0.95)
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--clip", type=float, default=1.0)
    p.add_argument("--full-backprop-steps", type=int, default=2000)
    p.add_argument("--loop-choices", default="2,3,4")
    p.add_argument("--loop-probs", default="0.60,0.25,0.15")
    p.add_argument("--seed", type=int, default=20261204)
    p.add_argument("--save-every", type=int, default=500)
    p.add_argument("--keep", type=int, default=3)
    p.add_argument("--eval-every", type=int, default=2000)
    p.add_argument("--eval-loops", default="2,3,4")
    p.add_argument("--val-windows", type=int, default=32)
    p.add_argument("--monitor-every", type=int, default=100)
    p.add_argument("--log-every", type=int, default=1)
    p.add_argument("--blackout", type=int, default=1, help="obey the ws3/ws1 blackout windows")
    p.add_argument("--blackout-margin", type=float, default=600.0)
    p.add_argument("--max-steps-this-run", type=int, default=0, help="stop after this many steps (smoke)")
    p.add_argument("--no-compile", action="store_true")
    a = p.parse_args()

    dist.init_process_group("nccl", timeout=dt.timedelta(minutes=30))
    rank, world = dist.get_rank(), dist.get_world_size()
    local = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local)
    dev = torch.device("cuda", local)
    if a.global_batch % world:
        raise SystemExit("global batch must be divisible by world size")
    accum = a.global_batch // world
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "PAUSED").unlink(missing_ok=True) if rank == 0 else None
    log = open(a.out / "train.jsonl", "a") if rank == 0 else None
    mon = open(a.out / "monitor.jsonl", "a") if rank == 0 else None

    ratios = json.loads(a.ratios)
    train = {n: PackedSubset(a.data / n / "train", a.seq_len) for n in ratios}
    val = {}
    for n in ratios:
        vp = a.data / n / "validation"
        if (vp / "manifest.json").exists():
            ds = PackedSubset(vp, a.seq_len)
            ds.num_windows = min(ds.num_windows, a.val_windows)
            val[n] = ds
    mix = Mixture(train, ratios, a.total_steps * a.global_batch, a.seed)
    choices = tuple(int(x) for x in a.loop_choices.split(","))
    probs = tuple(float(x) for x in a.loop_probs.split(","))
    eval_loops = [int(x) for x in a.eval_loops.split(",")]

    cfg = PrimulaConfig.from_json_file(str(a.model_config))
    cfg.attn_backend = "flex"
    torch.manual_seed(a.seed)
    model = PrimulaForCausalLM(cfg)
    # 名前ごとの乱数で初期化し、構成の違うアーム（例: G と H）でも共通パラメータの初期値をそろえる
    model.init_weights_by_name(a.seed)
    model = model.to(dev)
    opt = torch.optim.AdamW(param_groups(model, a.weight_decay), lr=a.lr, betas=(a.beta1, a.beta2), fused=True)
    run = run_signature(a, world, model)
    start = 0
    ck = latest_ckpt(a.out)
    if ck is not None:
        st = torch.load(ck, map_location="cpu", weights_only=False)  # CPU: do not leave a GPU copy behind
        saved = st.get("run")
        if saved is None:
            if rank == 0:
                print("[resume] checkpoint has no run signature; skipping the consistency check", flush=True)
        else:
            diff = {k: (saved.get(k), v) for k, v in run.items() if saved.get(k) != v}
            if diff:
                raise SystemExit(f"[resume] settings differ from {ck}: {diff}")
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        start = st["step"]
        del st
        if rank == 0:
            print(f"[resume] {ck} step={start}", flush=True)
    if not a.no_compile:
        model.model.compile_blocks()
    ddp = DDP(model, device_ids=[local], gradient_as_bucket_view=True)
    if rank == 0:
        nparam = sum(q.numel() for q in model.parameters())
        print(json.dumps({"params": nparam, "world": world, "accum": accum, "mixture": mix.counts,
                          "windows": {n: d.num_windows for n, d in train.items()}}), flush=True)

    def maybe_pause(step: int, step_seconds: float) -> bool:
        if not a.blackout:
            return False
        flag = torch.zeros(1, device=dev)
        if rank == 0:
            ahead = a.blackout_margin + 2 * step_seconds + extra_seconds  # extra: the slowest eval + save so far
            flag[0] = float(primula_schedule.seconds_until_blackout() < ahead)
        dist.broadcast(flag, 0)
        return bool(flag.item())

    step_seconds = 0.0
    extra_seconds = 0.0
    skipped = 0
    steps_this_run = 0
    for step in range(start, a.total_steps):
        if maybe_pause(step, step_seconds):
            if rank == 0:
                save_ckpt(a.out, step, model, opt, a.keep, run)
                resume = primula_schedule.next_resume_time()
                (a.out / "PAUSED").write_text(json.dumps({
                    "paused_at": dt.datetime.now(primula_schedule.TZ).isoformat(),
                    "resume_after": resume.isoformat() if resume else None, "step": step}))
                print(f"[pause] blackout ahead, saved step={step}", flush=True)
            dist.barrier()
            break
        t0 = time.perf_counter()
        full = step < a.full_backprop_steps
        model.model.gradient_checkpointing = full  # warmup: all loops backpropagate, so checkpoint
        lr = lr_at(step, a)
        for g in opt.param_groups:
            g["lr"] = lr
        samples = []
        for micro in range(accum):
            gi = step * a.global_batch + micro * world + rank
            name, ids, pos = mix.get(gi)
            seed = make_loop_seed(a.seed, step, rank, micro)
            samples.append((name, ids, pos, seed, sample_num_loops(seed, choices, probs)))
        n_tok = torch.tensor([sum(loss_tokens(s[2]) for s in samples)], device=dev, dtype=torch.float64)
        dist.all_reduce(n_tok)
        sub_loss = {n: torch.zeros(2, device=dev, dtype=torch.float64) for n in ratios}
        r_count = {r: 0 for r in choices}
        for micro, (name, ids, pos, seed, R) in enumerate(samples):
            ids, pos = ids[None].to(dev, non_blocking=True), pos[None].to(dev, non_blocking=True)
            sync = micro == accum - 1
            ctx = ddp.no_sync() if not sync else torch.enable_grad()
            with ctx:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    o = ddp(ids, labels=ids, position_ids=pos, num_loops=R, loop_seed=seed, full_backprop=full,
                            loss_reduction="sum")
                (o.loss * (world / n_tok)).backward()
            sub_loss[name] += torch.stack([o.loss.detach().double(), o.num_loss_tokens.double()])
            r_count[R] += 1
        monitor = a.monitor_every and (step % a.monitor_every == 0 or step == a.total_steps - 1) and rank == 0
        before = {n: q.detach().clone() for n, q in model.named_parameters()} if monitor else None
        mstats = model_stats(model) if monitor else None
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), a.clip if a.clip > 0 else float("inf"))
        # grads are all-reduced, so every rank sees the same norm and takes the same branch
        finite = bool(torch.isfinite(gnorm).item()) and float(n_tok.item()) > 0
        if finite:
            opt.step()
        else:
            skipped += 1
            if rank == 0:
                print(json.dumps({"step": step + 1, "skipped_update": True, "grad_norm": float(gnorm),
                                  "n_tok": float(n_tok.item()), "skipped_total": skipped}), flush=True)
                log.write(json.dumps({"step": step + 1, "skipped_update": True, "grad_norm": float(gnorm)}) + "\n")
            if skipped > 10:
                raise SystemExit("[train] more than 10 non-finite updates; stopping")
        opt.zero_grad(set_to_none=True)
        for v in sub_loss.values():
            dist.all_reduce(v)
        torch.cuda.synchronize()
        step_seconds = time.perf_counter() - t0
        steps_this_run += 1
        if rank == 0 and (step % a.log_every == 0):
            tot = sum(v for v in sub_loss.values())
            row = {
                "step": step + 1, "loss": float(tot[0] / tot[1]), "lr": lr, "grad_norm": float(gnorm),
                "tok_s": a.global_batch * a.seq_len / step_seconds, "step_s": step_seconds,
                "full_backprop": full, "R_rank0": r_count, "mem_gib": torch.cuda.max_memory_allocated() / 2**30,
                **{f"loss/{n}": float(v[0] / v[1]) for n, v in sub_loss.items() if v[1] > 0},
                "time": dt.datetime.now(primula_schedule.TZ).isoformat(timespec="seconds"),
            }
            log.write(json.dumps(row) + "\n")
            log.flush()
            print(json.dumps(row), flush=True)
        if monitor:
            mon.write(json.dumps({"step": step + 1, "model": mstats, "update": update_stats(model, before)}) + "\n")
            mon.flush()
            del before
        t_extra = time.perf_counter()
        if ((step + 1) % a.eval_every == 0 or step + 1 == a.total_steps) and val:
            res = evaluate(model, val, eval_loops, a.seed, dev) if rank == 0 else None
            if rank == 0:
                log.write(json.dumps({"step": step + 1, "eval": res}) + "\n")
                log.flush()
                print(json.dumps({"eval": res}), flush=True)
            dist.barrier()
        if (step + 1) % a.save_every == 0 or step + 1 == a.total_steps:
            if rank == 0:
                save_ckpt(a.out, step + 1, model, opt, a.keep, run)
            dist.barrier()
        extra_seconds = max(extra_seconds, time.perf_counter() - t_extra)
        if a.max_steps_this_run and steps_this_run >= a.max_steps_this_run:
            break
    else:
        if rank == 0:
            (a.out / "DONE").write_text(dt.datetime.now(primula_schedule.TZ).isoformat())
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
