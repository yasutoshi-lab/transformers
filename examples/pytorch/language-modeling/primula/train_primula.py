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
* §6.2 の監視（`--loop-stats-every`）: 検証の 1 窓で、ループごとの状態と K/V の差（隣接・同じ型どうし）と、
  ループごとの状態・K・V の初期状態への感度を記録する（`loop_stats.jsonl`）。Corolla の差分の寄与は
  `eval_corolla.py` で測る
* 停止枠（`primula_schedule.py`）: 停止枠の `--blackout-margin` 秒前になったら checkpoint を保存して終了コード 0 で
  抜け、`out/PAUSED` を置く。再開は launcher（`run_primula.sh`）が行う
* FP8（設計書 §5.2）: `--fp8 tensor|mx` で Rosette・Scape・Corolla の q/k/v/o・gate/up/down を FP8 で計算する。
  分岐比較は `--init-from <本線の checkpoint> --stop-at-step <終点>` で、本線と同じ step・同じサンプル・同じ R の
  系列から別の出力先で回す。監視の step では、量子化の 0 への潰れと飽和の割合をループ・型ごとに記録する
* checkpoint: `--save-every` step ごとに保存し、新しい `--keep` 世代だけを残す。`--milestones` の step と
  `--milestone-every` の倍数の step は、`out/milestones/` にハードリンクで退避する（世代の削除で消えない）。
  保存の前に書きかけを消してディスクの空きを確かめ、足りなければ全 rank で異常終了する。再開時は rank 0 が
  新しい checkpoint から順に（世代が尽きたら milestone も）検証して読み、使えないものは `out/quarantine/` に移す。
  全 rank は rank 0 が選んだファイルを読む。1 つの出力先に書く trainer は 1 つだけ（`.writer.lock`）

Usage:
    torchrun --nproc_per_node 2 train_primula.py --model-config configs/primula-2b.json \
        --data ~/primula-work/pack --out ~/primula-work/runs/2b
"""

from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import fcntl
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import threading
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
    FP8_MONITOR,
    PrimulaAttention,
    PrimulaGatedNorm,
    PrimulaInjection,
    PrimulaRMSNorm,
    convert_to_fp8,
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
def snapshot(model) -> dict[str, torch.Tensor]:
    """CPU copy of all parameters (Codex M8: no second full copy on the GPU)."""
    return {n: q.detach().to("cpu", copy=True) for n, q in model.named_parameters()}


@torch.no_grad()
def update_stats(model, before: dict[str, torch.Tensor], sample: int = 1 << 20) -> dict:
    """Per-tensor statistics of the optimizer update that just happened (`before` lives on the CPU)."""
    out = {}
    for n, p in model.named_parameters():
        prev = before[n].to(p.device, non_blocking=True)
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
        del prev, d, ad
    return out


def _rel(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-30))


@torch.no_grad()
def loop_stats(model, ids: torch.Tensor, pos: torch.Tensor, seed: int, loops: int = 4) -> dict:
    """Design §6.2 on one window: state / K/V differences between loops and the sensitivity to h_0 per loop.

    ループ r の計算は R によらない（R は最後の読み出しだけを変える）ので、R = loops + 1 で前向きに通し、
    ループ 1..loops の状態と、各ループが次のループに渡す K/V を得る。K/V の差は層ごとに相対ノルムを取り、
    層の平均と最大を記録する。`kv_same/r` はループ r と r-2（同じ型）の差で、R = loops の終端共有で
    置き換わる K/V（pin はループ 1 と 3、thrum はループ 2 と 4）の差にあたる。

    Args:
        model: The unwrapped PrimulaForCausalLM.
        ids, pos: `(1, T)` input ids and position ids on the device.
        seed (int): Initial-state seed.
        loops (int): Largest loop index to examine.

    Returns:
        dict: Relative differences (empty when the model has no loop K/V).
    """
    was = model.training
    model.eval()
    res = {}
    try:
        outs = []
        for sd in (seed, seed + 1):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                o = model.model(ids, position_ids=pos, num_loops=loops + 1, loop_seed=sd, output_loop_states=True)
            outs.append((o.loop_states[:loops], o.loop_kvs[:loops]))
        states, kvs = outs[0]
        for r in range(2, loops + 1):
            res[f"state_adj/{r}"] = _rel(states[r - 1], states[r - 2])
        for r in range(3, loops + 1):
            res[f"state_same/{r}"] = _rel(states[r - 1], states[r - 3])
            if kvs[r - 1] is not None and kvs[r - 3] is not None:
                for j, kn in ((0, "k"), (1, "v")):
                    d = [_rel(a[j], b[j]) for a, b in zip(kvs[r - 1], kvs[r - 3])]
                    res[f"{kn}_same/{r}/mean"] = sum(d) / len(d)
                    res[f"{kn}_same/{r}/max"] = max(d)
        states2, kvs2 = outs[1]
        for r in range(1, loops + 1):  # §6.2: does the h_0 dependence of state / K / V shrink with the loop?
            res[f"h0_sens/state/{r}"] = _rel(states2[r - 1], states[r - 1])
            if kvs[r - 1] is not None:
                for j, kn in ((0, "k"), (1, "v")):
                    d = [_rel(a[j], b[j]) for a, b in zip(kvs2[r - 1], kvs[r - 1])]
                    res[f"h0_sens/{kn}/{r}/mean"] = sum(d) / len(d)
    finally:
        model.train(was)
    return res


@contextlib.contextmanager
def eager_modules(model):
    """Run the modules compiled with `nn.Module.compile` eagerly inside the block (FP8 monitor micro-step).

    `torch.compiler.set_stance("force_eager")` だと明示的に compile した FlexAttention まで eager（密な計算）に
    なるので、モジュール単位の compile だけを外す。
    """
    saved = [(m, m._compiled_call_impl) for m in model.modules() if getattr(m, "_compiled_call_impl", None) is not None]
    for m, _ in saved:
        m._compiled_call_impl = None
    try:
        yield
    finally:
        for m, impl in saved:
            m._compiled_call_impl = impl


def repair_jsonl(path: Path) -> None:
    """Terminate a line cut by a crash, so that the next row does not get glued to it."""
    if path.exists() and path.stat().st_size:
        with open(path, "rb+") as f:
            f.seek(-1, os.SEEK_END)
            if f.read(1) != b"\n":
                f.write(b"\n")


def read_timing(out: Path) -> dict:
    try:
        return json.loads((out / "timing.json").read_text())
    except (OSError, ValueError):
        return {}


def write_timing(out: Path, t: dict) -> None:
    """Slowest step / monitor + eval + save so far, kept outside the checkpoint (a pause or kill right after a
    save would otherwise lose the newest maximum)."""
    tmp = out / ".timing.json.tmp"
    tmp.write_text(json.dumps(t))
    os.replace(tmp, out / "timing.json")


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


def _step_of(d: Path) -> int:
    return int(d.name.split("-")[1])


def ckpts(out: Path) -> list[Path]:
    """`state.pt` of the rolling checkpoints, oldest first."""
    return sorted(out.glob("ckpt-*/state.pt"), key=lambda p: _step_of(p.parent))


def latest_ckpt(out: Path) -> Path | None:
    c = ckpts(out)
    return c[-1] if c else None


def candidates(out: Path) -> list[Path]:
    """Every checkpoint of the run, newest step first (rolling before the milestone of the same step)."""
    c = list(out.glob("ckpt-*/state.pt")) + list((out / "milestones").glob("ckpt-*/state.pt"))
    return sorted(c, key=lambda p: (_step_of(p.parent), p.parent.parent == out), reverse=True)


def _fsync_dir(d: Path) -> None:
    fd = os.open(d, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def quarantine(ck: Path, log=print) -> None:
    """Move a bad checkpoint directory to `out/quarantine/` so that its step can be saved again."""
    d = ck.parent
    out = d.parent.parent if d.parent.name == "milestones" else d.parent
    q = out / "quarantine"
    q.mkdir(exist_ok=True)
    dst = q / f"{d.parent.name}-{d.name}-{time.strftime('%Y%m%d-%H%M%S')}"
    d.rename(dst)
    log(f"[resume] moved {d} to {dst}")


class CorruptCheckpoint(Exception):
    """The file itself is broken (truncated archive, missing keys, wrong step, malformed optimizer state)."""


def read_ckpt(ck: Path, apply=None) -> dict:
    """Load `ck`, check it and hand it to `apply` (which validates and loads model / optimizer).

    ファイルそのものの破損（読めないアーカイブ・キーの欠け・step の不一致・optimizer の状態の形の不正）だけを
    CorruptCheckpoint にする。権限・I/O・メモリ不足と、設定の不一致（apply が出す SystemExit など）はそのまま上げる。

    Raises:
        CorruptCheckpoint: If the file is broken.
        OSError, MemoryError, SystemExit, RuntimeError: Transient or setting problems (the file is not moved).
    """
    try:
        st = torch.load(ck, map_location="cpu", weights_only=False)  # CPU: no GPU copy left behind
    except (OSError, MemoryError):
        raise
    except Exception as e:  # truncated zip, unpickling error, ...
        raise CorruptCheckpoint(f"{type(e).__name__}: {e}") from e
    if not isinstance(st, dict):
        raise CorruptCheckpoint("not a dict")
    missing = [k for k in ("step", "model", "opt") if k not in st]
    if missing:
        raise CorruptCheckpoint(f"missing {missing}")
    if ck.parent.name.startswith("ckpt-") and int(st["step"]) != _step_of(ck.parent):
        raise CorruptCheckpoint(f"step {st['step']} != directory step {_step_of(ck.parent)}")
    if apply is not None:
        apply(st)
    return st


def check_opt_state(sd: dict, opt, betas: tuple[float, float]) -> None:
    """Validate a saved AdamW state against `opt` before loading it (CPU only).

    Raises:
        CorruptCheckpoint: If a parameter's state lacks `step` / `exp_avg` / `exp_avg_sq` or has the wrong shape.
        SystemExit: If the saved betas differ from this run's.
    """
    try:
        groups, state = sd["param_groups"], sd["state"]
        params = [q for g in opt.param_groups for q in g["params"]]
        ids = [i for g in groups for i in g["params"]]
        if len(ids) != len(params):
            raise CorruptCheckpoint(f"{len(ids)} parameters in the optimizer state, {len(params)} in the model")
        for g in groups:
            if tuple(float(b) for b in g["betas"]) != tuple(float(b) for b in betas):
                raise SystemExit(f"[resume] optimizer betas {tuple(g['betas'])} != {betas}")
        for i, q in zip(ids, params):
            if i not in state:  # legitimately empty only before the first update
                continue
            s = state[i]
            for k in ("step", "exp_avg", "exp_avg_sq"):
                if k not in s:
                    raise CorruptCheckpoint(f"optimizer state of param {i} lacks {k}")
            if s["exp_avg"].shape != q.shape or s["exp_avg_sq"].shape != q.shape:
                raise CorruptCheckpoint(f"optimizer state of param {i} has shape {tuple(s['exp_avg'].shape)}")
        if state and len(state) != len(ids):
            raise CorruptCheckpoint(f"optimizer state for {len(state)} of {len(ids)} parameters")
    except (KeyError, TypeError, AttributeError) as e:
        raise CorruptCheckpoint(f"malformed optimizer state: {e}") from e


def load_latest(out: Path, apply=None, log=print, quarantine_bad: bool = False):
    """Load the newest valid checkpoint: rolling ones first, then the milestones.

    読めない・キーが欠けている・step が合わない・モデルや optimizer に読み込めない checkpoint は飛ばし、
    `quarantine_bad` なら `out/quarantine/` に移す（同じ step を保存し直せるように）。I/O・権限・メモリ不足・
    設定の不一致では動かさずに止める。checkpoint が 1 つもなく、過去に保存したこともなければ `(None, None)`。
    あるのに 1 つも使えないとき・過去に保存したのに 1 つも残っていないときは SystemExit（step 0 や
    `--init-from` に黙って戻らない）。

    Raises:
        SystemExit: If checkpoints exist but none is usable.
    """
    cands = candidates(out)
    for ck in cands:
        try:
            return ck, read_ckpt(ck, apply)
        except CorruptCheckpoint as e:  # only a broken file is skipped / moved; other errors stop the run
            log(f"[resume] {ck} is broken: {e}; trying an older checkpoint")
            if quarantine_bad:
                quarantine(ck, log)
    if cands:
        raise SystemExit(f"[resume] none of the {len(cands)} checkpoints under {out} is usable")
    if (out / ".has_ckpt").exists():
        raise SystemExit(f"[resume] {out} has saved checkpoints before but none is left (see quarantine/); "
                         "not starting from scratch")
    return None, None


RUN_KEYS = ("data", "ratios", "seq_len", "global_batch", "total_steps", "lr", "warmup_steps", "schedule",
            "decay_steps", "full_backprop_steps", "loop_choices", "loop_probs", "seed", "weight_decay", "clip", "fp8",
            "beta1", "beta2")
BRANCH_KEYS = ("fp8",)  # may differ between a branch (--init-from) and the checkpoint it starts from
# Value of a key that checkpoints written before the key existed implicitly had. Other missing keys are reported.
LEGACY_DEFAULTS = {"fp8": "none", "beta1": "0.9", "beta2": "0.95"}


def data_id(data: Path, ratios: dict) -> str:
    """Hash of the train manifests, document lengths and token counts (a pack rebuilt under the same path)."""
    h = hashlib.sha256()
    for n in sorted(ratios):
        d = data / n / "train"
        h.update(n.encode())
        h.update((d / "manifest.json").read_bytes())
        for f in json.loads((d / "manifest.json").read_text())["files"]:
            stem = Path(f["file"]).stem
            h.update((d / f"{stem}.len").read_bytes())  # document boundaries
            h.update(str((d / f"{stem}.tok").stat().st_size).encode())  # token count
    return h.hexdigest()[:16]


def signature_diff(saved: dict, run: dict, ignore=()) -> tuple[dict, list[str]]:
    """`(differences, keys missing in the saved signature)` between a checkpoint's run signature and this run."""
    diff, missing = {}, []
    for k, v in run.items():
        if k in ignore:
            continue
        if k not in saved:
            if k in LEGACY_DEFAULTS:
                if LEGACY_DEFAULTS[k] != v:
                    diff[k] = (f"{LEGACY_DEFAULTS[k]} (implicit)", v)
            else:
                missing.append(k)
        elif saved[k] != v:
            diff[k] = (saved[k], v)
    return diff, missing


def fp8_summary(rows: list[dict]) -> dict:
    """Mean underflow / saturation per (where, tensor kind) and the worst tensor of each."""
    agg = {}
    for r in rows:
        k = f"{r['where']}/{r['kind']}"
        a = agg.setdefault(k, {"n": 0, "underflow": 0.0, "saturated": 0.0, "max_underflow": 0.0, "max_saturated": 0.0})
        a["n"] += 1
        a["underflow"] += r["underflow"]
        a["saturated"] += r["saturated"]
        a["max_underflow"] = max(a["max_underflow"], r["underflow"])
        a["max_saturated"] = max(a["max_saturated"], r["saturated"])
    for a in agg.values():
        a["underflow"] /= a["n"]
        a["saturated"] /= a["n"]
    return agg


def run_signature(a, world: int, model) -> dict:
    """Settings that must not change across a resume (sample order, R / h0 draws, schedule, model)."""
    sig = {k: str(getattr(a, k)) for k in RUN_KEYS}
    sig["world"] = world
    sig["data_id"] = data_id(a.data, json.loads(a.ratios))
    cfg = {k: v for k, v in model.config.to_diff_dict().items() if k not in ("transformers_version", "_name_or_path")}
    sig["model"] = json.dumps(cfg, sort_keys=True, default=str)
    return sig


def is_milestone(step: int, milestones: set[int], every: int) -> bool:
    return step in milestones or (every > 0 and step > 0 and step % every == 0)


def archive_milestones(out: Path, is_ms) -> None:
    """Hard-link every rolling checkpoint whose step is a milestone into `out/milestones/` (idempotent).

    保存の直後に落ちて退避が抜けた分も、次の保存か起動のときに退避する。世代の削除はこの後に行う。
    """
    for ck in ckpts(out):
        d = ck.parent
        if not is_ms(_step_of(d)):
            continue
        m = out / "milestones" / d.name
        if (m / "state.pt").exists() and (m / "state.pt").samefile(ck):
            continue
        new_dir = not (out / "milestones").exists()
        mt = out / "milestones" / f".tmp-{d.name}"
        if mt.exists():
            shutil.rmtree(mt)
        mt.mkdir(parents=True)
        for f in d.iterdir():
            os.link(f, mt / f.name)
        _fsync_dir(mt)
        if m.exists():  # leftover without state.pt, or another file than the rolling one (re-saved step)
            shutil.rmtree(m)
        mt.rename(m)
        _fsync_dir(m.parent)
        if new_dir:
            _fsync_dir(out)


def clean_tmp(out: Path) -> None:
    """Remove half-written checkpoints of an interrupted save."""
    for t in list(out.glob(".tmp-ckpt-*")) + list((out / "milestones").glob(".tmp-*")):
        shutil.rmtree(t, ignore_errors=True)


def save_ckpt(out: Path, step: int, model, opt, keep: int, run: dict | None = None, extra: dict | None = None,
              milestone: bool = False, need_bytes: int = 0, is_ms=None) -> None:
    """Save `ckpt-<step>` atomically, archive milestones, then drop old rolling ones.

    同じ step の checkpoint が既にあれば保存し直さない（再開時に検証済みのもの。壊れていたものは quarantine に
    移してある）。書きかけの一時ディレクトリは先に消し、空きが `need_bytes` 未満なら保存せずに止める。
    書き込みに失敗したら一時ディレクトリを消して止める。milestone（この step が `milestone` か、`is_ms` に
    当たる既存の世代）はハードリンクで `milestones/` に退避し、退避を終えてから世代を削除する。

    Raises:
        SystemExit: When the disk does not have `need_bytes` free or writing fails.
    """
    d = out / f"ckpt-{step:07d}"
    clean_tmp(out)
    if not (d / "state.pt").exists():
        free = shutil.disk_usage(out).free
        if need_bytes and free < need_bytes:
            raise SystemExit(f"[ckpt] only {free / 2**30:.1f} GiB free, need {need_bytes / 2**30:.1f} GiB; not saving")
        tmp = out / f".tmp-ckpt-{step:07d}"
        try:
            tmp.mkdir(parents=True)
            torch.save({"step": step, "model": model.state_dict(), "opt": opt.state_dict(), "run": run,
                        "extra": extra or {}}, tmp / "state.pt")
            model.config.save_pretrained(tmp)
            os.sync()
        except BaseException as e:
            shutil.rmtree(tmp, ignore_errors=True)
            raise SystemExit(f"[ckpt] saving step {step} failed: {type(e).__name__}: {e}") from e
        if d.exists():  # leftover without state.pt
            shutil.rmtree(d)
        tmp.rename(d)
        _fsync_dir(out)
        (out / ".has_ckpt").touch()
    archive_milestones(out, lambda s: (milestone and s == step) or (is_ms is not None and is_ms(s)))
    rolling = sorted(out.glob("ckpt-*"), key=_step_of)
    for o in rolling[:-keep] if keep > 0 else []:
        shutil.rmtree(o)


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------


def fp8_probe(model, ids, pos, seed: int, R: int, full: bool, length: int) -> list[dict]:
    """FP8 underflow / saturation rows of one eager forward + backward of the first `length` tokens (design §5.2).

    監視の統計は Python 側で集めるので compile したブロックを eager で回す必要がある。学習の micro-step を eager で
    回すと 4K 系列ではメモリが足りない（2B・1 GPU で 95 GiB を超えた）ので、step の後に短い系列で別に流す。
    勾配は埋め込みに対する `torch.autograd.grad` で取り、`.grad` と DDP の同期には触れない（rank 0 だけで呼べる）。
    activation checkpointing の再計算で記録された forward の行（x / w）は落とす。

    Args:
        model: The unwrapped PrimulaForCausalLM (not the DDP wrapper).
        ids (torch.Tensor): `(1, T)` token ids.
        pos (torch.Tensor): `(1, T)` position ids.
        seed (int): Loop seed of the sample.
        R (int): Number of loops.
        full (bool): Full backprop (warmup) or TBPTT.
        length (int): Tokens to use.

    Returns:
        list[dict]: Monitor rows (`fp8_summary` input).
    """
    emb = model.get_input_embeddings().weight
    ids, pos = ids[:, :length], pos[:, :length]
    FP8_MONITOR.update(on=True, rows=[])
    try:
        with eager_modules(model):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                o = model(ids, labels=ids, position_ids=pos, num_loops=R, loop_seed=seed, full_backprop=full,
                          loss_reduction="sum")
            n_fwd = len(FP8_MONITOR["rows"])
            torch.autograd.grad(o.loss, [emb])
        rows = FP8_MONITOR["rows"]
        return rows[:n_fwd] + [r for r in rows[n_fwd:] if r["kind"] not in ("x", "w")]
    finally:
        FP8_MONITOR.update(on=False, rows=[])


def watch_parent(interval: float = 5.0) -> threading.Thread:
    """Exit this process when its parent (the torchrun agent) is gone.

    torchrun は worker を別セッション（start_new_session）で起動するので、agent が kill -9 などで落ちても worker は
    残り、書き込みロックと GPU を握ったまま学習を続ける。親が変わったら（孤児になったら）すぐに os._exit する。
    書きかけの checkpoint は .tmp-* のまま残り、次の起動の clean_tmp が消す。
    """
    ppid = os.getppid()

    def run() -> None:
        while True:
            time.sleep(interval)
            if os.getppid() != ppid:
                print(f"[train] parent {ppid} is gone, exiting", file=sys.stderr, flush=True)
                os._exit(1)

    t = threading.Thread(target=run, name="watch-parent", daemon=True)
    t.start()
    return t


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
    p.add_argument("--save-every", type=int, default=50)
    p.add_argument("--keep", type=int, default=8, help="rolling checkpoints to keep, 1..9 (milestones are separate)")
    p.add_argument("--milestones", default="2000,3000,3500",
                   help="steps archived under out/milestones (e.g. the end of full backprop, the FP8 branch point)")
    p.add_argument("--milestone-every", type=int, default=10000)
    p.add_argument("--loop-stats-every", type=int, default=100, help="design §6.2 loop / K/V statistics (0 = off)")
    p.add_argument("--eval-every", type=int, default=2000)
    p.add_argument("--eval-loops", default="2,3,4")
    p.add_argument("--val-windows", type=int, default=32)
    p.add_argument("--monitor-every", type=int, default=100)
    p.add_argument("--log-every", type=int, default=1)
    p.add_argument("--blackout", type=int, default=1, help="obey the ws3/ws1 blackout windows")
    p.add_argument("--blackout-margin", type=float, default=600.0)
    p.add_argument("--first-step-seconds", type=float, default=600.0,
                   help="pause budget for the first step of a run (compile + step) before a step was timed")
    p.add_argument("--min-extra-seconds", type=float, default=600.0,
                   help="pause budget for monitor + eval + save before they were timed")
    p.add_argument("--max-steps-this-run", type=int, default=0, help="stop after this many steps (smoke)")
    p.add_argument("--no-compile", action="store_true")
    p.add_argument("--fp8", choices=["none", "tensor", "mx"], default="none", help="design §5.2")
    p.add_argument("--fp8-probe-len", type=int, default=2048,
                   help="tokens of the eager FP8 monitor pass (a full 4K eager pass does not fit next to training)")
    p.add_argument("--init-from", type=Path, default=None,
                   help="state.pt to start from when --out has no checkpoint (FP8 branch)")
    p.add_argument("--stop-at-step", type=int, default=0, help="finish (DONE) after this step (branch end)")
    p.add_argument("--hf-upload-repo", default="",
                   help="private HF repo for the resumable state of --hf-upload-steps (empty = no upload)")
    p.add_argument("--hf-upload-steps", default="10000,20000,30000",
                   help="milestone steps whose state.pt (weights + optimizer) goes to --hf-upload-repo")
    a = p.parse_args()
    if not 1 <= a.keep <= 9:
        p.error("--keep must be 1..9 (fewer than 10 rolling checkpoints)")

    # flex attention compiles one graph per (grad mode, window, sequence length): training, eval, loop stats and the
    # 2K FP8 monitor pass need more than dynamo's default 8, past which it silently runs the rest eagerly
    torch._dynamo.config.recompile_limit = max(torch._dynamo.config.recompile_limit, 64)
    if "TORCHELASTIC_RUN_ID" in os.environ:  # launched by torchrun
        watch_parent()
    dist.init_process_group("nccl", timeout=dt.timedelta(minutes=30))
    rank, world = dist.get_rank(), dist.get_world_size()
    local = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local)
    dev = torch.device("cuda", local)
    if a.global_batch % world:
        raise SystemExit("global batch must be divisible by world size")
    accum = a.global_batch // world
    a.out.mkdir(parents=True, exist_ok=True)

    def agree(ok: bool, msg: str) -> None:
        """Stop every rank together when any rank failed (a lone SystemExit would leave the others in a collective)."""
        t = torch.tensor([0 if ok else 1], device=dev)
        dist.all_reduce(t, op=dist.ReduceOp.MAX)
        if int(t):
            raise SystemExit(msg)

    lock = None
    if rank == 0:  # one writer per output directory (rank 0 writes every checkpoint)
        lock = open(a.out / ".writer.lock", "w")
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            locked = True
        except OSError:
            locked = False
    agree(rank != 0 or locked, f"[train] another trainer is writing {a.out}")
    if rank == 0:
        (a.out / "PAUSED").unlink(missing_ok=True)
        for f in ("train.jsonl", "monitor.jsonl", "loop_stats.jsonl"):
            repair_jsonl(a.out / f)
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
    # 名前ごとの乱数で初期化し、構成の違うモデル（例: G と H）でも共通パラメータの初期値をそろえる
    model.init_weights_by_name(a.seed)
    model = model.to(dev)
    if a.fp8 != "none":
        convert_to_fp8(model, a.fp8)
    opt = torch.optim.AdamW(param_groups(model, a.weight_decay), lr=a.lr, betas=(a.beta1, a.beta2), fused=True)
    run = run_signature(a, world, model)
    start = 0
    extra = {}
    say = (lambda m: print(m, flush=True)) if rank == 0 else (lambda m: None)
    milestones = {int(x) for x in a.milestones.split(",") if x.strip()}

    def is_ms(step: int) -> bool:
        return is_milestone(step, milestones, a.milestone_every)

    hf_steps = {int(x) for x in a.hf_upload_steps.split(",") if x} if a.hf_upload_repo else set()
    if any(not is_ms(s) for s in hf_steps):
        raise SystemExit("--hf-upload-steps must be milestones (the upload reads out/milestones/)")

    def hf_upload(step: int) -> None:
        """Rank 0: upload the milestone of `step` in a separate session (hf_upload_ckpt.py; training does not wait)."""
        ck = a.out / "milestones" / f"ckpt-{step:07d}"
        if rank != 0 or not (ck / "state.pt").exists() or (a.out / "hf-upload" / f"{ck.name}.done").exists():
            return
        (a.out / "hf-upload").mkdir(exist_ok=True)
        with open(a.out / "hf-upload" / f"{ck.name}.log", "a") as lf:
            subprocess.Popen(
                [sys.executable, str(Path(__file__).resolve().parent / "hf_upload_ckpt.py"), "--out", str(a.out),
                 "--ckpt", str(ck), "--repo", a.hf_upload_repo],
                stdout=lf, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True,
            )
        print(f"[hf-upload] started {ck.name} -> {a.hf_upload_repo}", flush=True)

    def apply(st: dict) -> None:
        saved = st.get("run")
        if saved is None:
            say("[resume] checkpoint has no run signature; skipping the consistency check")
        else:
            diff, missing = signature_diff(saved, run, BRANCH_KEYS if branching else ())
            if missing:
                say(f"[resume] checkpoint signature lacks {missing}; not checked")
            if diff:
                raise SystemExit(f"[resume] settings differ: {diff}")  # not a damaged file: stop, do not fall back
        check_opt_state(st["opt"], opt, (a.beta1, a.beta2))
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])

    # rank 0 picks the checkpoint (moving damaged ones aside) and every rank loads exactly that file
    branching = False
    ck, st, err = None, None, ""
    if rank == 0:
        try:
            clean_tmp(a.out)
            ck, st = load_latest(a.out, apply, log=say, quarantine_bad=True)
            if ck is None and a.init_from is not None:  # a new branch: only when the run has no checkpoint at all
                branching = True
                ck, st = a.init_from, read_ckpt(a.init_from, apply) if a.init_from.exists() else None
                if st is None:
                    raise SystemExit(f"[branch] {a.init_from} does not exist")
            if ck is not None:  # finish an archive that a crash between save and archive left undone
                archive_milestones(a.out, is_ms)
        except (SystemExit, Exception) as e:
            err = str(e) or repr(e)
    agree(not err, err or "[resume] rank 0 failed to load")
    obj = [str(ck) if ck is not None else "", branching]
    dist.broadcast_object_list(obj, 0)
    ck, branching = (Path(obj[0]) if obj[0] else None), obj[1]
    if rank != 0 and ck is not None:
        try:
            st = read_ckpt(ck, apply)
        except BaseException as e:
            err = f"[resume] rank {rank} cannot load {ck}: {type(e).__name__}: {e}"
    agree(not err, err or f"[resume] another rank cannot load {ck}")
    if ck is not None:
        start = st["step"]
        extra = st.get("extra", {})
        del st
        say(f"[{'branch' if branching else 'resume'}] {ck} step={start}")
    # every rank must resume from the same step (a rank could have read an older file if the newest was damaged)
    st_t = torch.tensor([start], device=dev, dtype=torch.int64)
    lo, hi = st_t.clone(), st_t.clone()
    dist.all_reduce(lo, op=dist.ReduceOp.MIN)
    dist.all_reduce(hi, op=dist.ReduceOp.MAX)
    if int(lo) != int(hi):
        raise SystemExit(f"[resume] ranks resumed from different steps ({int(lo)}..{int(hi)})")
    nparams = sum(q.numel() for q in model.parameters())
    need_bytes = int(nparams * 4 * 3 * 1.25)  # fp32 weights + 2 AdamW moments, with a margin
    if not a.no_compile:
        model.model.compile_blocks()
    ddp = DDP(model, device_ids=[local], gradient_as_bucket_view=True)
    if rank == 0:
        nparam = sum(q.numel() for q in model.parameters())
        print(json.dumps({"params": nparam, "world": world, "accum": accum, "mixture": mix.counts,
                          "windows": {n: d.num_windows for n, d in train.items()}}), flush=True)

    def maybe_pause(step: int, step_seconds: float) -> bool:
        """True when the next step plus the slowest monitor / eval / save might run into the blackout.

        まだ step を測っていない最初の step（コンパイルを含む）は `--first-step-seconds`、監視・評価・保存は
        測った最大値と `--min-extra-seconds` の大きい方を見込む。
        """
        if not a.blackout:
            return False
        flag = torch.zeros(1, device=dev)
        if rank == 0:
            step_est = max(step_seconds, step_seconds_max, a.first_step_seconds if steps_this_run == 0 else 0.0)
            ahead = a.blackout_margin + 2 * step_est + max(extra_seconds, a.min_extra_seconds)
            flag[0] = float(primula_schedule.seconds_until_blackout() < ahead)
        dist.broadcast(flag, 0)
        return bool(flag.item())

    def save_all(step: int, ms: bool) -> None:
        """Rank 0 saves; every rank stops together if the save failed (disk full, I/O error)."""
        err = ""
        if rank == 0:
            try:
                save_ckpt(a.out, step, model, opt, a.keep, run, ckpt_extra(), ms, need_bytes, is_ms)
            except (SystemExit, Exception) as e:  # also archive / rotation errors: never leave rank 1 waiting
                err = str(e) or repr(e)
                print(err, flush=True)
        agree(not err, err or f"[ckpt] rank 0 failed to save step {step}")

    end_step = min(a.total_steps, a.stop_at_step) if a.stop_at_step else a.total_steps
    step_seconds = 0.0
    timing = read_timing(a.out) if rank == 0 else {}
    # slowest step / monitor + eval + save seen so far (pause margin)
    step_seconds_max = max(float(extra.get("step_seconds_max", 0.0)), float(timing.get("step_seconds_max", 0.0)))
    extra_seconds = max(float(extra.get("extra_seconds", 0.0)), float(timing.get("extra_seconds", 0.0)))
    skipped = int(extra.get("skipped", 0))
    steps_this_run = 0
    loop_log = open(a.out / "loop_stats.jsonl", "a") if rank == 0 else None
    stats_window = None
    if rank == 0 and val:
        ds = val[sorted(val)[0]]
        stats_window = ds.window(0)

    def ckpt_extra() -> dict:
        return {"skipped": skipped, "extra_seconds": extra_seconds, "step_seconds_max": step_seconds_max}
    for s in sorted(hf_steps):  # uploads cut off by a crash or a pause (a finished one is skipped)
        if s <= start:
            hf_upload(s)
    for step in range(start, end_step):
        if maybe_pause(step, step_seconds):
            resume = primula_schedule.next_resume_time() if rank == 0 else None  # fixed before the save
            save_all(step, is_ms(step))
            if rank == 0:
                tmp = a.out / ".PAUSED.tmp"
                with open(tmp, "w") as f:
                    f.write(json.dumps({
                        "paused_at": dt.datetime.now(primula_schedule.TZ).isoformat(),
                        "resume_after": resume.isoformat() if resume else None, "step": step}))
                    f.flush()
                    os.fsync(f.fileno())
                os.replace(tmp, a.out / "PAUSED")
                _fsync_dir(a.out)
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
        monitor = a.monitor_every and (step % a.monitor_every == 0 or step == a.total_steps - 1) and rank == 0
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
        before = snapshot(model) if monitor else None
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
        if steps_this_run:  # the first step of a run includes compilation
            step_seconds_max = max(step_seconds_max, step_seconds)
        steps_this_run += 1
        t_extra = time.perf_counter()  # monitor + loop stats + eval + save of this step (pause budget)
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
            row = {"step": step + 1, "model": mstats, "update": update_stats(model, before)}
            if a.fp8 != "none":  # after zero_grad: the probe's eager pass has the gradient memory to itself
                name0, ids0, pos0, seed0, R0 = samples[0]
                row["fp8"] = fp8_summary(fp8_probe(model, ids0[None].to(dev), pos0[None].to(dev), seed0, R0, full,
                                                   a.fp8_probe_len))
            mon.write(json.dumps(row) + "\n")
            mon.flush()
            del before
        if rank == 0 and stats_window is not None and a.loop_stats_every and (step + 1) % a.loop_stats_every == 0:
            ids_w, pos_w = stats_window
            ls = loop_stats(model, ids_w[None].to(dev), pos_w[None].to(dev), a.seed)
            loop_log.write(json.dumps({"step": step + 1, **ls}) + "\n")
            loop_log.flush()
        if ((step + 1) % a.eval_every == 0 or step + 1 == end_step) and val:
            res = evaluate(model, val, eval_loops, a.seed, dev) if rank == 0 else None
            if rank == 0:
                log.write(json.dumps({"step": step + 1, "eval": res}) + "\n")
                log.flush()
                print(json.dumps({"eval": res}), flush=True)
            dist.barrier()
        ms = is_ms(step + 1)
        if (step + 1) % a.save_every == 0 or step + 1 == end_step or ms:
            save_all(step + 1, ms)
        if step + 1 in hf_steps:
            hf_upload(step + 1)
        extra_seconds = max(extra_seconds, time.perf_counter() - t_extra)
        if rank == 0:
            write_timing(a.out, {"step_seconds_max": step_seconds_max, "extra_seconds": extra_seconds})
        if a.max_steps_this_run and steps_this_run >= a.max_steps_this_run:
            break
    else:
        if rank == 0:
            (a.out / "DONE").write_text(dt.datetime.now(primula_schedule.TZ).isoformat())
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
