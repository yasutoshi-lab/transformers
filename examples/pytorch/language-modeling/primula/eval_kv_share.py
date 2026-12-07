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
"""Measure the NLL cost of terminal KV sharing in decoding (design §2.6, stage-1 Q2).

設計書 §2.6・§3.5 の Q2 の評価。1 トークンずつ逐次デコードし、過去の位置について各ループが読む K/V を
「そのトークンの終端の K/V」に差し替えたときの NLL を、通常の K/V で読んだときの NLL と比べる。

* 通常（normal）: Pollination ではループ r は r-1 が作った K/V（r=1 は Rosette の花粉）、自分の K/V を読む構成では
  ループ r 自身の K/V を読む
* 終端共有（terminal）:
  - Pollination: r=1 の pin は花粉（変わらない）、r≥3 の pin は最後の thrum が作った K/V、thrum は最後の pin が作った K/V
  - 自分の K/V を読む構成（D の規則）: どのループも最後のループが作った K/V
  現在のトークン自身の K/V は、どちらの方式でも通常どおり（そのトークンの計算の中で作ったもの）を使う
* 経路: `--switch 0` は先頭から終端共有（経路 a）、`--switch P` は先頭 P トークンを通常方式で処理してから
  終端共有に切り替える（経路 b）。どちらも NLL は切り替え後に予測する位置で比べる
* 確認: 通常方式の逐次デコードの logits が並列 forward と一致すること（`--check`）

Usage:
    python eval_kv_share.py --run ~/primula-work/stage1/runs/F --lang ja en --loops 2 3 4 --switch 0 256 512
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from transformers.models.primula.configuration_primula import PrimulaConfig
from transformers.models.primula.modeling_primula import (
    PIN,
    THRUM,
    AttnMeta,
    PrimulaForCausalLM,
    _hp,
    _KVSlot,
    initial_state_noise,
)


def load_model(run: Path, dev, ckpt: Path | None = None) -> PrimulaForCausalLM:
    ck = ckpt or sorted(run.glob("ckpt-*/state.pt"), key=lambda p: int(p.parent.name.split("-")[1]))[-1]
    cfg = PrimulaConfig.from_json_file(str(ck.parent / "config.json"))
    cfg.attn_backend = "sdpa"
    m = PrimulaForCausalLM(cfg)
    m.load_state_dict(torch.load(ck, map_location="cpu", weights_only=False)["model"])
    print(f"[load] {ck}", flush=True)
    return m.to(dev).eval()


def load_docs(pack: Path, lang: str, n: int, length: int) -> torch.Tensor:
    """First `length` tokens of the first `n` validation documents that are at least that long."""
    d = pack / lang / "validation"
    tok = np.fromfile(next(d.glob("*.tok")), dtype=np.uint32)
    lens = np.fromfile(next(d.glob("*.len")), dtype=np.uint32).astype(np.int64)
    starts = np.concatenate([[0], np.cumsum(lens)[:-1]])
    out = [tok[s:s + length] for s, ln in zip(starts, lens) if ln >= length][:n]
    if len(out) < n:
        raise SystemExit(f"only {len(out)} {lang} docs with >= {length} tokens")
    return torch.from_numpy(np.stack(out).astype(np.int64))


class Store:
    """Past-position K/V of one (reader, layer): appended one token at a time."""

    def __init__(self):
        self.slot = _KVSlot()

    def with_current(self, kv_cur):
        """Past K/V (if any) followed by the current token's K/V, without storing the current one."""
        if self.slot.k is None:
            return kv_cur
        return torch.cat([self.slot.k, kv_cur[0]], 2), torch.cat([self.slot.v, kv_cur[1]], 2)

    def add(self, kv):
        self.slot.extend(kv)


@torch.no_grad()
def decode(model: PrimulaForCausalLM, ids: torch.Tensor, R: int, switch: int, keep_logits: bool = False):
    """Token-by-token decode; reads normal K/V before `switch` and terminal K/V from `switch` on.

    Returns:
        tuple: `(nll, logits)`; `nll` is `(B, T-1)` fp32 (predicting ids[:, t+1] at position t),
        `logits` is `(B, T, vocab)` when `keep_logits`, else None.
    """
    mm, cfg = model.model, model.config
    B, T = ids.shape
    dev = ids.device
    L = cfg.scape_layers
    pol = cfg.pollination
    ros = [_KVSlot() for _ in range(cfg.rosette_layers)]
    cor = [_KVSlot() for _ in range(cfg.corolla_layers)]
    normal = [[Store() for _ in range(L)] for _ in range(R)]  # reader loop r -> past K/V it reads normally
    pollen = [Store() for _ in range(L)]
    term_pin = [Store() for _ in range(L)]  # K/V made by the last pin loop
    term_thrum = [Store() for _ in range(L)]  # K/V made by the last thrum loop
    term_last = [Store() for _ in range(L)]  # K/V made by loop R (own-K/V rule)
    last_pin_loop = R if R % 2 == 1 else R - 1
    last_thrum_loop = R if R % 2 == 0 else R - 1
    seed = torch.full((B,), cfg.inference_seed, dtype=torch.int64, device=dev)
    zeros = torch.zeros(B, 1, dtype=torch.long, device=dev)
    logits, nlls = [], []
    for t in range(T):
        x = ids[:, t:t + 1]
        pos = torch.full((B, 1), t, dtype=torch.long, device=dev)
        meta = AttnMeta(pos, torch.arange(t + 1, device=dev)[None].expand(B, -1), zeros,
                        torch.zeros(B, t + 1, dtype=torch.long, device=dev), backend="sdpa")
        rope = mm.rotary(pos)
        term = t >= switch
        h = _hp(mm.embed_tokens(x))
        for i, layer in enumerate(mm.rosette):
            h = layer(h, rope, meta, ros[i])
        e = mm.prelude_norm(h)
        s = initial_state_noise(seed, zeros, pos, cfg.hidden_size).to(e.dtype)
        pollen_cur = [layer.kv_of(e, mm._type_index(THRUM), rope) for layer in mm.scape] if pol else None
        made_prev = pollen_cur
        made = {}
        last_pin = last_thrum = None
        for r in range(1, R + 1):
            tau = PIN if r % 2 == 1 else THRUM
            ti, window = mm._type_index(tau), mm._window(tau)
            s = mm.injection(s, e)
            made_r = []
            for l, layer in enumerate(mm.scape):
                n = layer.attn_norm(s, ti)
                own = layer.attn.project_kv(n, rope)
                made_r.append(own)
                cur = made_prev[l] if pol else own
                if not term:
                    past = normal[r - 1][l]
                elif pol:
                    past = pollen[l] if r == 1 else (term_thrum[l] if tau == PIN else term_pin[l])
                else:
                    past = term_last[l]
                kv = past.with_current(cur)
                s = s + _hp(layer.attn(n, kv, rope, meta, window, ti))
                s = s + _hp(layer.mlp(layer.mlp_norm(s, ti)))
            made[r] = made_r
            made_prev = made_r
            if tau == PIN:
                last_pin = s
            else:
                last_thrum = s
        # register this token's K/V for later positions
        for l in range(L):
            for r in range(1, R + 1):
                normal[r - 1][l].add((pollen_cur[l] if r == 1 else made[r - 1][l]) if pol else made[r][l])
            if pol:
                pollen[l].add(pollen_cur[l])
                term_pin[l].add(made[last_pin_loop][l])
                term_thrum[l].add(made[last_thrum_loop][l])
            else:
                term_last[l].add(made[R][l])
        h = mm.readout(s, last_pin, last_thrum)
        for i, layer in enumerate(mm.corolla):
            h = layer(h, rope, meta, cor[i])
        h = mm.norm(h)
        lg = model.lm_head(h.to(model.lm_head.weight.dtype)).float()[:, 0]
        if t + 1 < T:
            nlls.append(F.cross_entropy(lg, ids[:, t + 1], reduction="none"))
        if keep_logits:
            logits.append(lg)
    return torch.stack(nlls, 1), (torch.stack(logits, 1) if keep_logits else None)


def nll_from_logits(logits: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
    """`(B, T-1)` NLL of predicting ids[:, t+1] from position t."""
    lg = logits[:, :-1]
    return F.cross_entropy(lg.reshape(-1, lg.shape[-1]), ids[:, 1:].reshape(-1), reduction="none").view(ids.shape[0], -1)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", type=Path, default=None, help="run dir (its newest ckpt-*)")
    p.add_argument("--ckpt", type=Path, default=None, help="a specific state.pt (overrides --run)")
    p.add_argument("--pack", type=Path, default=Path("~/primula-work/pack").expanduser())
    p.add_argument("--lang", nargs="+", default=["ja", "en"])
    p.add_argument("--loops", nargs="+", type=int, default=[2, 3, 4])
    p.add_argument("--switch", nargs="+", type=int, default=[0, 256, 512])
    p.add_argument("--docs", type=int, default=64)
    p.add_argument("--length", type=int, default=1024)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--check", type=int, default=0, help="docs for comparing normal decode with the parallel forward")
    p.add_argument("--check-only", action="store_true")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    dev = torch.device("cuda")
    if a.run is None and a.ckpt is None:
        raise SystemExit("give --run or --ckpt")
    model = load_model(a.run, dev, a.ckpt)
    rows = []
    for lang in a.lang:
        docs = load_docs(a.pack, lang, a.docs, a.length)
        for R in a.loops:
            acc = {}
            t0 = time.time()
            if a.check:
                ids = docs[: a.check].to(dev)
                ref_nll, ref_lg = decode(model, ids, R, switch=a.length, keep_logits=True)
                with torch.no_grad():
                    par = model(ids, num_loops=R, return_logits=True).logits.float()
                term_nll, _ = decode(model, ids, R, switch=0)
                print(json.dumps({"check": lang, "R": R, "max_abs_logit_diff": float((par - ref_lg).abs().max()),
                                  "nll_parallel": float(nll_from_logits(par, ids).mean()),
                                  "nll_decode_normal": float(ref_nll.mean()),
                                  "nll_decode_terminal": float(term_nll.mean())}), flush=True)
                del par, ref_lg
                if a.check_only:
                    continue
            for b in range(0, a.docs, a.batch):
                ids = docs[b:b + a.batch].to(dev)
                ref, _ = decode(model, ids, R, switch=a.length)  # normal throughout
                for sw in a.switch:
                    out, _ = decode(model, ids, R, switch=sw)
                    for k, v in (("normal", ref), ("terminal", out)):
                        acc.setdefault((sw, k), [0.0, 0])
                        acc[(sw, k)][0] += float(v[:, sw:].sum())
                        acc[(sw, k)][1] += v[:, sw:].numel()
            if a.check_only:
                continue
            for sw in a.switch:
                nn_ = acc[(sw, "normal")][0] / acc[(sw, "normal")][1]
                tn = acc[(sw, "terminal")][0] / acc[(sw, "terminal")][1]
                row = {"run": (a.ckpt or a.run).parent.name if a.ckpt else a.run.name, "lang": lang, "R": R, "switch": sw, "tokens": acc[(sw, "normal")][1],
                       "nll_normal": nn_, "nll_terminal": tn, "degradation": tn - nn_, "seconds": time.time() - t0}
                rows.append(row)
                print(json.dumps(row), flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(rows, indent=1))
    print("EVAL_DONE", flush=True)


if __name__ == "__main__":
    main()
