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
"""Tokenize one subset of yasutoshi-lab/pre-train into flat uint32 token files (design §4.2).

* train の parquet をファイル順に（train はシャッフル済み）トークン化し、目標トークン数に達したファイルで止める。
  各文書は `<|bos|> 本文 <|eos|>` にする。出力はファイルごとに `<name>.tok`（uint32 の平坦な列）と
  `<name>.len`（文書ごとのトークン数、uint32）
* Mid-Training 用に、`source` が `--holdout-source` で始まる文書（既定は wikipedia。実際の値は wikipedia-ja 等）を id のハッシュで `--holdout-frac` だけ
  取り置き、事前学習のトークンに入れない。取り置いた文書の id は `holdout_ids.txt` に書く
* 事前学習で使った最後の文書は `manifest.json` に記録する（Mid の「未使用の文書」はその後ろから取る）
* validation / test は全文書をそのままトークン化する（`--split`）

Usage:
    python pack_primula_data.py --data <snapshot> --tokenizer ~/primula-work/tokenizer --subset ja \
        --target-tokens 17.0e9 --out ~/primula-work/pack/ja --workers 48
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq


_TOK = None


def _init(tokenizer_dir: str) -> None:
    global _TOK
    from tokenizers import Tokenizer

    _TOK = Tokenizer.from_file(os.path.join(tokenizer_dir, "tokenizer.json"))


def _held_out(doc_id: str, frac: float) -> bool:
    h = int.from_bytes(hashlib.blake2b(doc_id.encode(), digest_size=8).digest(), "little")
    return (h % 1_000_000) < frac * 1_000_000


def _work(job: tuple) -> dict:
    """Tokenize one parquet file. Runs in a worker process."""
    path, out_dir, bos, eos, holdout_source, holdout_frac = job
    name = Path(path).stem
    tok_path, len_path = Path(out_dir) / f"{name}.tok", Path(out_dir) / f"{name}.len"
    done = Path(out_dir) / f"{name}.done"
    if done.exists():
        return json.loads(done.read_text())
    cols = ["id", "text", "source"] if holdout_source else ["id", "text"]
    pf = pq.ParquetFile(path)
    held, ntok, ndoc, last_id = [], 0, 0, None
    with open(tok_path, "wb") as ft, open(len_path, "wb") as fl:
        for rg in range(pf.num_row_groups):
            t = pf.read_row_group(rg, columns=cols).to_pydict()
            texts = []
            for i in range(len(t["id"])):
                if holdout_source and t["source"][i].startswith(holdout_source) and _held_out(t["id"][i], holdout_frac):
                    held.append(t["id"][i])
                    continue
                if t["text"][i]:
                    texts.append(t["text"][i])
                    last_id = t["id"][i]
            for enc in _TOK.encode_batch(texts, add_special_tokens=False):
                ids = np.asarray([bos, *enc.ids, eos], dtype=np.uint32)
                ft.write(ids.tobytes())
                fl.write(np.uint32(len(ids)).tobytes())
                ntok += len(ids)
                ndoc += 1
    if held:
        (Path(out_dir) / f"{name}.holdout").write_text("\n".join(held) + "\n")
    info = {"file": Path(path).name, "tokens": ntok, "docs": ndoc, "held_out": len(held), "last_id": last_id}
    done.write_text(json.dumps(info))
    return info


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--tokenizer", type=Path, required=True)
    p.add_argument("--subset", required=True)
    p.add_argument("--split", default="train")
    p.add_argument("--target-tokens", type=float, default=None, help="stop after this many tokens (train)")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=32)
    p.add_argument("--holdout-source", default="wikipedia")
    p.add_argument("--holdout-frac", type=float, default=0.3)
    args = p.parse_args()

    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(args.tokenizer / "tokenizer.json"))
    bos, eos = tok.token_to_id("<|bos|>"), tok.token_to_id("<|eos|>")
    files = sorted(glob.glob(str(args.data / args.subset / f"{args.split}-*.parquet")))
    if not files:
        raise SystemExit(f"no files for {args.subset}/{args.split}")
    args.out.mkdir(parents=True, exist_ok=True)
    holdout_source = args.holdout_source if (args.split == "train" and args.holdout_frac > 0) else None
    jobs = [(f, str(args.out), bos, eos, holdout_source, args.holdout_frac) for f in files]

    t0 = time.time()
    total, used = 0, []
    target = args.target_tokens if args.split == "train" else None
    ctx = get_context("spawn")
    with ctx.Pool(args.workers, initializer=_init, initargs=(str(args.tokenizer),)) as pool:
        for info in pool.imap(_work, jobs):  # ordered: the cut is a prefix of the file order
            used.append(info)
            total += info["tokens"]
            if len(used) % 10 == 0:
                print(f"[pack] {args.subset} files={len(used)} tokens={total / 1e9:.2f}B "
                      f"{(time.time() - t0) / 60:.1f}min", flush=True)
            if target is not None and total >= target:
                pool.terminate()
                break
    # files the pool may have started after the cut are not part of the pack
    keep = {u["file"] for u in used}
    for f in files:
        stem = Path(f).stem
        if Path(f).name not in keep:
            for ext in (".tok", ".len", ".done", ".holdout"):
                (args.out / f"{stem}{ext}").unlink(missing_ok=True)
    manifest = {
        "subset": args.subset,
        "split": args.split,
        "tokenizer": str(args.tokenizer),
        "bos": bos,
        "eos": eos,
        "target_tokens": target,
        "tokens": total,
        "docs": sum(u["docs"] for u in used),
        "held_out_docs": sum(u["held_out"] for u in used),
        "holdout": {"source": holdout_source, "frac": args.holdout_frac} if holdout_source else None,
        "files": used,
        "last_file": used[-1]["file"],
        "last_id": used[-1]["last_id"],
        "seconds": time.time() - t0,
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1))
    if holdout_source:
        with open(args.out / "holdout_ids.txt", "w") as fo:
            for f in sorted(args.out.glob("*.holdout")):
                fo.write(f.read_text())
    print(json.dumps({k: v for k, v in manifest.items() if k != "files"}, ensure_ascii=False))
    print("PACK_DONE")


if __name__ == "__main__":
    main()
