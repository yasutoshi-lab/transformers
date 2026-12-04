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
"""Train the Primula tokenizer (128K byte-level BPE) on a sample of yasutoshi-lab/pre-train (design §4.1).

* 方式は Freesia と同じ byte-level BPE（全バイトを語彙に持つので未知語が出ず、byte-fallback と同じ役割になる）。
  日本語は文字種ごとに長さを区切ってから BPE に渡す（空白がないため、区切らないと学習のメモリが爆発する）
* Freesia と違い、文書の改行は空白に置き換えない（code のインデントと改行を残す）
* サンプルは各サブセットの train の先頭から、サブセットごとのバイト数まで取る（train はシャッフル済み）。
  既定のバイト数は事前学習の混合（ja 40%・en 40%・math 10%・code 10%）に合わせた
* 特殊トークン: pad・bos・eos、チャットの区切り、思考の開始と終了、reasoning_effort（none/low/medium/high）、
  予約枠。合計 128 個を語彙の先頭に置く
* validation の各サブセットで、1 トークンあたりの文字数とバイト数を報告する

Usage:
    python train_primula_tokenizer.py --data ~/.cache/huggingface/hub/datasets--yasutoshi-lab--pre-train/snapshots/<rev> \
        --out-dir ~/primula-work/tokenizer
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import threading
import time
from pathlib import Path

import pyarrow.parquet as pq
from tokenizers import Regex, Tokenizer, decoders, normalizers, pre_tokenizers
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer

from transformers import PreTrainedTokenizerFast


NAMED_SPECIAL_TOKENS = [
    "<|pad|>", "<|bos|>", "<|eos|>",
    "<|im_start|>", "<|im_end|>",
    "<think>", "</think>",
    "<|effort_none|>", "<|effort_low|>", "<|effort_medium|>", "<|effort_high|>",
]
NUM_SPECIAL = 128
SPECIAL_TOKENS = NAMED_SPECIAL_TOKENS + [f"<|reserved_{i}|>" for i in range(NUM_SPECIAL - len(NAMED_SPECIAL_TOKENS))]

# Same split rule as Freesia (Japanese scripts are length-capped).
SPLIT_REGEX = (
    r"\p{Han}{1,6}|\p{Hiragana}{1,6}|[\p{Katakana}ー]{1,10}|"
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?+[\p{L}&&[^\p{Han}\p{Hiragana}\p{Katakana}ー]]+|\p{N}{1,3}|"
    r" ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+"
)

DEFAULT_BYTES = {"ja": 1_600_000_000, "en": 1_200_000_000, "math": 300_000_000, "code": 300_000_000}


def build_tokenizer() -> Tokenizer:
    """Create an untrained byte-level BPE tokenizer (NFC, no lowercasing).

    Returns:
        Tokenizer: Untrained tokenizer.
    """
    tok = Tokenizer(BPE(unk_token=None))
    tok.normalizer = normalizers.NFC()
    tok.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(pattern=Regex(SPLIT_REGEX), behavior="isolated", invert=False),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    tok.decoder = decoders.ByteLevel()
    return tok


def iter_docs(data: Path, subset: str, split: str, max_bytes: int | None, stats: dict):
    """Yield documents of one subset / split in file order until `max_bytes` UTF-8 bytes.

    Args:
        data (Path): Snapshot directory of the dataset.
        subset (str): ja / en / math / code.
        split (str): train / validation / test.
        max_bytes (int | None): Byte budget (None = whole split).
        stats (dict): Filled with `docs`, `bytes` and `last_id`.

    Yields:
        str: Document text.
    """
    files = sorted(glob.glob(str(data / subset / f"{split}-*.parquet")))
    if not files:
        raise FileNotFoundError(f"no {split} files for {subset} under {data}")
    stats.update(docs=0, bytes=0, last_id=None, files=0)
    for f in files:
        stats["files"] += 1
        pf = pq.ParquetFile(f)
        for rg in range(pf.num_row_groups):
            t = pf.read_row_group(rg, columns=["id", "text"])
            for i, text in zip(t.column("id").to_pylist(), t.column("text").to_pylist()):
                if not text:
                    continue
                stats["docs"] += 1
                stats["bytes"] += len(text.encode("utf-8"))
                stats["last_id"] = i
                yield text
                if max_bytes is not None and stats["bytes"] >= max_bytes:
                    return


def evaluate(tok: Tokenizer, data: Path, subsets: list[str], max_docs: int) -> dict:
    """Characters and bytes per token on the validation split of each subset."""
    out = {}
    for s in subsets:
        docs, st = [], {}
        for d in iter_docs(data, s, "validation", None, st):
            docs.append(d)
            if len(docs) >= max_docs:
                break
        ntok = sum(len(e.ids) for e in tok.encode_batch(docs))
        out[s] = {
            "docs": len(docs),
            "chars_per_token": sum(len(d) for d in docs) / max(ntok, 1),
            "bytes_per_token": sum(len(d.encode("utf-8")) for d in docs) / max(ntok, 1),
        }
    return out


def start_memory_guard(min_available_gb: float) -> None:
    """Abort the process before the host runs out of memory (same guard as Freesia)."""

    def _watch():
        while True:
            with open("/proc/meminfo") as f:
                avail_kb = next(int(line.split()[1]) for line in f if line.startswith("MemAvailable"))
            if avail_kb / 1024**2 < min_available_gb:
                print(f"[memory-guard] MemAvailable={avail_kb / 1024**2:.1f}GiB < {min_available_gb}GiB, aborting", flush=True)
                os._exit(3)
            time.sleep(2)

    threading.Thread(target=_watch, daemon=True).start()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, required=True, help="snapshot dir of yasutoshi-lab/pre-train")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--vocab-size", type=int, default=131_072)
    parser.add_argument("--subsets", nargs="+", default=["ja", "en", "math", "code"])
    parser.add_argument("--bytes", type=str, default=json.dumps(DEFAULT_BYTES), help="JSON subset -> byte budget")
    parser.add_argument("--eval-docs", type=int, default=10_000)
    parser.add_argument("--min-frequency", type=int, default=2)
    parser.add_argument("--min-available-gb", type=float, default=40.0)
    args = parser.parse_args()
    start_memory_guard(args.min_available_gb)
    budget = json.loads(args.bytes)

    stats = {s: {} for s in args.subsets}

    def corpus():
        for s in args.subsets:
            yield from iter_docs(args.data, s, "train", int(budget[s]), stats[s])
            print(f"[sample] {s}: {json.dumps(stats[s])}", flush=True)

    t0 = time.time()
    tok = build_tokenizer()
    trainer = BpeTrainer(
        vocab_size=args.vocab_size,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        min_frequency=args.min_frequency,
        show_progress=False,
    )
    tok.train_from_iterator(corpus(), trainer=trainer)
    train_sec = time.time() - t0

    args.out_dir.mkdir(parents=True, exist_ok=True)
    hf = PreTrainedTokenizerFast(
        tokenizer_object=tok,
        bos_token="<|bos|>",
        eos_token="<|eos|>",
        pad_token="<|pad|>",
        additional_special_tokens=SPECIAL_TOKENS[3:],
        model_max_length=16_384,
    )
    hf.save_pretrained(args.out_dir)
    report = {
        "vocab_size": tok.get_vocab_size(),
        "special_tokens": len(SPECIAL_TOKENS),
        "sample": stats,
        "train_seconds": train_sec,
        "validation": evaluate(tok, args.data, args.subsets, args.eval_docs),
    }
    (args.out_dir / "tokenizer_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(json.dumps(report, ensure_ascii=False, indent=1), flush=True)
    print("TOKENIZER_DONE")


if __name__ == "__main__":
    main()
