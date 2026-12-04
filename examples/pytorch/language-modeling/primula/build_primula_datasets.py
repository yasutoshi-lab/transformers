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
"""Write the documents each Primula stage used as plain-text parquet datasets (not packed).

学習の再現用に、各段階が yasutoshi-lab/pre-train から切り出した文書を、トークン化前の文書のまま parquet に書き出す。
列は元データと同じ（id・text・source・source_id・url）。どちらも切り出しのルールから決定的に作り、件数を記録と照合する。

* tokenizer: `train_primula_tokenizer.py` と同じく、各サブセットの train を先頭から読み、空でない文書を
  `tokenizer_report.json` の件数だけ取る（最後の id も照合する）
* pt: `pack_primula_data.py` の manifest にあるファイルを読み、Mid 用に取り置いた文書（`*.holdout`）と空の文書を除く。
  ファイルごとの文書数を manifest と照合する。validation / test は全文書（空を除く）

出力は `<out>/<stage>/<subset>/<split>-NNNNN-of-MMMMM.parquet`（入力 1 ファイルにつき 1 ファイル）。
HF の Dataset Viewer のため、row group は小さく、page index 付きで書く。

Usage:
    python build_primula_datasets.py --data <pre-train snapshot> --tokenizer ~/primula-work/tokenizer \
        --pack ~/primula-work/pack --out ~/primula-work/hf-datasets --workers 8
"""

from __future__ import annotations

import argparse
import glob
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq


SUBSETS = ("ja", "en", "math", "code")
ROW_GROUP = 5_000


def _write(table: pa.Table, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".parquet.tmp")
    pq.write_table(table, tmp, row_group_size=ROW_GROUP, compression="zstd", write_page_index=True)
    tmp.rename(path)


def _filter_file(job: tuple) -> dict:
    """Copy one source parquet file without held-out and empty documents."""
    src, dst, held_path = job
    held = set(Path(held_path).read_text().split()) if held_path and os.path.exists(held_path) else set()
    t = pq.read_table(src)
    ids = t.column("id").to_pylist()
    texts = t.column("text").to_pylist()
    keep = [i for i in range(len(ids)) if ids[i] not in held and texts[i]]
    out = t.take(pa.array(keep, type=pa.int64()))
    _write(out, Path(dst))
    return {"src": Path(src).name, "docs": len(keep), "held_out": len(held & set(ids)),
            "empty": sum(1 for i in range(len(ids)) if ids[i] not in held and not texts[i])}


def build_tokenizer(data: Path, report: dict, out: Path) -> dict:
    """Documents of the tokenizer sample (first N non-empty train documents of each subset)."""
    res = {}
    for s in SUBSETS:
        want = report["sample"][s]["docs"]
        files = sorted(glob.glob(str(data / s / "train-*.parquet")))[: report["sample"][s]["files"]]
        parts, n = [], 0
        for f in files:
            t = pq.read_table(f)
            texts = t.column("text").to_pylist()
            keep = [i for i, x in enumerate(texts) if x][: want - n]
            parts.append(t.take(pa.array(keep, type=pa.int64())))
            n += len(keep)
            if n >= want:
                break
        table = pa.concat_tables(parts)
        last = table.column("id")[-1].as_py()
        assert table.num_rows == want, (s, table.num_rows, want)
        assert last == report["sample"][s]["last_id"], (s, last, report["sample"][s]["last_id"])
        nbytes = sum(len(x.encode("utf-8")) for x in table.column("text").to_pylist())
        assert nbytes == report["sample"][s]["bytes"], (s, nbytes, report["sample"][s]["bytes"])
        k = len(parts)
        per = -(-table.num_rows // k)
        for j in range(k):
            _write(table.slice(j * per, per), out / "tokenizer" / s / f"train-{j:05d}-of-{k:05d}.parquet")
        res[s] = {"docs": table.num_rows, "bytes": nbytes, "last_id": last, "files": k}
        print(json.dumps({"tokenizer": s, **res[s]}), flush=True)
    return res


def build_pt(data: Path, pack: Path, out: Path, workers: int) -> dict:
    """Documents of the pre-training pack (train without held-out docs; full validation / test)."""
    res = {}
    with ProcessPoolExecutor(workers) as ex:
        for s in SUBSETS:
            res[s] = {}
            for split in ("train", "validation", "test"):
                man = json.loads((pack / s / split / "manifest.json").read_text())
                used = man["files"]
                k = len(used)
                jobs = []
                for j, u in enumerate(used):
                    stem = Path(u["file"]).stem
                    held = pack / s / split / f"{stem}.holdout"
                    jobs.append((str(data / s / u["file"]), str(out / "pt" / s / f"{split}-{j:05d}-of-{k:05d}.parquet"),
                                 str(held) if held.exists() else None))
                infos = list(ex.map(_filter_file, jobs))
                for u, i in zip(used, infos):
                    assert i["docs"] == u["docs"], (s, split, u["file"], i["docs"], u["docs"])
                    assert i["held_out"] == u.get("held_out", 0), (s, split, u["file"], i["held_out"], u.get("held_out"))
                res[s][split] = {"files": k, "docs": sum(i["docs"] for i in infos),
                                 "held_out": sum(i["held_out"] for i in infos), "empty": sum(i["empty"] for i in infos),
                                 "tokens_in_pack": man["tokens"], "source_files": [u["file"] for u in used]}
                print(json.dumps({"pt": s, "split": split, **{k2: v for k2, v in res[s][split].items()
                                                              if k2 != "source_files"}}), flush=True)
    return res


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, required=True, help="snapshot dir of yasutoshi-lab/pre-train")
    p.add_argument("--tokenizer", type=Path, required=True, help="dir with tokenizer_report.json")
    p.add_argument("--pack", type=Path, required=True, help="pack dir (<subset>/<split>/manifest.json)")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--stages", nargs="+", default=["tokenizer", "pt"])
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    summary = {"source": str(a.data)}
    if "tokenizer" in a.stages:
        summary["tokenizer"] = build_tokenizer(a.data, json.loads((a.tokenizer / "tokenizer_report.json").read_text()), a.out)
    if "pt" in a.stages:
        summary["pt"] = build_pt(a.data, a.pack, a.out, a.workers)
    (a.out / f"summary-{'-'.join(a.stages)}.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1))
    print("BUILD_DONE", flush=True)


if __name__ == "__main__":
    main()
