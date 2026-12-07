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
* mid: Mid-Training の混合（設計書 §3.3）のうち pre-train から取る部分。事前学習で使っていない文書だけを使う。
  - wikipedia-ja / wikipedia-en: 取り置いた Wikipedia の全量。en は足りない分を pack の範囲より後ろの Wikipedia から足す
  - fineweb-ja / fineweb-en: pack の範囲より後ろの web 文書（source が wikipedia でないもの）
  - math / code: pack の範囲より後ろのファイル
  量は Primula の tokenizer のトークン数（bos・eos を含む）で決め、ファイル順に読んで、予算に達した文書までを入れる。
  FineWeb の ja / en は、Wikipedia と FineWeb を足した ja / en の量が `--mid-ja-share` の比になるように配分する
* mid-distill: Mid の蒸留データ（`--distill` の yasutoshi-lab/qwen3.8-flash-next-self-distillation）から
  reasoning_effort のラベルを外したもの（設計書 §3.3）。思考の有無は `mode` と `thinking` で残す。
  Qwen の tokenizer で数えた `prompt_tokens`・`completion_tokens` も外す。行は全件・元の順のまま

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
SHARD_ROWS = 100_000

_TOK = None


def _init_tok(path: str) -> None:
    global _TOK
    os.environ.setdefault("RAYON_RS_NUM_CPUS", "1")
    from tokenizers import Tokenizer

    _TOK = Tokenizer.from_file(path)


def _select(job: tuple) -> tuple[pa.Table, list[int]]:
    """Pick documents of one source file for a Mid component and count their tokens (bos + text + eos).

    mode: "held" = ids in the hold-out list, "wiki" / "web" = source is / is not wikipedia, "all" = every document.
    """
    src, mode, held_path = job
    t = pq.read_table(src)
    ids, texts, srcs = (t.column(c).to_pylist() for c in ("id", "text", "source"))
    held = set(Path(held_path).read_text().split()) if mode == "held" else set()
    keep = []
    for i in range(len(ids)):
        if not texts[i]:
            continue
        w = srcs[i].startswith("wikipedia")
        if (mode == "held" and ids[i] in held) or (mode == "wiki" and w) or (mode == "web" and not w) or mode == "all":
            keep.append(i)
    sel = t.take(pa.array(keep, type=pa.int64()))
    ntok = [len(e.ids) + 2 for e in _TOK.encode_batch([texts[i] for i in keep], add_special_tokens=False)]
    return sel, ntok


def _write_shards(table: pa.Table, d: Path) -> int:
    k = max(1, -(-table.num_rows // SHARD_ROWS))
    for j in range(k):
        _write(table.slice(j * SHARD_ROWS, SHARD_ROWS), d / f"train-{j:05d}-of-{k:05d}.parquet")
    return k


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


def _collect(ex, jobs: list[tuple], budget: float | None) -> tuple[pa.Table, int, str]:
    """Run `_select` over jobs in file order; stop at the document where the token budget is reached."""
    parts, total, last_file = [], 0, None
    step = max(1, ex._max_workers)
    for b in range(0, len(jobs), step):
        for job, (sel, ntok) in zip(jobs[b:b + step], ex.map(_select, jobs[b:b + step])):
            if budget is not None and total + sum(ntok) >= budget:
                cum, n = total, 0
                for x in ntok:
                    cum += x
                    n += 1
                    if cum >= budget:
                        break
                parts.append(sel.slice(0, n))
                return pa.concat_tables(parts), cum, Path(job[0]).name
            parts.append(sel)
            total += sum(ntok)
            last_file = Path(job[0]).name
    if budget is not None:
        raise SystemExit(f"budget {budget} not reached ({total})")
    return pa.concat_tables(parts), total, last_file


def build_mid(data: Path, tokenizer: Path, pack: Path, out: Path, workers: int, b: dict) -> dict:
    """Pre-train documents of the Mid-Training mixture (all unused in pretraining)."""
    after = {}
    for s in SUBSETS:
        man = json.loads((pack / s / "train" / "manifest.json").read_text())
        files = sorted(glob.glob(str(data / s / "train-*.parquet")))
        n_used = len(man["files"])
        assert Path(files[n_used - 1]).name == man["last_file"], (s, files[n_used - 1], man["last_file"])
        after[s] = (man, files[:n_used], files[n_used:])
    res = {}
    with ProcessPoolExecutor(workers, initializer=_init_tok, initargs=(str(tokenizer / "tokenizer.json"),)) as ex:

        def run(name, jobs, budget):
            t, ntok, last = _collect(ex, jobs, budget)
            k = _write_shards(t, out / "mid" / name)
            res[name] = {"docs": t.num_rows, "tokens": ntok, "budget": budget, "last_file": last,
                         "last_id": t.column("id")[-1].as_py(), "files": k}
            print(json.dumps({"mid": name, **res[name]}), flush=True)
            return ntok

        wiki = {}
        for s in ("ja", "en"):
            man, used, rest = after[s]
            jobs = [(f, "held", str(pack / s / "train" / f"{Path(f).stem}.holdout")) for f in used
                    if (pack / s / "train" / f"{Path(f).stem}.holdout").exists()]
            held_t, held_tok, _ = _collect(ex, jobs, None)
            assert held_t.num_rows == man["held_out_docs"], (s, held_t.num_rows, man["held_out_docs"])
            parts, tok = [held_t], held_tok
            if b[f"wikipedia-{s}"] > held_tok:
                extra_t, extra_tok, _ = _collect(ex, [(f, "wiki", None) for f in rest], b[f"wikipedia-{s}"] - held_tok)
                parts.append(extra_t)
                tok += extra_tok
            t = pa.concat_tables(parts)
            k = _write_shards(t, out / "mid" / f"wikipedia-{s}")
            res[f"wikipedia-{s}"] = {"docs": t.num_rows, "tokens": tok, "held_out_docs": held_t.num_rows,
                                     "held_out_tokens": held_tok, "budget": b[f"wikipedia-{s}"],
                                     "last_id": t.column("id")[-1].as_py(), "files": k}
            print(json.dumps({"mid": f"wikipedia-{s}", **res[f"wikipedia-{s}"]}), flush=True)
            wiki[s] = tok
        total = wiki["ja"] + wiki["en"] + b["fineweb"]
        for s, share in (("ja", b["ja_share"]), ("en", 1 - b["ja_share"])):
            run(f"fineweb-{s}", [(f, "web", None) for f in after[s][2]], total * share - wiki[s])
        for s in ("math", "code"):
            run(s, [(f, "all", None) for f in after[s][2]], b[s])
    return res


DISTILL_DROP = ("reasoning_effort", "prompt_tokens", "completion_tokens")


def build_mid_distill(distill: Path, out: Path) -> dict:
    """Distillation data for Mid-Training with the reasoning_effort label removed."""
    files = sorted(glob.glob(str(distill / "data" / "train-*.parquet")))
    assert files, distill
    tables, effort = [], {}
    for f in files:
        t = pq.read_table(f)
        mode, eff, think = (t.column(c).to_pylist() for c in ("mode", "reasoning_effort", "thinking"))
        for m, e, th in zip(mode, eff, think):
            assert (m == "no_reasoning") == (e in ("", "none")), (f, m, e)
            assert m in ("reasoning", "no_reasoning"), (f, m)
            assert (m == "no_reasoning") == (not th), (f, m, bool(th))
            effort[e] = effort.get(e, 0) + 1
        tables.append(t.drop_columns(list(DISTILL_DROP)))
    t = pa.concat_tables(tables)
    k = _write_shards(t, out / "mid" / "distillation")
    modes = {}
    for m in t.column("mode").to_pylist():
        modes[m] = modes.get(m, 0) + 1
    res = {"rows": t.num_rows, "files": k, "mode": modes, "source_effort": effort, "columns": t.column_names}
    print(json.dumps({"mid-distill": res}), flush=True)
    return res


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, required=True, help="snapshot dir of yasutoshi-lab/pre-train")
    p.add_argument("--tokenizer", type=Path, required=True, help="dir with tokenizer_report.json")
    p.add_argument("--pack", type=Path, required=True, help="pack dir (<subset>/<split>/manifest.json)")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--stages", nargs="+", default=["tokenizer", "pt"], choices=["tokenizer", "pt", "mid", "mid-distill"])
    p.add_argument("--distill", type=Path, help="snapshot dir of yasutoshi-lab/qwen3.8-flash-next-self-distillation")
    p.add_argument("--mid-wikipedia-ja", type=float, default=0.0, help="0 = all held-out ja Wikipedia only")
    p.add_argument("--mid-wikipedia-en", type=float, default=0.78e9)
    p.add_argument("--mid-fineweb", type=float, default=0.9e9, help="FineWeb ja + en tokens")
    p.add_argument("--mid-ja-share", type=float, default=0.5, help="ja share of Wikipedia + FineWeb in Mid")
    p.add_argument("--mid-math", type=float, default=1.5e9)
    p.add_argument("--mid-code", type=float, default=1.2e9)
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    summary = {"source": str(a.data)}
    if "tokenizer" in a.stages:
        summary["tokenizer"] = build_tokenizer(a.data, json.loads((a.tokenizer / "tokenizer_report.json").read_text()), a.out)
    if "pt" in a.stages:
        summary["pt"] = build_pt(a.data, a.pack, a.out, a.workers)
    if "mid" in a.stages:
        budgets = {"wikipedia-ja": a.mid_wikipedia_ja, "wikipedia-en": a.mid_wikipedia_en, "fineweb": a.mid_fineweb,
                   "ja_share": a.mid_ja_share, "math": a.mid_math, "code": a.mid_code}
        summary["mid"] = build_mid(a.data, a.tokenizer, a.pack, a.out, a.workers, budgets)
        summary["mid_budgets"] = budgets
    if "mid-distill" in a.stages:
        summary["mid-distill"] = build_mid_distill(a.distill, a.out)
    (a.out / f"summary-{'-'.join(a.stages)}.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1))
    print("BUILD_DONE", flush=True)


if __name__ == "__main__":
    main()
