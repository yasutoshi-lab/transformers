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
"""Upload one milestone checkpoint (weights + optimizer + run signature) to a private Hugging Face repo.

学習の再開に使える状態（`state.pt`）を、ws3 が壊れたときの控えとして HF の private リポジトリに上げる。
train_primula.py が milestone の保存の後に別セッションで起動するので、学習は待たない。学習が止まったり落ちたりしても
アップロードは続き、途中で切れた分は次の起動のときに trainer が起動し直す。

* 置き場所: `<repo>/<ckpt-XXXXXXX>/`（`state.pt` と `meta.json`）。上げ終えたら `out/hf-upload/<name>.done` を置く
* 同じ checkpoint を 2 つのプロセスが同時に上げないよう、`out/hf-upload/<name>.lock` を flock する
* リポジトリが private でなければ上げずに止まる（作るときは private で作る）
* 上げた後に HF 上のファイルの大きさを照合する。`meta.json` には sha256 と学習コードの commit を記録する

Usage:
    python hf_upload_ckpt.py --out ~/primula-work/pt --ckpt ~/primula-work/pt/milestones/ckpt-0010000 \
        --repo yasutoshi-lab/Primula-v1-2B-PT-Checkpoints
"""

from __future__ import annotations

import argparse
import datetime as dt
import fcntl
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(64 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def code_commit() -> str:
    try:
        here = Path(__file__).resolve().parent
        return subprocess.run(["git", "-C", str(here), "rev-parse", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def upload(api, ckpt: Path, repo: str) -> None:
    """One attempt: make sure the repo is private, upload the folder in one commit and check the sizes."""
    api.create_repo(repo, repo_type="model", private=True, exist_ok=True)
    if not api.repo_info(repo, repo_type="model").private:
        raise SystemExit(f"[hf-upload] {repo} is not private: not uploading")
    files = sorted(f for f in ckpt.iterdir() if f.is_file() and not f.name.startswith("."))
    api.upload_folder(repo_id=repo, repo_type="model", folder_path=str(ckpt), path_in_repo=ckpt.name,
                      allow_patterns=[f.name for f in files], commit_message=f"{ckpt.name}")
    remote = {p.path: p.size for p in api.get_paths_info(repo, [f"{ckpt.name}/{f.name}" for f in files])}
    for f in files:
        hub = remote.get(f"{ckpt.name}/{f.name}")
        if hub != f.stat().st_size:
            raise RuntimeError(f"size mismatch for {f.name}: local {f.stat().st_size}, hub {hub}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, required=True, help="training output directory")
    p.add_argument("--ckpt", type=Path, required=True, help="milestone checkpoint directory (contains state.pt)")
    p.add_argument("--repo", required=True)
    p.add_argument("--retries", type=int, default=6)
    p.add_argument("--wait", type=float, default=600.0, help="seconds between attempts")
    a = p.parse_args()

    from huggingface_hub import HfApi

    marks = a.out / "hf-upload"
    marks.mkdir(exist_ok=True)
    done = marks / f"{a.ckpt.name}.done"
    lock = open(marks / f"{a.ckpt.name}.lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        print(f"[hf-upload] another upload of {a.ckpt.name} is running", flush=True)
        return
    if done.exists():
        print(f"[hf-upload] {a.ckpt.name} already uploaded", flush=True)
        return
    state = a.ckpt / "state.pt"
    if not state.exists():
        raise SystemExit(f"[hf-upload] no state.pt in {a.ckpt}")
    t0 = time.time()
    meta = {"checkpoint": a.ckpt.name, "bytes": state.stat().st_size, "sha256": sha256(state),
            "code_commit": code_commit(), "uploaded_from": str(a.ckpt)}
    (a.ckpt / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    print(f"[hf-upload] {json.dumps(meta)}", flush=True)
    api = HfApi()
    for attempt in range(1, a.retries + 1):
        try:
            upload(api, a.ckpt, a.repo)
            break
        except SystemExit:
            raise
        except Exception as e:  # network / hub errors: wait and retry
            print(f"[hf-upload] attempt {attempt}/{a.retries} failed: {e!r}", flush=True)
            if attempt == a.retries:
                raise SystemExit(f"[hf-upload] giving up on {a.ckpt.name}; the next trainer start retries")
            time.sleep(a.wait)
    stamp = dt.datetime.now().astimezone().isoformat(timespec="seconds")
    done.write_text(json.dumps({**meta, "repo": a.repo, "finished": stamp, "seconds": time.time() - t0}) + "\n")
    print(f"[hf-upload] {a.ckpt.name} -> {a.repo} done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    sys.exit(main())
