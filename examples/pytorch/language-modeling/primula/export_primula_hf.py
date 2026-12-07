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
"""Export a Primula training checkpoint (`ckpt-*/state.pt`) to a Hugging Face model directory.

学習の checkpoint から重みだけを取り出し、`save_pretrained` の形式（safetensors・config.json）と tokenizer を書き出す。
optimizer の状態と再開用の情報は含めない。書き出した後に読み直し、全パラメータが checkpoint と一致することと、
CPU で検証データの loss が有限であることを確かめる（GPU は使わない）。

Usage:
    python export_primula_hf.py --ckpt ~/primula-work/stage1/runs/G/ckpt-0007629 \
        --tokenizer ~/primula-work/tokenizer --out ~/primula-work/release/Primula-Pilot-Corolla
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import torch

from transformers import AutoModelForCausalLM, AutoTokenizer, PrimulaConfig, PrimulaForCausalLM


TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json")


def export(ckpt: Path, tokenizer: Path, out: Path, attn_backend: str) -> dict:
    """Write weights, config and tokenizer, then verify them.

    Args:
        ckpt: checkpoint directory with `state.pt` and `config.json`.
        tokenizer: directory with the Primula tokenizer files.
        out: output directory (must not exist).
        attn_backend: attention backend written to the exported config.

    Returns:
        A summary with the step, parameter count and the CPU check loss.

    Raises:
        FileExistsError: if `out` already exists.
        AssertionError: if a reloaded parameter differs from the checkpoint.
    """
    if out.exists():
        raise FileExistsError(out)
    cfg = PrimulaConfig.from_pretrained(ckpt)
    cfg.attn_backend = attn_backend
    st = torch.load(ckpt / "state.pt", map_location="cpu", mmap=True, weights_only=False)
    model = PrimulaForCausalLM(cfg)
    missing, unexpected = model.load_state_dict(st["model"], strict=True)
    assert not missing and not unexpected, (missing, unexpected)
    tmp = out.with_name(out.name + ".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    model.save_pretrained(tmp, safe_serialization=True)
    for f in TOKENIZER_FILES:
        shutil.copy2(tokenizer / f, tmp / f)

    re = AutoModelForCausalLM.from_pretrained(tmp, dtype=torch.float32)
    sd = re.state_dict()
    for k, v in st["model"].items():
        assert torch.equal(sd[k], v), k
    tok = AutoTokenizer.from_pretrained(tmp)
    ids = tok("Primula is a looped transformer. " * 8, return_tensors="pt").input_ids
    re.eval()
    with torch.no_grad():
        loss = re(input_ids=ids, labels=ids).loss.item()
    assert torch.isfinite(torch.tensor(loss)), loss
    tmp.rename(out)
    return {"step": st["step"], "params": sum(v.numel() for v in st["model"].values()), "check_loss": loss}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--tokenizer", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--attn-backend", default="sdpa", choices=["sdpa", "flex"])
    a = p.parse_args()
    print(json.dumps({"out": str(a.out), **export(a.ckpt, a.tokenizer, a.out, a.attn_backend)}), flush=True)


if __name__ == "__main__":
    main()
