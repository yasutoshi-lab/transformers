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
"""CPU tests of the checkpoint policy of train_primula.py (rotation, milestones, damaged files, disk guard)."""

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_primula as tp  # noqa: E402

from transformers import PrimulaConfig, PrimulaForCausalLM  # noqa: E402


def tiny():
    cfg = PrimulaConfig(vocab_size=61, hidden_size=32, intermediate_size=64, num_attention_heads=4,
                        num_key_value_heads=2, head_dim=8, rosette_layers=1, scape_layers=2, corolla_layers=1,
                        gated_norm_rank=4, thrum_window=3, rope_theta=1e4, partial_rotary_factor=0.5)
    m = PrimulaForCausalLM(cfg)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
    m(torch.randint(0, 61, (1, 8)), labels=torch.randint(0, 61, (1, 8))).loss.backward()
    opt.step()
    return m, opt


def test_rotation_and_milestones(tmp_path):
    m, opt = tiny()
    ms = {300}
    for step in range(100, 1300, 100):
        tp.save_ckpt(tmp_path, step, m, opt, keep=3, run={"x": 1}, extra={"skipped": 0},
                     milestone=tp.is_milestone(step, ms, 1000))
    rolling = [p.parent.name for p in tp.ckpts(tmp_path)]
    assert rolling == ["ckpt-0001000", "ckpt-0001100", "ckpt-0001200"]
    kept = sorted(p.name for p in (tmp_path / "milestones").iterdir())
    assert kept == ["ckpt-0000300", "ckpt-0001000"]
    st = torch.load(tmp_path / "milestones" / "ckpt-0000300" / "state.pt", weights_only=False)
    assert st["step"] == 300 and "opt" in st and st["extra"] == {"skipped": 0}
    # the milestone is a hard link of the rolling file while both exist
    a = (tmp_path / "ckpt-0001000" / "state.pt").stat()
    b = (tmp_path / "milestones" / "ckpt-0001000" / "state.pt").stat()
    assert a.st_ino == b.st_ino


def test_same_step_not_rewritten_but_archived(tmp_path):
    m, opt = tiny()
    tp.save_ckpt(tmp_path, 3000, m, opt, keep=8)
    t0 = (tmp_path / "ckpt-0003000" / "state.pt").stat().st_mtime_ns
    tp.save_ckpt(tmp_path, 3000, m, opt, keep=8, milestone=True)
    assert (tmp_path / "ckpt-0003000" / "state.pt").stat().st_mtime_ns == t0
    assert (tmp_path / "milestones" / "ckpt-0003000" / "state.pt").exists()


def test_load_latest_skips_damaged(tmp_path):
    m, opt = tiny()
    tp.save_ckpt(tmp_path, 100, m, opt, keep=8)
    tp.save_ckpt(tmp_path, 200, m, opt, keep=8)
    f = tmp_path / "ckpt-0000200" / "state.pt"
    f.write_bytes(f.read_bytes()[: f.stat().st_size // 3])  # truncated
    msgs = []
    ck, st = tp.load_latest(tmp_path, log=msgs.append)
    assert ck.parent.name == "ckpt-0000100" and st["step"] == 100 and msgs
    sd = m.state_dict()
    for k, v in st["model"].items():
        assert torch.equal(v, sd[k])


def test_disk_guard(tmp_path):
    m, opt = tiny()
    with pytest.raises(SystemExit):
        tp.save_ckpt(tmp_path, 100, m, opt, keep=8, need_bytes=1 << 62)
    assert not list(tmp_path.glob("ckpt-*")) and not list(tmp_path.glob(".tmp-*"))


def test_milestone_rule():
    assert tp.is_milestone(3000, {2000, 3000}, 10000)
    assert tp.is_milestone(20000, set(), 10000)
    assert not tp.is_milestone(0, set(), 10000)
    assert not tp.is_milestone(2500, {2000}, 0)


def test_loop_stats_runs():
    """Codex M8: the loop / K/V statistics come out for a Pollination model (CPU, tiny)."""
    m, _ = tiny()
    m.config.pollination = True
    m.model.config.pollination = True
    ids = torch.randint(0, 61, (1, 16))
    pos = torch.arange(16)[None]
    res = tp.loop_stats(m, ids, pos, seed=1, loops=4)
    for k in ("state_adj/2", "state_same/4", "k_same/3/mean", "v_same/4/max", "h0_sens/state/1", "h0_sens/state/4",
              "h0_sens/k/2/mean", "h0_sens/v/4/mean"):
        assert k in res and res[k] == res[k], k
    assert m.training


def _truncate(f):
    f.write_bytes(f.read_bytes()[: f.stat().st_size // 3])


def test_damaged_newest_is_quarantined_and_step_can_be_saved_again(tmp_path):
    m, opt = tiny()
    tp.save_ckpt(tmp_path, 100, m, opt, keep=8)
    tp.save_ckpt(tmp_path, 200, m, opt, keep=8)
    _truncate(tmp_path / "ckpt-0000200" / "state.pt")
    ck, st = tp.load_latest(tmp_path, log=lambda _: None, quarantine_bad=True)
    assert st["step"] == 100
    assert not (tmp_path / "ckpt-0000200").exists() and len(list((tmp_path / "quarantine").iterdir())) == 1
    tp.save_ckpt(tmp_path, 200, m, opt, keep=8)  # re-run of step 200 is written again
    assert tp.read_ckpt(tmp_path / "ckpt-0000200" / "state.pt")["step"] == 200


def test_apply_failure_and_wrong_step_fall_back(tmp_path):
    m, opt = tiny()
    tp.save_ckpt(tmp_path, 100, m, opt, keep=8)
    tp.save_ckpt(tmp_path, 200, m, opt, keep=8)
    f = tmp_path / "ckpt-0000200" / "state.pt"
    st = torch.load(f, weights_only=False)
    st["step"] = 300
    torch.save(st, f)
    calls = []

    def apply(s):
        calls.append(s["step"])

    ck, st = tp.load_latest(tmp_path, apply, log=lambda _: None)
    assert st["step"] == 100 and calls == [100]

    def bad_apply(s):
        raise RuntimeError("size mismatch")

    # not a broken file (e.g. another model config): stop, do not skip or move anything
    with pytest.raises(RuntimeError):
        tp.load_latest(tmp_path, bad_apply, log=lambda _: None, quarantine_bad=True)
    assert (tmp_path / "ckpt-0000100" / "state.pt").exists()


def test_settings_mismatch_stops_without_fallback(tmp_path):
    m, opt = tiny()
    tp.save_ckpt(tmp_path, 100, m, opt, keep=8)
    tp.save_ckpt(tmp_path, 200, m, opt, keep=8)

    def apply(s):
        raise SystemExit("settings differ")

    with pytest.raises(SystemExit, match="settings differ"):
        tp.load_latest(tmp_path, apply, log=lambda _: None, quarantine_bad=True)
    assert (tmp_path / "ckpt-0000200" / "state.pt").exists()


def test_milestone_used_when_rolling_is_gone(tmp_path):
    m, opt = tiny()
    tp.save_ckpt(tmp_path, 3000, m, opt, keep=8, milestone=True)
    import shutil

    shutil.rmtree(tmp_path / "ckpt-0003000")
    ck, st = tp.load_latest(tmp_path, log=lambda _: None)
    assert ck.parent.parent.name == "milestones" and st["step"] == 3000


def test_no_checkpoint_returns_none(tmp_path):
    assert tp.load_latest(tmp_path) == (None, None)


def test_pending_milestone_is_archived_before_rotation(tmp_path):
    """A crash between publishing ckpt-3000 and archiving it: the next save archives it before rotating."""
    m, opt = tiny()
    tp.save_ckpt(tmp_path, 3000, m, opt, keep=1)  # archive "lost"
    is_ms = lambda s: s == 3000  # noqa: E731
    tp.save_ckpt(tmp_path, 3100, m, opt, keep=1, is_ms=is_ms)
    assert not (tmp_path / "ckpt-0003000").exists()
    assert tp.read_ckpt(tmp_path / "milestones" / "ckpt-0003000" / "state.pt")["step"] == 3000


def test_failed_write_and_stale_tmp_are_cleaned(tmp_path, monkeypatch):
    m, opt = tiny()
    (tmp_path / ".tmp-ckpt-0000050").mkdir()
    (tmp_path / ".tmp-ckpt-0000050" / "state.pt").write_bytes(b"x" * 100)

    def full(*a, **k):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(tp.torch, "save", full)
    with pytest.raises(SystemExit, match="No space"):
        tp.save_ckpt(tmp_path, 100, m, opt, keep=8)
    assert not list(tmp_path.glob(".tmp-*")) and not list(tmp_path.glob("ckpt-*"))


def test_signature_legacy_defaults():
    run = {"fp8": "none", "beta1": "0.9", "lr": "0.0003", "data_id": "abc"}
    diff, missing = tp.signature_diff({"lr": "0.0003"}, run)
    assert diff == {} and missing == ["data_id"]
    diff, _ = tp.signature_diff({"lr": "0.0003"}, {**run, "fp8": "mx"})
    assert "fp8" in diff
    diff, _ = tp.signature_diff({"lr": "0.0003", "fp8": "none"}, {**run, "fp8": "mx"}, ignore=("fp8",))
    assert diff == {}


def test_transient_read_error_does_not_quarantine(tmp_path, monkeypatch):
    m, opt = tiny()
    tp.save_ckpt(tmp_path, 100, m, opt, keep=8)

    def eio(*a, **k):
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr(tp.torch, "load", eio)
    with pytest.raises(PermissionError):
        tp.load_latest(tmp_path, log=lambda _: None, quarantine_bad=True)
    assert (tmp_path / "ckpt-0000100" / "state.pt").exists() and not (tmp_path / "quarantine").exists()


def test_run_that_saved_before_does_not_restart_from_scratch(tmp_path):
    m, opt = tiny()
    tp.save_ckpt(tmp_path, 100, m, opt, keep=8)
    _truncate(tmp_path / "ckpt-0000100" / "state.pt")
    with pytest.raises(SystemExit):
        tp.load_latest(tmp_path, log=lambda _: None, quarantine_bad=True)
    with pytest.raises(SystemExit, match="not starting from scratch"):  # the next launch
        tp.load_latest(tmp_path, log=lambda _: None, quarantine_bad=True)


def test_check_opt_state(tmp_path):
    m, opt = tiny()
    sd = opt.state_dict()
    tp.check_opt_state(sd, opt, (0.9, 0.999))
    with pytest.raises(SystemExit):
        tp.check_opt_state(sd, opt, (0.9, 0.95))
    import copy

    bad = copy.deepcopy(sd)
    del bad["state"][0]["exp_avg"]
    with pytest.raises(tp.CorruptCheckpoint):
        tp.check_opt_state(bad, opt, (0.9, 0.999))
    bad = copy.deepcopy(sd)
    bad["state"][0]["exp_avg_sq"] = bad["state"][0]["exp_avg_sq"][:1]
    with pytest.raises(tp.CorruptCheckpoint):
        tp.check_opt_state(bad, opt, (0.9, 0.999))
    fresh = torch.optim.AdamW(m.parameters(), lr=1e-3)
    tp.check_opt_state(fresh.state_dict(), opt, (0.9, 0.999))  # empty state before the first update is fine


def test_milestone_with_another_inode_is_replaced(tmp_path):
    m, opt = tiny()
    tp.save_ckpt(tmp_path, 3000, m, opt, keep=8, milestone=True)
    ms = tmp_path / "milestones" / "ckpt-0003000" / "state.pt"
    ms.unlink()
    ms.write_bytes(b"broken")
    tp.save_ckpt(tmp_path, 3100, m, opt, keep=1, is_ms=lambda s: s == 3000)
    assert tp.read_ckpt(ms)["step"] == 3000


def test_repair_jsonl(tmp_path):
    f = tmp_path / "train.jsonl"
    f.write_text('{"step": 1}\n{"step": 2, "lo')
    tp.repair_jsonl(f)
    with open(f, "a") as h:
        h.write('{"step": 3}\n')
    assert f.read_text().splitlines()[-1] == '{"step": 3}'


def test_eager_modules_restores_compile():
    m, _ = tiny()
    m.model.compile_blocks()
    compiled = [x for x in m.modules() if x._compiled_call_impl is not None]
    assert compiled
    with tp.eager_modules(m):
        assert all(x._compiled_call_impl is None for x in m.modules())
    assert all(x._compiled_call_impl is not None for x in compiled)


def test_watch_parent_exits_when_parent_dies(tmp_path):
    """A worker whose torchrun agent was killed (-9) exits by itself instead of training on as an orphan."""
    import os
    import signal
    import subprocess
    import time

    here = Path(tp.__file__).parent
    child = (f"import sys, time; sys.path.insert(0, {str(here)!r}); import train_primula as t; "
             f"t.watch_parent(0.2); open({str(tmp_path / 'ready')!r}, 'w').close(); time.sleep(60)")
    parent = (f"import subprocess, sys, time; p = subprocess.Popen([sys.executable, '-c', {child!r}], "
              f"start_new_session=True); print(p.pid, flush=True); time.sleep(60)")
    pp = subprocess.Popen([sys.executable, "-c", parent], stdout=subprocess.PIPE, text=True)
    cpid = int(pp.stdout.readline())
    for _ in range(600):
        if (tmp_path / "ready").exists():
            break
        time.sleep(0.1)
    assert (tmp_path / "ready").exists()
    pp.send_signal(signal.SIGKILL)
    pp.wait()
    for _ in range(50):
        try:
            os.kill(cpid, 0)
        except ProcessLookupError:
            break
        time.sleep(0.1)
    else:
        os.kill(cpid, signal.SIGKILL)
        raise AssertionError("orphaned worker kept running")


def test_fp8_probe_rows_without_touching_grads():
    """The FP8 monitor pass records forward and backward rows and leaves `.grad` alone (no DDP sync involved)."""
    from transformers.models.primula.modeling_primula import convert_to_fp8

    m, _ = tiny()
    m.zero_grad(set_to_none=True)
    convert_to_fp8(m, "tensor")
    ids = torch.randint(0, 61, (1, 48))
    pos = torch.arange(48)[None]
    rows = tp.fp8_probe(m, ids, pos, seed=1, R=3, full=True, length=32)
    kinds = {r["kind"] for r in rows}
    assert {"x", "w", "dy", "wt", "dyt", "xt"} <= kinds
    assert all(p.grad is None for p in m.parameters())
    assert not tp.FP8_MONITOR["on"] and tp.FP8_MONITOR["rows"] == []


def test_launcher_resets_restart_count_when_checkpoint_advances(tmp_path):
    """run_primula.sh: PRIMULA_MAX_RESTARTS counts failures in a row without a new checkpoint."""
    import os
    import subprocess

    out, runs = tmp_path / "out", tmp_path / "runs"
    # fake python: run 1 fails without saving, run 2 saves step 100 and fails, run 3 fails without saving
    fake = tmp_path / "fakepy"
    fake.write_text(
        "#!/usr/bin/env bash\n"
        f'n=$(( $(cat {runs} 2>/dev/null || echo 0) + 1 )); echo $n > {runs}\n'
        f'if [ $n -eq 2 ]; then mkdir -p {out}/ckpt-0000100; touch {out}/ckpt-0000100/state.pt; fi\n'
        "exit 1\n"
    )
    fake.chmod(0o755)
    sh = Path(tp.__file__).parent / "run_primula.sh"
    env = {**os.environ, "PY": str(fake), "PRIMULA_MAX_RESTARTS": "1", "PRIMULA_RESTART_DELAY": "0"}
    r = subprocess.run(["bash", str(sh), str(out), "2", "--", "--blackout", "0"], env=env, capture_output=True,
                       text=True, timeout=60)
    assert r.returncode == 1
    assert runs.read_text().strip() == "3"  # without the reset the launcher would stop after run 2
    assert "restart count reset" in r.stdout


class _FakeHub:
    """Stand-in for huggingface_hub.HfApi (records uploads; `private` decides whether the repo is private)."""

    private = True
    files: dict = {}

    def __init__(self, *args, **kwargs):
        pass

    def create_repo(self, repo, repo_type, private, exist_ok):
        assert private

    def repo_info(self, repo, repo_type):
        from types import SimpleNamespace

        return SimpleNamespace(private=_FakeHub.private)

    def upload_folder(self, repo_id, repo_type, folder_path, path_in_repo, allow_patterns, commit_message):
        for name in allow_patterns:
            _FakeHub.files[f"{path_in_repo}/{name}"] = (Path(folder_path) / name).stat().st_size

    def get_paths_info(self, repo, paths):
        from types import SimpleNamespace

        return [SimpleNamespace(path=p, size=_FakeHub.files[p]) for p in paths if p in _FakeHub.files]


def _run_upload(monkeypatch, out, ck):
    import hf_upload_ckpt
    import huggingface_hub

    monkeypatch.setattr(huggingface_hub, "HfApi", _FakeHub)
    monkeypatch.setattr(sys, "argv", ["x", "--out", str(out), "--ckpt", str(ck), "--repo", "u/r", "--wait", "0"])
    hf_upload_ckpt.main()


def test_hf_upload_marks_done_and_skips_next_time(tmp_path, monkeypatch):
    import json

    out = tmp_path / "out"
    ck = out / "milestones" / "ckpt-0010000"
    ck.mkdir(parents=True)
    (ck / "state.pt").write_bytes(b"x" * 1000)
    _FakeHub.private, _FakeHub.files = True, {}
    _run_upload(monkeypatch, out, ck)
    assert _FakeHub.files == {"ckpt-0010000/state.pt": 1000, "ckpt-0010000/meta.json": (ck / "meta.json").stat().st_size}
    done = json.loads((out / "hf-upload" / "ckpt-0010000.done").read_text())
    assert done["repo"] == "u/r" and len(done["sha256"]) == 64
    _FakeHub.files = {}
    _run_upload(monkeypatch, out, ck)  # already done: nothing is uploaded again
    assert _FakeHub.files == {}


def test_hf_upload_refuses_a_public_repo(tmp_path, monkeypatch):
    out = tmp_path / "out"
    ck = out / "milestones" / "ckpt-0010000"
    ck.mkdir(parents=True)
    (ck / "state.pt").write_bytes(b"x")
    _FakeHub.private, _FakeHub.files = False, {}
    with pytest.raises(SystemExit, match="not private"):
        _run_upload(monkeypatch, out, ck)
    assert _FakeHub.files == {} and not (out / "hf-upload" / "ckpt-0010000.done").exists()
