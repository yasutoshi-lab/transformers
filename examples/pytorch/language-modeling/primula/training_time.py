#!/usr/bin/env python
"""Total training time of a Primula run, rebuilt from the launcher log and train.jsonl.

本番の総学習時間を、launcher のログ（`pt.log`）と `train.jsonl` から組み立て直す。学習を止めずに、いつでも
何度でも回せる（読むだけ）。結果は `--out` の JSON に上書きし、`--ledger` の JSONL に 1 行追記する。

* 実働時間（wall）: launcher の `start` から、次の `blackout: sleeping`（停止枠に入った）・`trainer exited with`
  （異常終了）・`DONE` までの区間の合計。checkpoint の読み込み・compile・評価・保存を含む、GPU を占有していた時間
* step の時間（compute）: `train.jsonl` の `step_s` の合計（前向き・逆向き・optimizer）。異常終了でやり直した
  step も数える（実際に計算した時間なので）。進んだ step 数は重複を除いて数える
* GPU 時間: 実働時間 × GPU 数（`--gpus`）
* 経過時間（calendar）: 最初の `start` から現在（終わっていれば最後の区間の終わり）まで

Usage:
    python training_time.py --log ~/primula-work/runs/pt.log --run ~/primula-work/runs/pt \
        --out ~/primula-work/runs/pt-training-time.json --ledger ~/primula-work/runs/pt-training-time.jsonl
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import re
from pathlib import Path

TZ = dt.timezone(dt.timedelta(hours=9))
STAMP = r"(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})"
RE_START = re.compile(rf"^\[launcher\] {STAMP} start \(latest checkpoint step (\d+)\)")
RE_SLEEP = re.compile(rf"^\[launcher\] {STAMP} blackout: sleeping")
RE_EXIT = re.compile(rf"^\[launcher\] {STAMP} trainer exited with (\d+)")


def _t(s: str) -> dt.datetime:
    return dt.datetime.strptime(s, "%Y-%m-%d %H:%M:%S").replace(tzinfo=TZ)


def sessions(log: Path, last_step_time: dt.datetime | None) -> list[dict]:
    """Running intervals of the trainer: `[{start, end, end_reason, from_step}]` (end None while running).

    Args:
        log (Path): The launcher's stdout log.
        last_step_time (datetime | None): Time of the newest step row, used as the end of a run that printed DONE.

    Returns:
        list[dict]: One entry per launcher `start`.
    """
    out, cur = [], None
    for line in log.read_text(errors="replace").splitlines():
        if m := RE_START.match(line):
            if cur is not None:  # a start without a recorded end (should not happen): close it here
                cur.update(end=_t(m.group(1)), end_reason="unknown")
                out.append(cur)
            cur = {"start": _t(m.group(1)), "end": None, "end_reason": None, "from_step": int(m.group(2))}
        elif cur is not None and (m := RE_SLEEP.match(line)):
            cur.update(end=_t(m.group(1)), end_reason="pause")
            out.append(cur)
            cur = None
        elif cur is not None and (m := RE_EXIT.match(line)):
            cur.update(end=_t(m.group(1)), end_reason=f"exit {m.group(2)}")
            out.append(cur)
            cur = None
        elif cur is not None and line.startswith("[launcher] DONE"):
            cur.update(end=last_step_time, end_reason="done")
            out.append(cur)
            cur = None
    if cur is not None:
        out.append(cur)
    return out


def step_rows(run: Path) -> list[dict]:
    """Step rows of train.jsonl (loss rows only; skips eval rows and lines cut by a crash)."""
    rows = []
    for line in (run / "train.jsonl").read_text(errors="replace").splitlines():
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if "loss" in r and "step_s" in r:
            rows.append(r)
    return rows


def _h(sec: float) -> float:
    return round(sec / 3600, 3)


def main() -> None:
    """Build the summary, write `--out`, append to `--ledger` and print a short table."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--log", type=Path, required=True)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--gpus", type=int, default=2)
    p.add_argument("--total-steps", type=int, default=40055)
    p.add_argument("--tokens-per-step", type=int, default=1048576)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--ledger", type=Path, default=None)
    a = p.parse_args()
    now = dt.datetime.now(TZ)
    rows = step_rows(a.run)
    times = [dt.datetime.fromisoformat(r["time"]) for r in rows if "time" in r]
    ss = sessions(a.log, max(times) if times else None)
    sess = []
    for s in ss:
        end = s["end"] or now
        n = [r for r, t in zip(rows, times) if s["start"] <= t <= end]
        steps = [r["step"] for r in n]
        sess.append({"start": s["start"].isoformat(), "end": s["end"].isoformat() if s["end"] else None,
                     "end_reason": s["end_reason"] or "running", "wall_h": _h((end - s["start"]).total_seconds()),
                     "from_step": s["from_step"], "steps": [min(steps), max(steps)] if steps else None,
                     "step_rows": len(n), "compute_h": _h(sum(r["step_s"] for r in n))})
    wall = sum((( (s["end"] or now) - s["start"]).total_seconds()) for s in ss)
    done = len({r["step"] for r in rows})
    last = max((r["step"] for r in rows), default=0)
    res = {
        "as_of": now.isoformat(timespec="seconds"),
        "last_step": last, "steps_done": done, "step_rows": len(rows), "total_steps": a.total_steps,
        "tokens_done": last * a.tokens_per_step,
        "wall_h": _h(wall), "compute_h": _h(sum(r["step_s"] for r in rows)), "gpu_h": _h(wall * a.gpus),
        "calendar_h": _h(((ss[-1]["end"] or now) - ss[0]["start"]).total_seconds()) if ss else 0.0,
        "sessions_n": len(ss), "pauses": sum(s["end_reason"] == "pause" for s in ss),
        "crashes": sum(str(s["end_reason"]).startswith("exit") for s in ss),
        "running": bool(ss) and ss[-1]["end"] is None,
        "sessions": sess,
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = a.out.with_suffix(".tmp")
    tmp.write_text(json.dumps(res, indent=1, ensure_ascii=False))
    tmp.replace(a.out)
    if a.ledger:
        with open(a.ledger, "a") as f:
            f.write(json.dumps({k: v for k, v in res.items() if k != "sessions"}, ensure_ascii=False) + "\n")
    print(f"as of {res['as_of']}: step {last}/{a.total_steps}  wall {res['wall_h']:.2f} h  "
          f"compute {res['compute_h']:.2f} h  GPU {res['gpu_h']:.2f} h  calendar {res['calendar_h']:.2f} h  "
          f"sessions {res['sessions_n']} (pauses {res['pauses']}, crashes {res['crashes']})")
    for s in sess:
        print(f"  {s['start']} -> {s['end'] or 'running':25s} {s['end_reason']:8s} wall {s['wall_h']:7.3f} h  "
              f"steps {s['steps']}  compute {s['compute_h']:.3f} h")


if __name__ == "__main__":
    main()
