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
"""GPU blackout windows for Primula training on ws3-arc / ws1-arc.

2026-12-04 の Curator 指示: 2027-01-15 までは、平日（土日・祝日を除く）の 8:30〜17:30 は学習を止める。
それ以降は終日学習してよい。時刻は Asia/Tokyo。

Usage (from the launcher):
    python primula_schedule.py wait [--margin S] [--paused FILE]
        # 起動してよいまでの秒数を出力（今すぐ起動してよければ 0）。停止枠の中、または停止枠の開始まで
        # S 秒未満なら、その枠が明けるまで待つ。FILE（trainer の PAUSED）に resume_after があれば、その時刻まで待つ
    python primula_schedule.py status
"""

from __future__ import annotations

import argparse
import datetime as dt
from zoneinfo import ZoneInfo


TZ = ZoneInfo("Asia/Tokyo")
BLACKOUT_UNTIL = dt.date(2027, 1, 15)  # inclusive
BLACKOUT_START = dt.time(8, 30)
BLACKOUT_END = dt.time(17, 30)
# Japanese national holidays inside the blackout period (Dec 2026 has none).
HOLIDAYS = {dt.date(2027, 1, 1), dt.date(2027, 1, 11)}


def _blackout_day(d: dt.date) -> bool:
    return d <= BLACKOUT_UNTIL and d.weekday() < 5 and d not in HOLIDAYS


def in_blackout(now: dt.datetime | None = None) -> bool:
    """Return True when `now` (Asia/Tokyo) is inside a blackout window."""
    now = (now or dt.datetime.now(TZ)).astimezone(TZ)
    return _blackout_day(now.date()) and BLACKOUT_START <= now.time() < BLACKOUT_END


def seconds_until_allowed(now: dt.datetime | None = None) -> float:
    """Seconds until the current blackout window ends (0 when training is allowed now)."""
    now = (now or dt.datetime.now(TZ)).astimezone(TZ)
    if not in_blackout(now):
        return 0.0
    end = dt.datetime.combine(now.date(), BLACKOUT_END, TZ)
    return (end - now).total_seconds()


def seconds_until_blackout(now: dt.datetime | None = None) -> float:
    """Seconds until the next blackout window starts (inf when none remains; 0 when inside one)."""
    now = (now or dt.datetime.now(TZ)).astimezone(TZ)
    if in_blackout(now):
        return 0.0
    d = now.date()
    while d <= BLACKOUT_UNTIL:
        if _blackout_day(d):
            start = dt.datetime.combine(d, BLACKOUT_START, TZ)
            if start > now:
                return (start - now).total_seconds()
        d += dt.timedelta(days=1)
    return float("inf")


def next_resume_time(now: dt.datetime | None = None) -> dt.datetime | None:
    """End of the blackout window that is current or comes next (None when none remains).

    いまの停止枠、まだ入っていなければ次の停止枠が明ける時刻。PAUSED に書いて launcher が待つ時刻に使う。
    """
    now = (now or dt.datetime.now(TZ)).astimezone(TZ)
    until = seconds_until_blackout(now)
    if until == float("inf"):
        return None
    start = now + dt.timedelta(seconds=until)
    return start + dt.timedelta(seconds=seconds_until_allowed(start + dt.timedelta(seconds=1)) + 1)


def seconds_until_startable(margin: float, paused: str | None = None, now: dt.datetime | None = None) -> float:
    """Seconds the launcher must wait before starting the trainer (0 = start now).

    launcher が trainer を起動してよいまでの秒数。停止枠の中か、停止枠の開始まで `margin` 秒未満なら枠明けまで。
    `paused`（trainer の PAUSED ファイル）に `resume_after` があれば、その時刻までも待つ。

    Args:
        margin (float): Do not start when the next blackout begins within this many seconds.
        paused (str | None): Path of the trainer's PAUSED file, if any.
        now (datetime | None): Current time (tests).

    Returns:
        float: Seconds to wait.
    """
    import json
    import os

    now = (now or dt.datetime.now(TZ)).astimezone(TZ)
    wait = 0.0
    if in_blackout(now) or seconds_until_blackout(now) < margin:
        end = next_resume_time(now)
        wait = (end - now).total_seconds() if end is not None else 0.0
    if paused and os.path.exists(paused):
        try:
            ra = json.load(open(paused)).get("resume_after")
        except (ValueError, AttributeError):
            ra = None
        if ra:
            wait = max(wait, (dt.datetime.fromisoformat(ra) - now).total_seconds())
    return max(wait, 0.0)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["wait", "status"])
    p.add_argument("--margin", type=float, default=0.0)
    p.add_argument("--paused", default=None)
    args = p.parse_args()
    if args.cmd == "wait":
        w = seconds_until_startable(args.margin, args.paused)
        print(int(w) + (1 if w > 0 else 0))
    else:
        print(f"in_blackout={in_blackout()} until_allowed={seconds_until_allowed():.0f}s "
              f"until_blackout={seconds_until_blackout():.0f}s")


if __name__ == "__main__":
    main()
