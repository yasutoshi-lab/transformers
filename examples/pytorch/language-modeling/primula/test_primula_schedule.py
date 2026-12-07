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
"""Tests of the blackout schedule (primula_schedule.py)."""

import datetime as dt
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import primula_schedule as ps  # noqa: E402


def T(s):
    return dt.datetime.fromisoformat(s).replace(tzinfo=ps.TZ)


def test_weekday_window(monkeypatch):
    monkeypatch.delenv("PRIMULA_EXTRA_BLACKOUT", raising=False)
    assert ps.in_blackout(T("2026-12-07T10:00"))  # Monday
    assert ps.seconds_until_allowed(T("2026-12-07T10:00")) == 7.5 * 3600
    assert not ps.in_blackout(T("2026-12-07T17:30"))
    assert ps.seconds_until_blackout(T("2026-12-07T18:00")) == 14.5 * 3600
    assert not ps.in_blackout(T("2026-12-12T10:00"))  # Saturday


def test_weekend_and_holidays(monkeypatch):
    monkeypatch.delenv("PRIMULA_EXTRA_BLACKOUT", raising=False)
    # Friday evening -> next window is Monday 8:30
    assert ps.seconds_until_blackout(T("2026-12-11T18:00")) == (2 * 24 + 14.5) * 3600
    assert ps.next_resume_time(T("2026-12-11T18:00")) == T("2026-12-14T17:30")
    assert not ps.in_blackout(T("2027-01-01T10:00"))  # New Year's Day
    assert not ps.in_blackout(T("2027-01-11T10:00"))  # Coming of Age Day
    assert ps.in_blackout(T("2027-01-15T10:00"))
    assert not ps.in_blackout(T("2027-01-18T10:00"))  # after the period
    assert ps.seconds_until_blackout(T("2027-01-15T18:00")) == float("inf")
    assert ps.next_resume_time(T("2027-01-15T18:00")) is None


def test_extra_window(monkeypatch):
    monkeypatch.setenv("PRIMULA_EXTRA_BLACKOUT", "2026-12-07T19:00/2026-12-07T19:05")
    now = T("2026-12-07T18:58")
    assert ps.seconds_until_blackout(now) == 120
    assert ps.in_blackout(T("2026-12-07T19:01"))
    assert ps.seconds_until_allowed(T("2026-12-07T19:01")) == 240
    assert ps.next_resume_time(now) == T("2026-12-07T19:05")
    # the launcher waits through the window when started inside the margin
    assert 360 < ps.seconds_until_startable(600, None, now) < 430


def test_paused_resume_after(tmp_path, monkeypatch):
    monkeypatch.delenv("PRIMULA_EXTRA_BLACKOUT", raising=False)
    f = tmp_path / "PAUSED"
    f.write_text(json.dumps({"resume_after": T("2026-12-12T09:00").isoformat()}))
    assert ps.seconds_until_startable(600, str(f), T("2026-12-12T08:00")) == 3600
    f.write_text("broken")
    assert ps.seconds_until_startable(600, str(f), T("2026-12-12T08:00")) == 0
