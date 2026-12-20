"""strata:busy_seconds_total: wall time with at least one request in flight, accrued live (Service._busy_tick_locked).

    python -m unittest serve.test_busy_seconds -v

With it a dashboard gets the totals per busy second and the replies decoding at once without sampling the in-flight
gauge: tokens / busy seconds is the throughput while working, decode seconds / busy seconds the mean number of replies
decoding together, and their ratio the speed of one reply."""
from __future__ import annotations

import sys
import threading
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve.server import Service  # noqa: E402


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


def service(clock):
    s = object.__new__(Service)               # _busy_tick_locked reads only these
    s.status, s.live_reqs = {"busy": False}, {}
    s.totals = {"busy_s": 0.0}
    s.status_lock = threading.Lock()
    with mock.patch("serve.server.time.monotonic", clock):
        s._busy_at, s._busy_was = clock(), False
    return s


class BusySeconds(unittest.TestCase):
    def test_idle_time_is_not_counted(self):
        c = Clock()
        s = service(c)
        with mock.patch("serve.server.time.monotonic", c):
            c.t += 30
            s._busy_tick_locked()
        self.assertEqual(s.totals["busy_s"], 0.0)

    def test_one_request_alone(self):
        c = Clock()
        s = service(c)
        with mock.patch("serve.server.time.monotonic", c):
            c.t += 5                                    # idle
            s.status["busy"] = True; s._busy_tick_locked()
            c.t += 12                                   # the request runs
            s._busy_tick_locked()                       # a scrape mid-request: the counter grows live
            self.assertAlmostEqual(s.totals["busy_s"], 12.0)
            c.t += 3
            s.status["busy"] = False; s._busy_tick_locked()
            c.t += 40                                   # idle again
            s._busy_tick_locked()
        self.assertAlmostEqual(s.totals["busy_s"], 15.0)

    def test_overlapping_requests_count_wall_time_once(self):
        c = Clock()
        s = service(c)
        with mock.patch("serve.server.time.monotonic", c):
            s.live_reqs[1] = ({}, None); s._busy_tick_locked()     # A starts
            c.t += 4
            s.live_reqs[2] = ({}, None); s._busy_tick_locked()     # B joins
            c.t += 6
            del s.live_reqs[1]; s._busy_tick_locked()              # A ends, B goes on
            c.t += 5
            del s.live_reqs[2]; s._busy_tick_locked()              # B ends
            c.t += 20
            s._busy_tick_locked()
        self.assertAlmostEqual(s.totals["busy_s"], 15.0)           # 4 + 6 + 5, not 4 + 2 x 6 + 5


if __name__ == "__main__":
    unittest.main()
