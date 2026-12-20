"""--slot-context: batch slots of different sizes (INFO slot_context=A,B,..).

    python -m unittest serve.test_slot_context -v

The server offers a request only the slots its prompt (and SLOT_FIT_HEADROOM of its reply) fits, the smallest of those
first, so the large slot stays free for the conversations only it can hold; a reply that fills a smaller slot (BDONE
"grow") goes on in a larger one, or on the solo path, and the client gets the whole reply.  Without the INFO key nothing
changes: every slot fits every request, as before."""
from __future__ import annotations

import re
import sys
import threading
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve.server import StrataEngine  # noqa: E402
from serve.test_parallel import FakeEngineCase  # noqa: E402


def engine(ctx, batch=None):
    e = object.__new__(StrataEngine)          # pick_slot reads only the slot tables
    batch = batch or len(ctx or [0, 0, 0])
    e.batch = batch
    e.slot_order = list(range(batch))
    e.slot_busy = [False] * batch
    e.slot_held = [[] for _ in range(batch)]
    e.slot_used = [0.0] * batch
    e.slot_gs = 0
    e.slot_groups = 1
    e.slot_group = [0] * batch
    e.slot_ctx = ctx
    return e


K = 1024


class SlotContextInfo(unittest.TestCase):
    def parse(self, raw, batch):
        e = object.__new__(StrataEngine)
        e.info = {"slot_context": raw} if raw is not None else {}
        with mock.patch("builtins.print"):
            return e._slot_context_info(batch)

    def test_info_line(self):
        self.assertEqual(self.parse("524288,262144,262144", 3), [524288, 262144, 262144])
        self.assertIsNone(self.parse(None, 3))                    # no --slot-context: sizes are never looked at
        self.assertIsNone(self.parse("524288,262144", 3))         # not one a slot (fewer slots fitted): ignored
        self.assertIsNone(self.parse("524288,x,1", 3))
        self.assertIsNone(self.parse("524288", 0))
        self.assertEqual(self.parse(524288, 1), [524288])         # (_update_info makes a lone number an int)


class PickBySize(unittest.TestCase):
    CTX = [512 * K, 256 * K, 256 * K]

    def test_without_sizes_nothing_changes(self):
        e = engine(None)
        self.assertTrue(e.slot_fits(0, 10 ** 9))
        self.assertEqual(e.pick_slot([1] * 300 * K, left=4096), 0)

    def test_a_long_conversation_takes_the_large_slot(self):
        e = engine(self.CTX)
        self.assertEqual(e.pick_slot([1] * 300 * K, left=4096), 0)
        e.slot_busy[0] = True
        self.assertIsNone(e.pick_slot([1] * 300 * K, left=4096))  # it waits for the large one; a small one would end it

    def test_a_short_conversation_takes_a_small_slot_first(self):
        e = engine(self.CTX)
        self.assertIn(e.pick_slot([1] * 50 * K, left=4096), (1, 2))
        e.slot_held = [[], [7], [8]]                               # even over an empty large slot
        e.slot_used = [0.0, 5.0, 3.0]
        self.assertEqual(e.pick_slot([1] * 50 * K, left=4096), 2)

    def test_the_headroom_counts_only_what_the_reply_may_use(self):
        e = engine(self.CTX)
        near = 256 * K - 8 - 100
        self.assertTrue(e.slot_fits(1, near, left=100))
        self.assertFalse(e.slot_fits(1, near, left=101))
        self.assertFalse(e.slot_fits(1, near, left=None))         # (None: the whole headroom)
        with mock.patch.object(StrataEngine, "SLOT_FIT_HEADROOM", 0):
            self.assertTrue(e.slot_fits(1, near, left=10 ** 6))

    def test_a_held_conversation_that_outgrew_its_slot_is_not_sent_back_there(self):
        e = engine(self.CTX)
        held = [3] * (250 * K)
        e.slot_held[1] = held
        prompt = held + [4] * (10 * K)
        self.assertEqual(e.pick_slot(prompt, left=4096), 0)
        e.slot_held[1] = held[:100 * K]
        self.assertEqual(e.pick_slot(held[:100 * K] + [5], left=4096), 1)   # one that still fits keeps its slot

    def test_a_prompt_too_long_for_every_slot_asks_only_for_the_largest(self):
        e = engine(self.CTX)
        self.assertEqual(e.pick_slot([1] * 600 * K, left=4096), 0)
        e.slot_busy[0] = True
        self.assertIsNone(e.pick_slot([1] * 600 * K, left=4096))


class GrowsIntoALargerSlot(FakeEngineCase):
    """The real server over the fake engine: two long replies at once, one slot too small for a whole reply."""

    LONG = "ok, " + "la " * 15 + "done."

    def prompt_len(self, text):
        self.start(2)
        try:
            self.chat(text, max_tokens=200)
            m = re.search(r"^GEN None (\d+)", self.log.read_text(), re.M)
            return int(m.group(1))
        finally:
            self.tearDown()
            self.httpd = self.engine = self.tmp = None

    def test_the_reply_is_whole_and_moved_on(self):
        texts = ["first LONGREPLY", "other LONGREPLY"]
        p = max(self.prompt_len(t) for t in texts)
        # slot 1 holds a prompt and a few tokens only; slot 0 everything (READY's 4096)
        with mock.patch.object(StrataEngine, "SLOT_FIT_HEADROOM", 0):
            self.start(2, more=["--slot-context", f"4096,{p + 30}"])
            self.assertEqual(self.engine.slot_ctx, [4096, p + 30])
            got = [None, None]

            def run(i):
                got[i] = self.chat(texts[i], max_tokens=200)["choices"][0]["message"]["content"]
            for _ in range(4):                                   # a few rounds: the concurrency decides who gets which slot
                ts = [threading.Thread(target=run, args=(i,)) for i in range(2)]
                for t in ts:
                    t.start()
                for t in ts:
                    t.join(60)
                self.assertEqual(got, [self.LONG, self.LONG])
        log = self.log.read_text()
        self.assertIn("GROW 1", log, log)                        # the small slot filled at least once ...
        self.assertNotIn("TOOBIG", log)                           # ... and the server never sent a prompt it could not hold


if __name__ == "__main__":
    unittest.main()
