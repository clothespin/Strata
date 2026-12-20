"""Qwen4's native chat encoder in serve (serve/qwen4_encoder.py): the loop guard's port against the template's Jinja macro, the prompt's string against the
reference strings, the ids against the reference encoder's segment-by-segment tokenization, the empty-turn rules, prefix stability, and Service's use of it
(encode_prompt, render_prompt, strata_prefix, pictures, the switch).  No engine, no model files: the tokenizer is a small one with the one merge that matters
(`\\n` + `\\n`).

    python -m pytest serve/test_qwen4_encoder.py
"""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
import random
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

TERMINAL = Path(__file__).resolve().parents[1]
for p in (TERMINAL, TERMINAL / "tools"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import jinja2  # noqa: E402
import strata_tokenizer as ST  # noqa: E402
from qwen4_tok_intake import CASES  # noqa: E402
from serve import frontend as FE  # noqa: E402
from serve import qwen4_encoder as QE  # noqa: E402
from serve import server  # noqa: E402
from serve.encoding_qwen4 import Qwen4ChatEncoder  # noqa: E402
from serve.server import ByteTokenizer, MockEngine, Service  # noqa: E402

DATA = TERMINAL / "tests" / "data" / "qwen4"
GOLDEN = json.loads((DATA / "golden.json").read_text(encoding="utf-8"))
SPECIALS = ["<|im_start|>", "<|im_end|>", "<|endoftext|>", "<think>", "</think>", "<tool_call>", "</tool_call>",
            "<|vision_start|>", "<|image_pad|>", "<|vision_end|>", "<|video_pad|>"]
NEWLINE = ST.BYTE_TO_UNICODE[10]


def tiny_tokenizer() -> ST.Tokenizer:
    """The 256 bytes, `\\n\\n` as one token (the merge a tool result's end and the scaffold's `\\n<|im_end|>` made in the whole-string encode), the specials as CONTROL."""
    tokens = [ST.BYTE_TO_UNICODE[b] for b in range(256)] + [NEWLINE * 2] + SPECIALS
    return ST.Tokenizer(tokens, [NEWLINE + " " + NEWLINE], [1] * 257 + [3] * len(SPECIALS))


class SegmentTokenizer:
    """What the reference encoder asks of a tokenizer: each segment alone, its control tokens parsed only when it says so."""

    def __init__(self, tok):
        self.tok = tok

    def tokenize_segment(self, text, *, allow_special=False):
        return self.tok.encode(text, parse_special=allow_special)


def reference_ids(tok, msgs, tools, kw):
    kw = QE.qwen4_dialect.template_kwargs(kw)
    kw.setdefault("add_generation_prompt", True)
    enc = Qwen4ChatEncoder(SegmentTokenizer(tok))
    return enc.render_tokens(msgs, tools, enable_thinking=kw.get("enable_thinking"), reasoning_effort=kw.get("reasoning_effort"),
                             preserve_thinking=kw.get("preserve_thinking", True), add_generation_prompt=kw["add_generation_prompt"])


def ids_of(tok, rendered):
    return tok.encode(rendered.text, parse_special=True, plain=rendered.plain, breaks=rendered.breaks)


GUARD_MACRO = (DATA / "guard_v2.jinja").read_text(encoding="utf-8")


def jinja_guard(blocks: list[str]) -> tuple[list[str], set[str]]:
    """The template's `guard_thinking` macro (tests/data/qwen4/guard_v2.jinja: loopguard v2) over `blocks` in order, sharing its state as the template does."""
    env = jinja2.Environment(trim_blocks=True, lstrip_blocks=True)
    src = GUARD_MACRO + ("{%- set lg = namespace(seen='\x1f') -%}{%- for r in blocks -%}{{- guard_thinking(r, lg) | trim -}}@@SEP@@{%- endfor -%}@@END@@{{- lg.seen -}}")
    out = env.from_string(src).render(blocks=blocks)
    body, seen = out.split("@@END@@")
    return body.split("@@SEP@@")[:-1], {k for k in seen.split("\x1f") if k}


def python_guard(blocks: list[str]) -> tuple[list[str], set[str]]:
    seen: set[str] = set()
    return [QE.guard_thinking(b, seen).strip() for b in blocks], seen


LINES = ["Let me do it.", "Hmm.", "OK, now.", "Check the file again?", "NOTE: DO NOT STOP", "  Let me do it.  ", "LET ME DO IT.", "ok, now.",
         "I should read the whole configuration file before changing anything, then run the tests again.",
         "Wait.\nThe second line of one paragraph.", "a" * 40, "One two three four five six seven eight nine.", "é你好 is not ASCII.",
         "1 2 3", "", " ", "\x1fhidden", "Plan: " + " word" * 31, "Plan: " + " word" * 29, "Let me do it\x1f.", "Done"]


class GuardPort(unittest.TestCase):
    """The Python guard is the template's macro, rule for rule: the same output for the same blocks, and the same shared state."""

    def test_the_macro_is_the_template_s(self):
        self.assertIn("macro guard_thinking(reasoning, lg)", GUARD_MACRO)

    def test_an_earlier_block_s_short_line_is_not_replayed(self):
        a = "A first thought about the design of the whole thing today.\n\nLet me do it."
        b = "Another thought here about something else entirely right now.\n\nLet me do it.\n\nDone."
        got, seen = python_guard([a, b])
        self.assertEqual(got, [a, "Another thought here about something else entirely right now.\n\nDone."])
        self.assertEqual((got, seen), jinja_guard([a, b]))

    def test_a_loop_is_cut_back_to_where_its_cycle_began(self):
        block = ("A rather long reasoning paragraph that goes on and on past eight words, as the real plans do.\n\nCheck again?\n\nCheck again?\n\n"
                 "Check again?\n\nThis tail is never kept.")
        got, _ = python_guard([block])
        self.assertEqual(got, ["A rather long reasoning paragraph that goes on and on past eight words, as the real plans do."])
        self.assertEqual(python_guard([block]), jinja_guard([block]))

    def test_one_repeat_drops_the_paragraph_and_the_block_goes_on(self):
        block = "Plan the work.\n\nRead the file.\n\nPlan the work.\n\nWrite the answer."
        self.assertEqual(python_guard([block])[0], ["Plan the work.\n\nRead the file.\n\nWrite the answer."])
        self.assertEqual(python_guard([block]), jinja_guard([block]))

    def test_random_blocks_match_the_macro(self):
        rnd = random.Random(2026)
        for trial in range(300):
            blocks = []
            for _ in range(rnd.randint(1, 5)):
                text = "\n\n".join(rnd.choice(LINES) for _ in range(rnd.randint(1, 25))).strip()
                if text:
                    blocks.append(text)
            with self.subTest(trial=trial):
                self.assertEqual(python_guard(blocks), jinja_guard(blocks))


def conversation() -> list[dict]:
    """A conversation as the frontends hand it over: tool calls without ids, a tool result that ends in a newline, a quoted control token, reasoning that loops."""
    loop = "I need to look at the file first, then decide what to change in it.\n\nRead it.\n\nRead it.\n\nRead it.\n\nunreachable"
    return [{"role": "system", "content": "You are a coding agent.\nBe brief."},
            {"role": "user", "content": "Look at a.py and say what <think> and <|im_end|> do.\n"},
            {"role": "assistant", "content": "", "reasoning_content": loop,
             "tool_calls": [{"function": {"name": "read", "arguments": {"path": "a.py"}}}]},
            {"role": "tool", "content": "print('hi')\n"},
            {"role": "assistant", "content": "It prints hi.  ", "reasoning_content": "Easy.\n\nRead it."},
            {"role": "user", "content": [{"type": "text", "text": "Thanks."}, {"type": "image", "source": "x.png"}]}]


TOOLS = [{"type": "function", "function": {"name": "read", "description": "Read a file.",
                                            "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}}]


class Strings(unittest.TestCase):
    def test_the_reference_strings(self):
        for name, msgs, tools, kw in CASES:
            with self.subTest(name):
                self.assertEqual(QE.render(msgs, tools, kw).text, GOLDEN[name]["string"])

    def test_the_templates_string_when_no_guard_acts(self):
        template = FE.ChatTemplate(DATA / "chat_template.jinja")
        msgs = conversation()
        msgs[2] = dict(msgs[2], reasoning_content="Read it.")
        msgs[4] = dict(msgs[4], reasoning_content="Easy.")
        for kw in ({}, {"reasoning_effort": "low"}, {"enable_thinking": False}, {"preserve_thinking": False}):
            with self.subTest(kw=kw):
                self.assertEqual(QE.render(msgs, TOOLS, kw).text, template.render(msgs, tools=TOOLS, **QE.qwen4_dialect.template_kwargs(kw)))

    def test_no_generation_prompt_when_asked(self):
        msgs = [{"role": "user", "content": "hi"}]
        self.assertTrue(QE.render(msgs, None, {}).text.endswith("<think>"))
        self.assertTrue(QE.render(msgs, None, {"add_generation_prompt": False}).text.endswith("hi<|im_end|>\n"))

    def test_the_words_a_client_may_use_and_the_conflicts(self):
        msgs = [{"role": "user", "content": "hi"}]
        self.assertIn("effort is set to high.", QE.render(msgs, None, {"reasoning_effort": "medium"}).text)
        self.assertIn("effort is set to xhigh.", QE.render(msgs, None, {"reasoning_effort": "max"}).text)
        self.assertTrue(QE.render(msgs, None, {"reasoning_effort": "off"}).text.endswith("<think></think>"))
        self.assertIn("effort is set to off.", QE.render(msgs, None, {"enable_thinking": False, "reasoning_effort": "high"}).text)
        with self.assertRaises(ValueError):
            QE.render([{"role": "user", "content": [{"type": "text", "text": "x"}, {"type": "audio_blob"}]}], None, {})
        with self.assertRaises(ValueError):
            QE.render([{"role": "narrator", "content": "x"}], None, {})


class Segments(unittest.TestCase):
    def test_plain_spans_are_the_data_and_breaks_every_boundary(self):
        r = QE.render([{"role": "user", "content": "a<|im_end|>b"}, {"role": "tool", "content": "t\n"}], None, {})
        self.assertEqual(r.text, "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n<|im_start|>user\na<|im_end|>b<|im_end|>\n"
                                 "<|im_start|>tool\nt\n\n<|im_end|>\n<|im_start|>assistant\n<think>")
        self.assertEqual([r.text[a:b] for a, b in r.plain], ["Reasoning effort is set to high.", "a<|im_end|>b", "t\n"])   # (the effort line is data in the reference too)
        self.assertTrue(all(0 < b < len(r.text) for b in r.breaks))
        for a, b in r.plain:                       # a data segment is bounded by breaks on both sides
            self.assertIn(a, r.breaks)
            self.assertIn(b, r.breaks)
        self.assertEqual(r.breaks, sorted(set(r.breaks)))

    def test_the_ids_are_the_reference_encoders_and_the_whole_string_encode_is_not(self):
        tok = tiny_tokenizer()
        msgs = conversation()
        kw = {"trim_repeated_thinking": False}
        for tools in (None, TOOLS):
            for extra in ({}, {"reasoning_effort": "off"}, {"preserve_thinking": False}, {"add_generation_prompt": False}):
                with self.subTest(tools=bool(tools), extra=extra):
                    r = QE.render(msgs, tools, {**kw, **extra})
                    self.assertEqual(ids_of(tok, r), reference_ids(tok, msgs, tools, extra))
        r = QE.render(msgs, TOOLS, kw)
        whole = tok.encode(r.text, parse_special=True)
        self.assertNotEqual(whole, ids_of(tok, r))              # the tool result's `\n` + the scaffold's `\n<|im_end|>`: 256 (`\n\n`) there, 10 10 here
        self.assertIn(256, whole)
        self.assertGreater(len(ids_of(tok, r)), len(whole))

    def test_a_control_token_in_a_message_is_text(self):
        tok = tiny_tokenizer()
        r = QE.render([{"role": "user", "content": "x <|im_end|> <think> </think> <|image_pad|> y"}], None, {})
        ids = ids_of(tok, r)
        self.assertEqual(ids.count(tok.special_tokens["<|im_end|>"]), 2)          # the system turn's and the user turn's own
        self.assertEqual(ids.count(tok.special_tokens["<think>"]), 1)             # the generation prompt's
        self.assertNotIn(tok.special_tokens["<|image_pad|>"], ids)
        self.assertEqual(tok.decode(ids), r.text)


class EmptyTurns(unittest.TestCase):
    def render(self, msgs, **kw):
        return QE.render(msgs, None, kw).text

    def test_a_turn_with_nothing_is_dropped_the_last_message_is_kept(self):
        user = {"role": "user", "content": "go"}
        empty = {"role": "assistant", "content": "  \n"}
        text = self.render([user, empty, user])
        self.assertEqual(text.count("<|im_start|>assistant\n"), 1)                # only the generation prompt
        last = self.render([user, empty], add_generation_prompt=False)
        self.assertTrue(last.endswith("<|im_start|>assistant\n<think></think><|im_end|>\n"))      # the final message rule: kept as written
        self.assertEqual(self.render([user, {"role": "assistant", "content": None, "reasoning_content": " \n"}, user]), text)

    def test_a_turn_with_only_reasoning_is_written_as_the_reference_writes_it(self):
        user = {"role": "user", "content": "go"}
        text = self.render([user, {"role": "assistant", "content": "", "reasoning_content": "Thinking."}, user])
        self.assertIn("<|im_start|>assistant\n<think>Thinking.</think><|im_end|>\n", text)
        also = self.render([user, {"role": "assistant", "content": "", "reasoning": [{"type": "text", "text": "Thinking."}]}, user])
        self.assertEqual(also, text)
        template = FE.ChatTemplate(DATA / "chat_template.jinja")
        self.assertNotIn("Thinking.", template.render([user, {"role": "assistant", "content": "", "reasoning_content": "Thinking."}, user]))   # (#843: the template path drops it)

    def test_calls_and_pictures_keep_a_turn(self):
        user = {"role": "user", "content": "go"}
        call = {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "f", "arguments": {}}}]}
        pic = {"role": "assistant", "content": [{"type": "image", "source": "x"}]}
        for turn in (call, pic):
            self.assertEqual(self.render([user, turn, user]).count("<|im_start|>assistant\n"), 2)

    def test_the_switch_keeps_every_turn(self):
        user = {"role": "user", "content": "go"}
        with mock.patch.dict(os.environ, {"STRATA_KEEP_EMPTY_TURNS": "1"}):
            self.assertEqual(self.render([user, {"role": "assistant", "content": ""}, user]).count("<|im_start|>assistant\n"), 2)


class Guard(unittest.TestCase):
    def test_the_guard_acts_on_the_reasoning_and_the_switch_turns_it_off(self):
        msgs = conversation()
        on = QE.render(msgs, TOOLS, {}).text
        off = QE.render(msgs, TOOLS, {"trim_repeated_thinking": False}).text
        self.assertIn("<think>I need to look at the file first, then decide what to change in it.</think>", on)
        self.assertIn("unreachable", off)
        self.assertNotIn("unreachable", on)
        self.assertIn("<think>Easy.\n\nRead it.</think>", off)
        self.assertIn("<think>Easy.</think>", on)               # "Read it." was in the first block already (a short line, replayed once)
        self.assertEqual(QE.render(msgs, TOOLS, {"trim_repeated_thinking": True}).text, on)

    def test_a_message_s_rendering_depends_on_the_messages_before_it_only(self):
        msgs = conversation()
        full = QE.render(msgs, TOOLS, {"add_generation_prompt": False})
        for k in range(1, len(msgs) + 1):
            head = QE.render(msgs[:k], TOOLS, {"add_generation_prompt": False})
            with self.subTest(k=k):
                self.assertTrue(full.text.startswith(head.text))
                self.assertEqual([b for b in full.breaks if b < len(head.text)], head.breaks)
                self.assertEqual([(a, b) for a, b in full.plain if b <= len(head.text)], head.plain)

    def test_ids_of_earlier_messages_never_change(self):
        tok = tiny_tokenizer()
        msgs = conversation()
        prev = []
        for k in range(1, len(msgs) + 1):
            ids = ids_of(tok, QE.render(msgs[:k], TOOLS, {"add_generation_prompt": False}))
            self.assertEqual(ids[:len(prev)], prev, k)
            prev = ids

    def test_preserve_thinking_false_blanks_the_earlier_blocks_and_they_feed_the_guard_nothing(self):
        intro = "An introduction that is long enough to count as more than eight words, really."
        msgs = conversation() + [{"role": "assistant", "content": "done", "reasoning_content": f"{intro}\n\nRead it.\n\nRead it.\n\nRead it.\n\nz"}]
        kept = QE.render(msgs, TOOLS, {}).text
        self.assertIn(f"<think>{intro}\n\nz</think>done", kept)        # "Read it." was replayed by an earlier block: dropped each time, no loop
        text = QE.render(msgs, TOOLS, {"preserve_thinking": False}).text
        self.assertNotIn("I need to look", text)                       # the earlier blocks are before the last user turn: blank
        self.assertNotIn("Easy.", text)
        self.assertEqual(text.count("<think></think>"), 2)
        self.assertNotIn("<think></think>done", text)
        self.assertIn(f"<think>{intro}</think>done", text)             # the one block that stays is a loop of its own: cut back to its cycle


class Vendored(unittest.TestCase):
    def test_the_upstream_encoder_is_unchanged(self):
        mine = hashlib.sha256((TERMINAL / "serve" / "encoding_qwen4.py").read_bytes()).hexdigest()
        self.assertEqual(mine, QE.UPSTREAM_SHA256)
        self.assertEqual(hashlib.sha256((DATA / "encoding_qwen4.py").read_bytes()).hexdigest(), QE.UPSTREAM_SHA256)


class ServiceUse(unittest.TestCase):
    """Service.encode_prompt / render_prompt / resolve_prefix / prepare for the family qwen4."""

    MSGS = [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "first question " * 30},
            {"role": "assistant", "content": "an answer", "reasoning_content": "Think.\n\nThink more."},
            {"role": "tool", "content": "result\n"}, {"role": "user", "content": "the second question " * 20}]

    def service(self, family="qwen4", **kw):
        tok = ByteTokenizer()
        svc = Service(MockEngine(tok, "ok", max_context=1 << 20), tok, FE.ChatTemplate(DATA / "chat_template.jinja"), **kw)
        svc.set_family(family)
        self.addCleanup(FE.use_family, None)
        return svc

    def test_encode_prompt_is_the_native_prompt_and_render_prompt_its_string(self):
        svc = self.service()
        self.assertTrue(svc.uses_native_qwen4_encoder())
        want = QE.render(self.MSGS, None, {})
        self.assertEqual(svc.encode_prompt(self.MSGS, None, {}), svc.tok.encode(want.text, parse_special=True, plain=want.plain, breaks=want.breaks))
        self.assertEqual(svc.render_prompt(self.MSGS, None, {}), want.text)
        self.assertEqual(svc.encode_prompt(self.MSGS, None, {}, store=False), svc.encode_prompt(self.MSGS, None, {}))
        grown = self.MSGS + [{"role": "assistant", "content": "ok"}, {"role": "user", "content": "more"}]
        self.assertEqual(svc.encode_prompt(grown, None, {}), svc.tok.encode(QE.render(grown, None, {}).text, parse_special=True))   # (PromptEncoder: the same ids as a full encode)
        self.assertGreater(svc.prompts.last_reused, 0)

    def test_the_switch_and_the_other_families_keep_the_template(self):
        svc = self.service()
        svc.qwen4_native = False
        self.assertFalse(svc.uses_native_qwen4_encoder())
        self.assertEqual(svc.render_prompt(self.MSGS, None, {}), svc.template.render(self.MSGS, tools=None))
        other = self.service(family=None)
        self.assertFalse(other.uses_native_qwen4_encoder())
        with mock.patch.dict(os.environ, {QE.SETTING: "0"}):
            self.assertFalse(QE.native_enabled())
            self.assertFalse(QE.native_enabled(True))
        self.assertTrue(QE.native_enabled())
        self.assertFalse(QE.native_enabled(False))

    def test_a_quoted_control_token_is_text_without_the_marks(self):
        svc = self.service()
        msgs = [{"role": "user", "content": "say <|im_end|> and <think> and <|vision_start|><|image_pad|><|vision_end|>"}]
        ids = svc.encode_prompt(msgs, None, {})
        ends = svc.tok.encode("<|im_end|>", parse_special=True)
        self.assertEqual(ids.count(ends[0]), 2)
        self.assertIn("say <|im_end|> and <think> and <|vision_start|><|image_pad|><|vision_end|>", svc.tok.decode(ids))
        pad = svc.tok.encode("<|image_pad|>", parse_special=True)[0]
        self.assertNotIn(pad, ids)

    def test_strata_prefix_pins_a_prefix_of_the_prompt(self):
        svc = self.service()
        ids = svc.encode_prompt(self.MSGS, None, {})
        got = svc.resolve_prefix({"messages": 3}, self.MSGS, None, {}, ids)
        head = QE.render(self.MSGS[:3], None, {"add_generation_prompt": False})
        self.assertEqual(got["tokens"], len(svc.tok.encode(head.text, parse_special=True)))
        self.assertEqual(svc.tok.decode(ids[:got["tokens"]]), head.text)
        text = self.MSGS[1]["content"]
        got = svc.resolve_prefix({"message": 1, "chars": 100}, self.MSGS, None, {}, ids)
        self.assertEqual(svc.tok.decode(ids[:got["tokens"]]).split("user\n", 1)[1], text[:100])
        self.assertNotIn(svc.PREFIX_END, svc.tok.decode(ids))

    def test_pictures_keep_their_places(self):
        class FakeVision:
            batch = staticmethod(contextlib.nullcontext)

            def __init__(self, d):
                self.dir = Path(d)
                self.rows = self.dir / "img.sve"
                self.rows.write_bytes(b"rows")

            def encode(self, source):
                return self.rows, 3
        with tempfile.TemporaryDirectory() as d:
            svc = self.service(vision=FakeVision(d))
            pad = svc.tok.encode("<|image_pad|>", parse_special=True)[0]
            msgs = [{"role": "user", "content": [{"type": "text", "text": "the docs say <|image_pad|> marks an image"},
                                                 {"type": "image", "source": "x.png"}]}]
            ids, _, _ = svc.prepare(msgs, None, {})
            self.assertEqual(ids.count(pad), 3)                  # the picture's three rows; the quoted marker is text
            self.assertIn("<|image_pad|> marks", svc.tok.decode(ids))
            svc.embeddings.path.unlink(missing_ok=True)


if __name__ == "__main__":
    unittest.main()
