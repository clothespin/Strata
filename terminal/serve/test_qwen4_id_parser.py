"""Qwen4's output parser reads its delimiters by token id (serve/frontend.py Qwen4OutputParser), the way Qwen's reference `parse_assistant_response_ids` does.

The control tokens `</think>` 248069, `<tool_call>` 248058 and `</tool_call>` 248059 are the boundaries; text that spells a tag (the model writing ABOUT it) is
reasoning or answer text, never a delimiter, and no quote heuristic is asked about a control token.

- parser tests run on the pack's real tokenizer (set STRATA_QWEN4_TOKENIZER to its tokenizer directory; skipped when it is not on this computer)
- the server tests run serve/server.py on tools/q4s_mock_engine.py with the small tokenizer of test_qwen4_serve_e2e.py (no pack needed)

    python -m pytest serve/test_qwen4_id_parser.py
"""
from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.request
from pathlib import Path

TERMINAL = Path(__file__).resolve().parents[1]
for p in (TERMINAL, TERMINAL / "tools"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import strata_tokenizer
from serve import qwen4_dialect as D
from serve.frontend import OutputParser, Qwen4OutputParser
from serve.server_parts.base import REASONING_CLOSE
from serve.server_parts.core import Detokenizer

PACK = Path(os.environ.get("STRATA_QWEN4_TOKENIZER", "/srv/strata-data/packs/qwen4-35b-a3b-radixark-nvfp4/tokenizer"))
THINK_END, CALL_START, CALL_END, IM_END = 248069, 248058, 248059, 248046

TOOLS = [{"name": "x", "parameters": {"type": "object", "properties": {"a": {"type": "string"}}}}]
CALL_BODY = "<function=x>\n<parameter=a>\n1\n</parameter>\n</function>\n"


def load_pack_tokenizer():
    vocab = json.loads((PACK / "vocab.json").read_text(encoding="utf-8"))
    tokens = [None] * len(vocab)
    for t, i in vocab.items():
        tokens[i] = t
    merges = (PACK / "merges.txt").read_text(encoding="utf-8").split("\n")
    types = json.loads((PACK / "token_type.json").read_text())
    cfg = json.loads((PACK / "tokenizer.json").read_text(encoding="utf-8"))
    return strata_tokenizer.Tokenizer(tokens, merges, types, cfg.get("pre") or "qwen35", cfg.get("special_ids") or None, normalizer=cfg.get("normalizer"))


def collect(events):
    out = {"reasoning": "", "content": "", "calls": []}
    for ev in events:
        if ev.kind in ("reasoning", "content"):
            out[ev.kind] += ev.text
        elif ev.kind == "tool_call":
            out["calls"].append(ev.call)
    return out


@unittest.skipUnless((PACK / "vocab.json").exists(), "the Qwen4 pack's tokenizer is not here (STRATA_QWEN4_TOKENIZER)")
class ByTokenId(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = load_pack_tokenizer()
        cls.delimiters = D.delimiter_ids(cls.tok)

    def parse(self, parts, thinking=True, tools=None, reason=None, recover=True):
        """The tokens of `parts` (a str is encoded as plain text, an int is that token) fed one at a time the way the server feeds them."""
        parser = Qwen4OutputParser(thinking=thinking, tools=tools, stream_tools=True, recover=recover)
        detok, events = Detokenizer(self.tok), []
        for part in parts:
            for t in ([part] if isinstance(part, int) else self.tok.encode(part)):
                events += parser.feed_token(detok.push(t), is_special=t in self.delimiters)
        events += parser.finish(reason)
        return collect(events), parser

    def test_the_delimiters_are_the_control_tokens(self):
        self.assertEqual(self.delimiters, {THINK_END, CALL_START, CALL_END})
        self.assertEqual(self.tok.encode("</think>", parse_special=True), [THINK_END])
        self.assertNotIn(THINK_END, self.tok.encode("</think>"))            # spelled as text it is `</` `think` `>`

    def test_spelled_tags_in_the_reasoning_stay_reasoning_until_the_real_token(self):
        got, _ = self.parse(["the format ends with </think> and a call is <tool_call> ... </tool_call>, I will not write them. ", THINK_END, "The answer."], tools=TOOLS)
        self.assertEqual(got["reasoning"], "the format ends with </think> and a call is <tool_call> ... </tool_call>, I will not write them. ")
        self.assertEqual(got["content"], "The answer.")
        self.assertEqual(got["calls"], [])

    def test_a_spelled_tag_at_the_start_of_a_line_and_after_a_space_stays_reasoning(self):
        got, _ = self.parse(["first\n</think>\nsecond <", "think", ">", " third ", THINK_END, "ok"])
        self.assertEqual(got["reasoning"], "first\n</think>\nsecond <think> third ")
        self.assertEqual(got["content"], "ok")

    def test_the_real_token_after_a_quote_or_backtick_ends_the_thinking(self):
        # the text heuristic took this for a quoted tag
        for quote in ("`", '"', "'"):
            with self.subTest(quote=quote):
                got, _ = self.parse(["the model's " + quote, THINK_END, "Good pivot"])
                self.assertEqual(got["reasoning"], "the model's " + quote)
                self.assertEqual(got["content"], "Good pivot")
        old = OutputParser(thinking=True)
        text = "the model's `</think>Good pivot"
        self.assertEqual(collect(old.feed(text) + old.finish())["content"], "")      # the heuristic's answer for the same text: all reasoning

    def test_a_real_token_as_the_very_first_token_means_empty_reasoning(self):
        got, _ = self.parse([THINK_END, "Hello there"])
        self.assertEqual(got["reasoning"], "")
        self.assertEqual(got["content"], "Hello there")

    def test_a_real_token_right_before_the_stop_ends_the_thinking(self):
        got, parser = self.parse(["short", THINK_END])
        self.assertEqual((got["reasoning"], got["content"], parser.state), ("short", "", "content"))

    def test_spelled_call_tags_in_the_answer_are_content(self):
        # (recover off: with it on, a bare `<function=` at the start of a line is a call whatever came before it, as it was)
        got, _ = self.parse([THINK_END, "Write <tool_call>\n" + CALL_BODY + "</tool_call> to call a tool."], tools=TOOLS, recover=False)
        self.assertEqual(got["content"], "Write <tool_call>\n" + CALL_BODY + "</tool_call> to call a tool.")
        self.assertEqual(got["calls"], [])
        got, _ = self.parse([THINK_END, "Write <tool_call> and then ", "<function=x> or </tool_call>."], tools=TOOLS)
        self.assertEqual(got["content"], "Write <tool_call> and then <function=x> or </tool_call>.")
        self.assertEqual(got["calls"], [])

    def test_real_call_tokens_make_one_call(self):
        got, _ = self.parse([THINK_END, "Calling.\n", CALL_START, "\n" + CALL_BODY, CALL_END], tools=TOOLS)
        self.assertEqual(got["content"], "Calling.")
        self.assertEqual([(c.name, c.arguments) for c in got["calls"]], [("x", {"a": "1"})])

    def test_a_real_call_inside_code_is_still_a_call(self):
        got, _ = self.parse([THINK_END, "```\n", CALL_START, "\n" + CALL_BODY, CALL_END], tools=TOOLS)
        self.assertEqual([c.name for c in got["calls"]], ["x"])

    def test_a_spelled_closing_tag_inside_a_value_does_not_end_the_call(self):
        body = "<function=x>\n<parameter=a>\nsee </tool_call> and </think> here\n</parameter>\n</function>\n"
        got, _ = self.parse([THINK_END, CALL_START, "\n" + body, CALL_END, "after"], tools=TOOLS)
        self.assertEqual([c.arguments for c in got["calls"]], [{"a": "see </tool_call> and </think> here"}])
        self.assertEqual(got["content"], "after")

    def test_the_streamed_arguments_carry_the_spelled_tag_as_text(self):
        parser = Qwen4OutputParser(thinking=False, tools=TOOLS, stream_tools=True)
        detok, events = Detokenizer(self.tok), parser.feed_token("", is_special=False)
        body = "<function=x>\n<parameter=a>\nclose </tool_call> now\n</parameter>\n</function>\n"
        for t in [CALL_START, *self.tok.encode("\n" + body), CALL_END]:
            events += parser.feed_token(detok.push(t), is_special=t in self.delimiters)
        events += parser.finish()
        streamed = "".join(ev.text for ev in events if ev.kind == "tool_args")
        self.assertEqual(json.loads(streamed), {"a": "close </tool_call> now"})

    def test_a_real_call_token_in_the_reasoning_is_a_call_the_turn_acts_on(self):
        got, _ = self.parse(["I will call it: ", CALL_START, "\n" + CALL_BODY, CALL_END, THINK_END], tools=TOOLS)
        self.assertEqual([c.name for c in got["calls"]], ["x"])
        got, _ = self.parse(["I will call it: ", CALL_START, "\n" + CALL_BODY, CALL_END, " but wait, more thoughts", THINK_END, "done"], tools=TOOLS)
        self.assertEqual(got["calls"], [])
        self.assertEqual(got["content"], "done")
        self.assertIn("more thoughts", got["reasoning"])

    def test_the_close_the_server_writes_ends_the_thinking(self):
        # reasoning_close_retry: REASONING_CLOSE is encoded with parse_special=True and fed token by token
        close = self.tok.encode(REASONING_CLOSE, parse_special=True)
        self.assertIn(THINK_END, close)
        parser = Qwen4OutputParser(thinking=True)
        detok, events = Detokenizer(self.tok), []
        for t in self.tok.encode("thinking, no </think> yet"):
            events += parser.feed_token(detok.push(t), is_special=t in self.delimiters)
        for t in close:
            events += parser.feed_token(detok.push(t), is_special=t in self.delimiters)
        events += parser.feed_token(*[detok.push(t) for t in self.tok.encode("Answer")][:1], is_special=False)
        events += parser.finish()
        got = collect(events)
        self.assertEqual(got["reasoning"], "thinking, no </think> yet\n")
        self.assertEqual(got["content"], "Answer")

    def test_a_forced_call_opening_is_read_as_the_model_wrote_it(self):
        parser = Qwen4OutputParser(thinking=False, tools=TOOLS, stream_tools=True)
        events = parser.feed("<tool_call>\n<function=x>\n<parameter=a>\n")            # the server's own text: its tags are the real ones
        detok = Detokenizer(self.tok)
        for t in self.tok.encode("1\n</parameter>\n</function>\n"):
            events += parser.feed_token(detok.push(t), is_special=False)
        events += parser.feed_token(detok.push(CALL_END), is_special=True)
        self.assertEqual([c.arguments for c in collect(events + parser.finish())["calls"]], [{"a": "1"}])



TEMPLATE = TERMINAL / "tests" / "data" / "qwen4" / "chat_template.jinja"
SPECIAL = ("<|endoftext|>", "<|im_start|>", "<|im_end|>")
TAGS = ("<think>", "</think>", "<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>")


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def small_tokenizer(out: Path):
    """A small byte-level tokenizer in the shape setup writes (strata_tokenizer.extract_hf, pre "qwen35")."""
    b2u = strata_tokenizer.bytes_to_unicode()
    vocab = {b2u[b]: b for b in range(256)}
    merges = []
    for a, b in (("h", "e"), ("he", "l"), ("hel", "l"), ("hell", "o")):
        merges.append(f"{a} {b}")
        vocab[a + b] = len(vocab)
    n = len(vocab)
    added = [{"id": n + i, "content": t, "special": t in SPECIAL} for i, t in enumerate(SPECIAL + TAGS)]
    hf = {"version": "1.0", "added_tokens": added, "normalizer": {"type": "NFC"},
          "pre_tokenizer": {"type": "Sequence", "pretokenizers": [{"type": "Split", "pattern": {"Regex": strata_tokenizer.QWEN35_PATTERN}, "behavior": "Isolated", "invert": False},
                                                                    {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": False}]},
          "model": {"type": "BPE", "vocab": vocab, "merges": merges}}
    raw = out / "raw"
    raw.mkdir(parents=True)
    (raw / "tokenizer.json").write_text(json.dumps(hf), encoding="utf-8")
    (raw / "tokenizer_config.json").write_text(json.dumps({"eos_token": "<|im_end|>"}), encoding="utf-8")
    (raw / "chat_template.jinja").write_text(TEMPLATE.read_text(encoding="utf-8"), encoding="utf-8", newline="\n")
    strata_tokenizer.extract_hf(raw, out / "pack", pre="qwen35")
    tok_dir = out / "pack" / "tokenizer"
    tokens = [None] * (max(a["id"] for a in added) + 1)
    for t, i in json.loads((tok_dir / "vocab.json").read_text(encoding="utf-8")).items():
        tokens[i] = t
    types = json.loads((tok_dir / "token_type.json").read_text())
    cfg = json.loads((tok_dir / "tokenizer.json").read_text(encoding="utf-8"))
    merges_txt = (tok_dir / "merges.txt").read_text(encoding="utf-8").split("\n")
    return tok_dir, strata_tokenizer.Tokenizer(tokens, merges_txt, types, cfg["pre"], cfg["special_ids"]), {a["content"]: a["id"] for a in added}


def post_json(url, body, headers=None, timeout=30.0):
    req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"), headers={"Content-Type": "application/json", **(headers or {})}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


class Harness:
    """serve/server.py driving the main-engine mock (tools/ling32_mock_engine.py) as a Qwen4 family config."""

    def __init__(self, tmp: Path, scripts: list[str], *, env: dict | None = None, extra_args: list | None = None, cfg_extra: dict | None = None):
        self.tmp = tmp
        self.tok_dir, self.tok, self.ids = small_tokenizer(tmp / "tok")
        self.record_path = tmp / "gens.log"
        script_path = tmp / "scripts.json"
        script_path.write_text(json.dumps([self.tok.encode(s, parse_special=True) for s in scripts]), encoding="utf-8")
        mock = TERMINAL / "tools" / "ling32_mock_engine.py"
        if os.name == "nt":
            self.exe = tmp / "strata-mock.bat"
            self.exe.write_text(f'@echo off\r\n"{sys.executable}" "{mock}" %*\r\n', encoding="utf-8")
        else:
            self.exe = tmp / "strata-mock"
            self.exe.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{mock}" "$@"\n', encoding="utf-8")
            self.exe.chmod(0o755)
        self.port = _free_port()
        model_file = tmp / "Qwen4-35B-A3B-Compact.strata"
        model_file.write_bytes(b"STRATA\x00\x01")
        cfg = {"exe": str(self.exe), "arch": "qwen4exp_q4_lite", "backend": "hip", "tokenizer": str(self.tok_dir), "model_name": "qwen4-35b-a3b-compact",
               "args": ["--model", str(model_file), "--ctx", "32768", "--script", str(script_path), "--record", str(self.record_path), *(extra_args or [])],
               "host": "127.0.0.1", "port": self.port, "open_browser": False}
        cfg.update(cfg_extra or {})
        self.cfg_path = tmp / "run.json"
        self.cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
        self.env = env or {}
        self.proc = None
        self.base = f"http://127.0.0.1:{self.port}"

    def __enter__(self):
        env = os.environ.copy()
        env["PYTHONPATH"] = str(TERMINAL)
        env["STRATA_DATA_DIR"] = str(self.tmp / "data")
        env["LING32_MOCK_END_IDS"] = f"{self.ids['<|im_end|>']},{self.ids['<|endoftext|>']}"
        env.update(self.env)
        self.proc = subprocess.Popen([sys.executable, str(TERMINAL / "serve" / "server.py"), "--engine", "strata", "--config", str(self.cfg_path),
                                      "--host", "127.0.0.1", "--port", str(self.port), "--no-api-key"],
                                     stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
        deadline = time.time() + 30.0
        while time.time() < deadline:
            try:
                with urllib.request.urlopen(self.base + "/health", timeout=1.0) as r:
                    if r.status == 200:
                        return self
            except Exception:
                if self.proc.poll() is not None:
                    raise RuntimeError(f"server exited early ({self.proc.returncode}):\n{self.proc.stdout.read() if self.proc.stdout else ''}")
                time.sleep(0.1)
        raise RuntimeError("server did not become healthy in time")

    def __exit__(self, *_exc):
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.proc.kill()

    def gens(self):
        if not self.record_path.exists():
            return []
        return [line.split() for line in self.record_path.read_text(encoding="utf-8").splitlines()]


class SplitTags(unittest.TestCase):
    """No tokenizer: a spelled tag split across pieces at every point is the same text as when it comes whole."""

    def test_every_split_of_a_spelled_tag(self):
        text = "a </think> b <tool_call> c </tool_call> d </thi"
        for cut in range(len(text) + 1):
            for cut2 in range(cut, len(text) + 1):
                parser = Qwen4OutputParser(thinking=True, tools=TOOLS)
                events = []
                for piece in (text[:cut], text[cut:cut2], text[cut2:]):
                    events += parser.feed_token(piece, is_special=False)
                events += parser.feed_token("</think>", is_special=True)
                events += parser.feed_token("ok", is_special=False) + parser.finish()
                got = collect(events)
                self.assertEqual((got["reasoning"], got["content"]), (text, "ok"), (cut, cut2))

    def test_the_end_of_the_output_flushes_a_held_tag_start(self):
        parser = Qwen4OutputParser(thinking=True)
        events = parser.feed_token("thinking </thi", is_special=False)
        self.assertFalse(parser.clean)
        self.assertEqual(collect(events + parser.finish())["reasoning"], "thinking </thi")

    def test_a_piece_that_settles_the_hold_releases_it(self):
        parser = Qwen4OutputParser(thinking=True)
        events = parser.feed_token("a <", is_special=False) + parser.feed_token("b", is_special=False)
        self.assertEqual(collect(events)["reasoning"], "a <b")
        self.assertTrue(parser.clean)

    def test_the_base_parser_is_unchanged(self):
        self.assertFalse(OutputParser.exact_tags)
        parser = OutputParser(thinking=True)
        self.assertEqual(collect(parser.feed("x </think>y") + parser.finish()), {"reasoning": "x ", "content": "y", "calls": []})


class ThroughTheServer(unittest.TestCase):
    """serve/server.py on the mock engine: its script is the model's token ids, the spelled tags text tokens and the real ones the ids of the small tokenizer's tags."""

    def harness(self, scripts, **kw):
        d = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(d.cleanup)
        h = Harness(Path(d.name), ["x"] * len(scripts), **kw)
        h.script_ids = lambda parts: [t for part in parts for t in ([h.ids[part[1:]]] if part.startswith("\0") else h.tok.encode(part))]
        (Path(d.name) / "scripts.json").write_text(json.dumps([h.script_ids(s) for s in scripts]), encoding="utf-8")
        h.__enter__()
        self.addCleanup(h.__exit__, None, None, None)
        return h

    def chat(self, h, **extra):
        return post_json(h.base + "/v1/chat/completions", {"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": "hello"}], "max_tokens": 64, **extra})

    def test_spelled_tags_stay_text_and_the_real_token_ends_the_thinking(self):
        # the small tokenizer matches every tag literal in a text, so a spelled tag is written as pieces: `</` `think` `>`
        script = ["I quote the tag </", "think", "> in the thinking, and `", "\0</think>", "Good <", "tool_call", ">", "\0<|im_end|>"]
        message = self.chat(self.harness([script]))["choices"][0]["message"]
        self.assertEqual(message["content"], "Good <tool_call>")
        self.assertEqual(message.get("reasoning_content"), "I quote the tag </think> in the thinking, and `")

    def test_streaming_gives_the_same_split(self):
        script = ["a </", "think", "> b", "\0</think>", "answer </", "think", ">", "\0<|im_end|>"]
        h = self.harness([script])
        import urllib.request
        req = urllib.request.Request(h.base + "/v1/chat/completions", method="POST", headers={"Content-Type": "application/json"},
                                     data=json.dumps({"model": "qwen4-35b-a3b", "stream": True, "max_tokens": 64,
                                                      "messages": [{"role": "user", "content": "hello"}]}).encode("utf-8"))
        reasoning = content = ""
        with urllib.request.urlopen(req, timeout=30) as resp:
            for line in resp.read().decode("utf-8").splitlines():
                if line.startswith("data: ") and line != "data: [DONE]":
                    for choice in json.loads(line[6:]).get("choices", []):
                        delta = choice.get("delta") or {}
                        reasoning += delta.get("reasoning_content") or ""
                        content += delta.get("content") or ""
        self.assertEqual((reasoning, content), ("a </think> b", "answer </think>"))

    def test_a_real_call_is_a_call_and_a_spelled_one_is_text(self):
        call = ["\0<tool_call>", "\n" + CALL_BODY, "\0</tool_call>", "\0<|im_end|>"]
        tools = [{"type": "function", "function": {"name": "x", "parameters": {"type": "object", "properties": {"a": {"type": "string"}}}}}]
        message = self.chat(self.harness([["\0</think>", "Use <", "tool_call", "> to call.", "\0<|im_end|>"]]), tools=tools)["choices"][0]["message"]
        self.assertEqual((message["content"], message.get("tool_calls")), ("Use <tool_call> to call.", None))
        message = self.chat(self.harness([["\0</think>", "ok\n", *call]]), tools=tools)["choices"][0]["message"]
        self.assertEqual(message["content"], "ok")
        self.assertEqual([(c["function"]["name"], json.loads(c["function"]["arguments"])) for c in message["tool_calls"]], [("x", {"a": "1"})])

    def test_the_closing_retry_ends_the_thinking_by_id(self):
        first = ["thinking about </", "think", "> only", "\0<|im_end|>"]       # the reply stops inside the thinking
        h = self.harness([first, ["Final answer", "\0<|im_end|>"]], cfg_extra={"reasoning_close_retry": True})
        message = self.chat(h)["choices"][0]["message"]
        self.assertEqual(message["content"], "Final answer")
        self.assertEqual(len(h.gens()), 2)
        self.assertTrue(message.get("reasoning_content", "").startswith("thinking about </think> only"))


if __name__ == "__main__":
    unittest.main()
