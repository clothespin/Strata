"""serve/qwen4_encoder.py - Qwen4-35B-A3B's prompt as Qwen's own chat encoder builds it, for serve.

WHY.  Qwen's reference encoder (`Qwen4ChatEncoder`, serve/encoding_qwen4.py) builds a list of segments and tokenizes EACH
segment on its own: the scaffolding (`<|im_start|>assistant\\n`, `\\n<|im_end|>\\n`, the tools block) with the control tokens
parsed, and every piece of data (a message's text, a tool result, the reasoning, a call's body) as plain text.  The pack's
Jinja template writes the same string byte for byte (checked on four Qwen4 agent sessions, 1.25M tokens), but a whole-string
tokenizer lets BPE merge across a segment boundary: a tool result that ends in `\\n` followed by the scaffold's `\\n<|im_end|>`
became one `\\n\\n` token (271) where the reference has two `\\n` (198 198).  Here the same segments are rendered to one string
with its `plain` spans (the data) and its `breaks` (every segment boundary), and Strata's tokenizer gives exactly the
reference's ids: `tok.encode(text, parse_special=True, plain=plain, breaks=breaks)`.  Nothing needs #537's literal marks on
this path: data is plain, so a control token's text inside a message is text, as in the reference.

THE UPSTREAM CODE.  serve/encoding_qwen4.py is `encoding_qwen4.py` of Qwen/Qwen4-35B-A3B at commit 66faf22, unchanged
(sha256 65b904c1196040fce39387469b9c94a80d005a031eef441fdcdc282f2ee50ad7), Copyright Qwen Team, Alibaba Cloud, Apache License 2.0
(notices/QWEN4-35B-A3B-APACHE-2.0.txt).  All of Strata's logic is in this file.

WHAT STRATA ADDS TO THE REFERENCE
  * The loop guard (below), which the pack's template carries as `guard_thinking` (Jinja): ported here, applied to the
    assistant reasoning in message order before the encoder writes it.  `trim_repeated_thinking=false` turns it off.
  * A completed assistant turn with no text, no picture, no call AND no reasoning is dropped, as ChatTemplate.render does (#843;
    the last message is kept; STRATA_KEEP_EMPTY_TURNS=1 keeps them).  A turn that has only reasoning is NOT dropped (the template
    path drops it): it is written as the reference writes it, `<think>R</think><|im_end|>`.
  * The request's kwargs go through qwen4_dialect.template_kwargs (effort words, `enable_thinking`).
"""
from __future__ import annotations

import os
from typing import NamedTuple

from serve import qwen4_dialect
from serve.encoding_qwen4 import Qwen4ChatEncoder
from serve.frontend import _has_image, _text_of

UPSTREAM_SHA256 = "65b904c1196040fce39387469b9c94a80d005a031eef441fdcdc282f2ee50ad7"
SETTING = "STRATA_QWEN4_NATIVE_ENCODER"           # =0 (or the config's "qwen4_native_encoder": false): the template path, as before


def native_enabled(cfg_value=True) -> bool:
    """The switch: on unless the config says false or the environment says 0 / off / false / no."""
    return bool(cfg_value) and os.environ.get(SETTING, "1").strip().lower() not in ("0", "off", "false", "no")


class Rendered(NamedTuple):
    text: str
    plain: list          # (start, end) of every data segment: text, even where it spells a control token
    breaks: list         # every boundary between two segments: no BPE merge spans one


# ------------------------------------------------------------------------------------------------ loop guard
def guard_thinking(reasoning: str, seen_lines: set[str]) -> str:
    """Loop guard v2: a port of the template's `guard_thinking` macro (loopguard/guard_v2.jinja), same rules.

    Qwen4 copies the short lines that end its previous thinking blocks, so a replayed block that has started to repeat itself makes
    the next block loop.  In message order only (a message's rendering depends on it and the messages before it, so the cached
    prompt prefix stays stable):
      * inside a block, a paragraph that repeats (one line, at most 30 words, with a letter; case ignored) is dropped; at the second
        repeat the block is a loop: it is cut back to where the loop's cycle began (the first occurrence of the paragraph that
        repeated), and the short lines that end the kept part (the loop's seed) are dropped too;
      * across blocks, a short line (one line, at most 8 words, with a letter) that an earlier replayed block already holds is not
        replayed again.
    `seen_lines` is the state shared by the blocks of one prompt (the template's `lg.seen`); it grows here.  `reasoning` is a
    trimmed, non-empty block; the result is not trimmed.
    """
    seen: set[str] = set()                    # the block's medium lines
    kept: list[str] = []
    keys: list[str] = []
    repeats = 0
    cut = 0
    done = False
    for para in reasoning.split("\n\n"):
        key = para.strip().lower()
        words = len(key.split())
        line = "\n" not in key and "\x1f" not in key and key != key.upper()
        medium = line and words <= 30
        short = line and words <= 8
        if medium and key in seen:
            repeats += 1
            if repeats >= 2:
                done = True
                cut = keys.index(key) if key in keys else len(kept)
                break
        elif short and key in seen_lines:
            pass                              # filler an earlier block already replayed: dropped
        else:
            if medium:
                seen.add(key)
            if short:
                seen_lines.add(key)
            kept.append(para)
            keys.append(key)
    if not done:
        return "\n\n".join(kept)
    last = -1
    for index, para in enumerate(kept[:cut]):
        k = para.strip()
        if "\n" in k or len(k.split()) > 8:
            last = index
    return "\n\n".join(kept[:last + 1])


class _Encoder(Qwen4ChatEncoder):
    """The reference encoder with the loop guard applied to the reasoning it is about to write."""

    def __init__(self, guard: bool):
        super().__init__(None)                # tokens come from Strata's tokenizer: the encoder only builds segments
        self.guard = guard

    def normalize_messages(self, messages, *, preserve_thinking=True):
        msgs = super().normalize_messages(messages, preserve_thinking=preserve_thinking)
        if self.guard:
            seen_lines: set[str] = set()
            for m in msgs:
                if m.get("role") != "assistant":
                    continue
                text = self._reasoning_to_text(m.get("reasoning_content")).strip()
                if text:                      # a block emptied by preserve_thinking=false is not guarded
                    m["reasoning_content"] = guard_thinking(text, seen_lines).strip()
        return msgs


# ------------------------------------------------------------------------------------------------ the prompt
def _empty_turn(message, last: bool) -> bool:
    """A completed assistant turn that says nothing: no text, no picture, no call, no reasoning (#843).  The last message is kept."""
    if last or not (isinstance(message, dict) and message.get("role") == "assistant"):
        return False
    if message.get("tool_calls") or _has_image(message.get("content")) or _text_of(message.get("content")).strip():
        return False
    reasoning = message.get("reasoning_content") if "reasoning_content" in message else message.get("reasoning")
    return not Qwen4ChatEncoder._reasoning_to_text(reasoning).strip()


def render(messages: list[dict], tools: list[dict] | None = None, kwargs: dict | None = None) -> Rendered:
    """(messages, tools, request kwargs) -> the prompt's text with its plain spans and breaks.  Raises ValueError (a 400) for what the
    encoder refuses: an unknown role or content part, a conflicting thinking pair, tool arguments that are not JSON."""
    kw = qwen4_dialect.template_kwargs(kwargs)
    add_generation_prompt = kw.pop("add_generation_prompt", True)
    guard = bool(kw.get("trim_repeated_thinking", True))
    if os.environ.get("STRATA_KEEP_EMPTY_TURNS") != "1":
        messages = [m for i, m in enumerate(messages) if not _empty_turn(m, i == len(messages) - 1)]
    segments = _Encoder(guard).encode(
        messages, tools, add_generation_prompt=bool(add_generation_prompt), enable_thinking=kw.get("enable_thinking"),
        reasoning_effort=kw.get("reasoning_effort"), preserve_thinking=kw.get("preserve_thinking", True))
    parts, plain, breaks, pos = [], [], [], 0
    for segment in segments:
        n = len(segment.text)
        if not n:
            continue
        if pos:
            breaks.append(pos)
        if not segment.allow_special:
            plain.append((pos, pos + n))
        parts.append(segment.text)
        pos += n
    return Rendered("".join(parts), plain, breaks)
