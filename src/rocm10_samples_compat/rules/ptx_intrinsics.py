"""Rule HIP-PTX-INTRINSIC-001.

The AMD backend does not execute PTX, so an inline ``asm`` block stops the build
at C1 with "invalid instruction". HIPIFY leaves the block alone. For a small,
closed set of idioms the block asks for something HIP already exposes as an
intrinsic, and the statement can be rewritten instead of abandoned.

The rule is a table, not a translator:

- only statements of the exact form ``asm("<ptx>" : "=r"(<ident>));`` are
  considered, i.e. one string literal, one ``"=r"`` output operand, and an
  identifier destination;
- the PTX text must match a table entry after whitespace normalisation;
- everything else - other constraints, multiple operands, ``asm volatile``,
  unknown PTX - is left untouched, so the sample still fails at C1 with the
  compiler's own message rather than with a rewrite that guesses.

Current table:

| PTX | HIP | Precondition |
|---|---|---|
| ``mov.u32 %0, %%laneid;`` | ``<ident> = __lane_id()`` | 32-lane wavefront: CUDA's ``%laneid`` is the lane inside a 32-thread warp, ``__lane_id()`` is the lane inside the wave. Measured ``warpSize == 32`` on ``gfx1201``. |

Adding an entry is a compatibility decision, not a formatting change: it needs
the HIP intrinsic's contract to match the PTX instruction's for every supported
target, a test, and recorded evidence.

The rewrite replaces the whole call with an assignment, so it is idempotent:
after it, no matching ``asm`` statement remains.
"""

from __future__ import annotations

import re

from .base import RuleChange
from .cpp import find_target, parse_call

RULE_ID = "HIP-PTX-INTRINSIC-001"

#: Exact-statement mappings: (normalised PTX text, replacement template).
#: ``{dest}`` is the output operand's identifier.
IDIOMS: tuple[tuple[str, str], ...] = (
    ('"mov.u32 %0, %%laneid;"', "{dest} = __lane_id()"),
)

#: ``"=r"(name)`` - the only output-operand form this rule understands.
OUTPUT_OPERAND = re.compile(r'^\s*"=r"\s*\(\s*(?P<dest>[A-Za-z_]\w*)\s*\)\s*$')


def _normalise(literal: str) -> str:
    """Collapse whitespace so formatting differences do not defeat the table."""
    return " ".join(literal.split())


def _split_operands(text: str, open_paren: int, close_paren: int) -> list[str]:
    """Split an ``asm`` operand list on its top-level ``:`` separators.

    ``parse_call`` splits on commas, which an ``asm`` statement does not use: its
    operands are separated by colons. Strings, character literals and nested
    brackets are skipped so a colon inside one does not split.
    """
    parts: list[str] = [""]
    depth = 0
    index = open_paren + 1
    while index < close_paren:
        ch = text[index]
        following = text[index + 1] if index + 1 < len(text) else ""
        if ch == "/" and following == "/":
            newline = text.find("\n", index + 2)
            index = close_paren if newline < 0 or newline > close_paren else newline
            continue
        if ch == "/" and following == "*":
            end = text.find("*/", index + 2)
            index = close_paren if end < 0 or end + 2 > close_paren else end + 2
            continue
        if ch in ('"', "'"):
            quote = ch
            parts[-1] += ch
            index += 1
            while index < close_paren:
                parts[-1] += text[index]
                if text[index] == "\\":
                    if index + 1 < close_paren:
                        parts[-1] += text[index + 1]
                    index += 2
                    continue
                if text[index] == quote:
                    index += 1
                    break
                index += 1
            continue
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        elif ch == ":" and depth == 0:
            parts.append("")
            index += 1
            continue
        parts[-1] += ch
        index += 1
    return parts


def apply(text: str) -> tuple[str, list[RuleChange]]:
    """Replace known PTX idioms with their HIP intrinsic."""
    changes: list[RuleChange] = []
    edits: list[tuple[int, int, str, str, int]] = []

    for start, identifier_end, open_paren in find_target(text, "asm"):
        if open_paren is None:
            continue
        parsed = parse_call(text, open_paren)
        if parsed is None:
            continue
        close_paren, _arguments = parsed
        parts = _split_operands(text, open_paren, close_paren)
        if len(parts) != 2:
            continue
        replacement = None
        for idiom, template in IDIOMS:
            if _normalise(parts[0]) == idiom:
                replacement = template
                break
        if replacement is None:
            continue
        operand = OUTPUT_OPERAND.match(parts[1])
        if operand is None:
            continue
        call = text[start : close_paren + 1]
        rewritten = replacement.format(dest=operand.group("dest"))
        line = text.count("\n", 0, start) + 1
        edits.append((start, close_paren + 1, call, rewritten, line))

    for start, end, call, rewritten, line in sorted(edits, reverse=True):
        text = text[:start] + rewritten + text[end:]
        changes.append(
            RuleChange(rule_id=RULE_ID, line=line, before=call, after=rewritten)
        )

    changes.reverse()
    return text, changes
