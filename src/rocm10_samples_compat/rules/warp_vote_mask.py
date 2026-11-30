"""Rule HIP-WARP-VOTE-MASK-001.

CUDA's warp vote intrinsics take a 32-bit mask::

    result[tx] = __any_sync(mask, input[tx]);   // mask is int / unsigned int

HIP implements the same intrinsics as templates and rejects a 32-bit mask
argument at compile time, in ``hip/amd_detail/amd_warp_sync_functions.h``::

    static_assert(__hip_internal::is_integral<MaskT>::value && sizeof(MaskT) == 8,
                  "The mask must be a 64-bit integer. Implicitly promoting a
                   smaller integer is almost always an error.");

The assertion is about the mask's *type*, fixed at compile time, because one
header serves both wavefront sizes: a 64-lane wave needs 64 mask bits. It cannot
be avoided by a build flag — ``-DNDEBUG`` silences ``__hip_assert`` (the
run-time mask check) and leaves the ``static_assert`` in place.

On a 32-lane target the mask semantics are the same as CUDA's: HIP truncates the
mask itself when the wave is 32 lanes wide::

    #define __hip_adjust_mask_for_wave32(MASK) \\
      do { if (static_cast<int>(warpSize) == 32) MASK &= 0xFFFFFFFF; } while (0)

so a 64-bit-typed mask whose value is 32 bits wide selects exactly the lanes of
one CUDA warp. Measured on ROCm 10.0.0 / ``gfx1201`` (RDNA4): host and device
both report ``warpSize == 32``, and widening the mask is the only change needed
for ``simpleVoteIntrinsics`` to pass all three of its self-checks.

The rewrite casts the **call argument** rather than the mask's declaration: the
declaration is ordinary CUDA code that may feed other uses, while the intrinsic's
parameter is the only place where HIP's type contract has to be satisfied.

Target precondition: this rewrite is faithful when the target wavefront is 32
lanes (RDNA ``gfx10xx``/``gfx11xx``/``gfx12xx``). On a 64-lane wave (CDNA,
``gfx9xx``) a 32-bit mask value leaves lanes 32-63 out of the mask, the run-time
mask check rejects it, and the rewrite is **not** equivalent to CUDA. That target
needs the mask widened to cover the whole wave, which is a different rewrite and
is not provided here.

Scope:

- only the first argument of ``__any_sync``, ``__all_sync`` and
  ``__ballot_sync`` is cast; comments, strings and qualified calls are skipped;
- an argument that already starts with a 64-bit cast is left alone, which makes
  the rule idempotent;
- an argument that is already 64-bit gets a redundant (no-op) cast: the rule is
  textual and does not resolve types, and the compiler folds the conversion
  away, so this is preferred over a partial rule.
"""

from __future__ import annotations

from .base import RuleChange
from .cpp import find_target, parse_call

RULE_ID = "HIP-WARP-VOTE-MASK-001"
CAST = "(unsigned long long)"

#: Every CUDA warp vote intrinsic that takes a mask as its first argument.
TARGETS: tuple[str, ...] = ("__any_sync", "__all_sync", "__ballot_sync")

#: Casts that already satisfy HIP's 64-bit mask contract. Longest first, so that
#: ``(unsigned long)`` cannot shadow ``(unsigned long long)``.
SATISFYING_CASTS: tuple[str, ...] = (
    "(unsigned long long int)",
    "(unsigned long long)",
    "(long long int)",
    "(unsigned long int)",
    "(long long)",
    "(unsigned long)",
    "(long int)",
    "(long)",
)


def _calls(text: str, name: str) -> list[tuple[int, int, list[str]]]:
    """Return (identifier_start, open_paren, arguments) for calls to ``name``."""
    calls: list[tuple[int, int, list[str]]] = []
    for start, _end, open_paren in find_target(text, name):
        if open_paren is None:
            continue
        parsed = parse_call(text, open_paren)
        if parsed is None:
            continue
        _close_paren, arguments = parsed
        calls.append((start, open_paren, arguments))
    return calls


def _first_argument(text: str, open_paren: int, arguments: list[str]) -> tuple[int, int]:
    """Return the start and end offsets of the first argument's text."""
    if not arguments:
        return open_paren + 1, open_paren + 1
    start = open_paren + 1
    end = open_paren + 1 + len(arguments[0])
    while start < end and text[start] in " \t\r\n":
        start += 1
    while end > start and text[end - 1] in " \t\r\n":
        end -= 1
    return start, end


def apply(text: str) -> tuple[str, list[RuleChange]]:
    """Widen CUDA's 32-bit vote mask to HIP's 64-bit mask type."""
    changes: list[RuleChange] = []
    edits: list[tuple[int, str, int]] = []
    for target in TARGETS:
        for start, open_paren, arguments in _calls(text, target):
            argument_start, argument_end = _first_argument(text, open_paren, arguments)
            argument = text[argument_start:argument_end]
            if not argument or argument.startswith(SATISFYING_CASTS):
                continue
            line = text.count("\n", 0, start) + 1
            edits.append((argument_start, argument, line))

    # Apply from the end so that earlier offsets stay valid.
    for argument_start, argument, line in sorted(edits, reverse=True):
        text = text[:argument_start] + CAST + text[argument_start:]
        changes.append(
            RuleChange(rule_id=RULE_ID, line=line, before=argument, after=CAST + argument)
        )

    changes.reverse()
    return text, changes
