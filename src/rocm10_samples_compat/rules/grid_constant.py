"""Rule HIP-GRID-CONSTANT-001.

``__grid_constant__`` is CUDA's kernel-parameter qualifier: it marks a
by-value parameter as constant for the whole grid, which lets the compiler pass
it by reference into constant memory instead of making a per-thread private
copy. CUDA 11.7 added it; ``LargeKernelParameter`` uses it on a 32 KB parameter
structure.

HIP has no such qualifier. Clang 23 with ``-x hip`` rejects the token outright
("unknown type name '__grid_constant__'"), and HIPIFY does not map it, so the
sample fails at C1.

Removing the token is a faithful rewrite on HIP: every HIP kernel argument is
copied once into the kernarg segment for the dispatch and that memory is
read-only inside the kernel, so a kernel parameter is already grid-constant
with or without the annotation. The qualifier only affects CUDA codegen
decisions; it does not change the value the kernel observes, and a kernel that
writes to a ``const`` parameter was already invalid in CUDA.

Scope:

- only a bare ``__grid_constant__`` identifier outside comments, strings and
  character literals is removed, and only when it is not a member or qualified
  name;
- one following space is removed with it, so ``__grid_constant__ const T p``
  becomes ``const T p`` and running the rule twice is a no-op;
- the rule does not touch ``const``: the parameter stays const, which is what
  the sample's kernels depend on.
"""

from __future__ import annotations

from .base import RuleChange
from .cpp import find_target

RULE_ID = "HIP-GRID-CONSTANT-001"

TARGET = "__grid_constant__"


def apply(text: str) -> tuple[str, list[RuleChange]]:
    """Remove CUDA's ``__grid_constant__`` parameter qualifier."""
    changes: list[RuleChange] = []
    for start, end, _open_paren in reversed(find_target(text, TARGET)):
        line = text.count("\n", 0, start) + 1
        before = text[start:end]
        # Drop the token and exactly one following space so that
        # "__grid_constant__ const T" becomes "const T" and not "  const T".
        after_end = end + 1 if end < len(text) and text[end] == " " else end
        text = text[:start] + text[after_end:]
        changes.append(RuleChange(rule_id=RULE_ID, line=line, before=before, after=""))
    changes.reverse()
    return text, changes
