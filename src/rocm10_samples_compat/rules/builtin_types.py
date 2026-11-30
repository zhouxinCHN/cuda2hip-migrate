"""Rule HIP-BUILTIN-TYPES-001.

``<builtin_types.h>`` is a CUDA-only header: it declares the vector types
(``float4``, ``uchar4``, ``make_float4``, ...) together with the channel-format
descriptors, and pulls in ``driver_types.h``. HIPIFY maps the runtime and driver
headers (``cuda_runtime.h``, ``cuda.h``) but leaves ``builtin_types.h`` alone, so
the HIP build fails at C1 with "'builtin_types.h' file not found"
(vectorAddDrv includes it).

HIP's equivalent is ``hip/hip_vector_types.h``: the same vector and channel
types, with the same names, under the HIP runtime. Mapping to that header keeps
the include meaningful instead of hiding it, and it is harmless for a sample
that does not use any of the types, because hip_runtime.h already includes it
and the header is guarded.

Only the exact directive is rewritten; comments, strings and the already-correct
include are left alone, which also makes the rule idempotent.
"""

from __future__ import annotations

from .base import RuleChange
from .cpp import find_directives

RULE_ID = "HIP-BUILTIN-TYPES-001"
CUDA_INCLUDE = "#include <builtin_types.h>"
HIP_INCLUDE = "#include <hip/hip_vector_types.h>"


def apply(text: str) -> tuple[str, list[RuleChange]]:
    """Point ``<builtin_types.h>`` at HIP's vector-type header."""
    changes: list[RuleChange] = []
    for start, end, directive in reversed(find_directives(text)):
        stripped = directive.rstrip()
        if stripped != CUDA_INCLUDE:
            continue
        line = text.count("\n", 0, start) + 1
        text = text[:start] + HIP_INCLUDE + text[end:]
        changes.append(
            RuleChange(rule_id=RULE_ID, line=line, before=stripped, after=HIP_INCLUDE)
        )

    changes.reverse()
    return text, changes
