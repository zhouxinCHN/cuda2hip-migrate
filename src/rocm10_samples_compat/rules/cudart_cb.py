"""Rule HIP-CUDART-CB-001.

``CUDART_CB`` is CUDA's calling-convention macro for host callbacks. In
``driver_types.h`` it expands to ``__stdcall`` on Windows and to nothing
everywhere else, and CUDA uses it in callback typedefs such as
``cudaHostFn_t``.

HIP has no counterpart macro: ``hip/hip_runtime_api.h`` declares
``hipHostFn_t`` as a plain ``void (*)(void*)`` on every platform. HIPIFY does
not map ``CUDART_CB``, so the identifier reaches the HIP build undeclared and
the declaration fails with "variable has incomplete type 'void'".

On the project's fixed Linux x86_64 target the CUDA macro expands to nothing, so
removing the token is an exact rewrite of what the CUDA build compiled. It is
not an exact rewrite on Windows, where the macro would carry ``__stdcall``; that
platform needs a separate decision and is not claimed here.

Scope:

- only a bare ``CUDART_CB`` identifier outside comments, strings and character
  literals is rewritten, and only when it is not a member or qualified name;
- ``MY_CUDART_CB`` and ``CUDART_CB_x`` are different identifiers and never
  match;
- removal leaves a single space between the tokens it separated, which makes
  the rule idempotent: after the rewrite there is no ``CUDART_CB`` left.
"""

from __future__ import annotations

from .base import RuleChange
from .cpp import find_target

RULE_ID = "HIP-CUDART-CB-001"

TARGET = "CUDART_CB"


def apply(text: str) -> tuple[str, list[RuleChange]]:
    """Remove CUDA's ``CUDART_CB`` calling-convention token."""
    changes: list[RuleChange] = []
    for start, end, _open_paren in reversed(find_target(text, TARGET)):
        line = text.count("\n", 0, start) + 1
        before = text[start:end]
        # Drop the token and exactly one following space so that
        # "void CUDART_CB fn(" becomes "void fn(" and not "void  fn(".
        after_end = end + 1 if end < len(text) and text[end] == " " else end
        text = text[:start] + text[after_end:]
        changes.append(RuleChange(rule_id=RULE_ID, line=line, before=before, after=""))
    changes.reverse()
    return text, changes
