"""Deterministic pre-HIPIFY include routing.

HIPIFY rewrites ``#include <helper_cuda.h>`` to ``#include
<hip/hip_runtime_api.h>``. The helper definitions the sample calls then vanish,
and no post-HIPIFY rule can restore them: the rewritten include is
indistinguishable from a legitimate direct include of the same HIP header.

Routing must therefore happen before HIPIFY. A redirect is a declared mapping
from an exact include name to a compatibility header shipped by the overlay.
A declared redirect that matches nothing is a configuration failure: it means
either the sample changed or the overlay is not wired up, and both must stop the
run rather than silently produce a build that looks adapted.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .rules.base import RuleChange
from .rules.cpp import find_directives

RULE_ID = "PRE-HIPIFY-INCLUDE-REDIRECT"

_DIRECTIVE = re.compile(
    r"^(?P<prefix>#\s*include\s*)"
    r'(?:<(?P<angle>[^<>"\s]+)>|"(?P<quoted>[^<>"\s]+)")'
    r"(?P<tail>\s*(?://.*)?)$"
)


@dataclass(frozen=True)
class Redirect:
    """One declared include redirect."""

    header: str
    replacement: str
    reason: str
    optional: bool = False


#: Default routing for CUDA Samples v12.9 Common CUDA-coupled helpers.
#:
#: Both defaults are optional. A sample is allowed not to include a helper at
#: all: vectorAddDrv is Driver-API only and includes no helper_cuda.h, so
#: requiring every declared redirect to match would fail a correct sample. The
#: wiring guarantee lives in :func:`remaining_redirect_headers` instead: after
#: rewriting, a declared header must not still be present in the tree, which
#: catches a redirect that silently stopped firing.
DEFAULT_REDIRECTS: tuple[Redirect, ...] = (
    Redirect(
        header="helper_cuda.h",
        replacement="rocm10_compat/helper_cuda.h",
        reason=(
            "HIPIFY maps helper_cuda.h to hip/hip_runtime_api.h and drops "
            "checkCudaErrors/findCudaDevice definitions"
        ),
        optional=True,
    ),
    Redirect(
        header="helper_cuda_drvapi.h",
        replacement="rocm10_compat/helper_cuda_drvapi.h",
        reason=(
            "driver-API helper header has the same HIPIFY mapping problem"
        ),
        optional=True,
    ),
)


def matched_header(directive: str) -> str | None:
    """Return the header named by an include directive, or ``None``."""
    match = _DIRECTIVE.match(directive.rstrip())
    if match is None:
        return None
    return match.group("angle") or match.group("quoted")


def apply_redirects(
    text: str, redirects: tuple[Redirect, ...]
) -> tuple[str, list[RuleChange]]:
    """Rewrite matching include directives, preserving quotes and comments.

    Only ``#`` directives outside comments and literals are considered.
    """
    if not redirects:
        return text, []
    mapping = {redirect.header: redirect.replacement for redirect in redirects}
    changes: list[RuleChange] = []
    for start, end, directive in reversed(find_directives(text)):
        stripped = directive.rstrip()
        header = matched_header(stripped)
        if header is None or header not in mapping:
            continue
        replacement = mapping[header]
        prefix = _DIRECTIVE.match(stripped).group("prefix")  # type: ignore[union-attr]
        tail = _DIRECTIVE.match(stripped).group("tail")  # type: ignore[union-attr]
        after = f'{prefix}"{replacement}"{tail}'
        line = text.count("\n", 0, start) + 1
        text = text[:start] + after + text[end:]
        changes.append(RuleChange(rule_id=RULE_ID, line=line, before=stripped, after=after))
    changes.reverse()
    return text, changes


def remaining_redirect_headers(
    texts: list[str], redirects: tuple[Redirect, ...]
) -> tuple[str, ...]:
    """Return declared headers that survived rewiring.

    A sample that never includes a header is fine. A header that is *still*
    included after :func:`apply_redirects` ran means the redirect did not fire,
    which is a wiring failure and must stop the run.
    """
    remaining: list[str] = []
    declared = {redirect.header for redirect in redirects}
    for text in texts:
        for _start, _end, directive in find_directives(text):
            header = matched_header(directive)
            if header is not None and header in declared and header not in remaining:
                remaining.append(header)
    return tuple(remaining)


def unmatched_redirects(
    texts: list[str], redirects: tuple[Redirect, ...]
) -> tuple[Redirect, ...]:
    """Return declared, non-optional redirects that no file matched."""
    seen: set[str] = set()
    for text in texts:
        for _start, _end, directive in find_directives(text):
            header = matched_header(directive)
            if header is not None:
                seen.add(header)
    return tuple(
        redirect
        for redirect in redirects
        if not redirect.optional and redirect.header not in seen
    )
