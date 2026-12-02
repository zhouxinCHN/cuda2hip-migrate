"""Deterministic post-HIPIFY rule registry.

Rules run in registry order. Every rule is a pure ``str -> (str, changes)``
function, so applying the registry twice yields no further changes.
"""

from __future__ import annotations

from collections.abc import Callable

from . import ptx_intrinsics
from .base import RuleChange

Rule = Callable[[str], tuple[str, list[RuleChange]]]


RULES: tuple[Rule, ...] = (ptx_intrinsics.apply,)

RULE_IDS: tuple[str, ...] = (ptx_intrinsics.RULE_ID,)

__all__ = [
    "RULES",
    "RULE_IDS",
    "Rule",
    "RuleChange",
    "apply_post_hipify_rules",
    "rule_hits",
]


def apply_post_hipify_rules(text: str) -> tuple[str, list[RuleChange]]:
    """Apply enabled rules in registry order and return all recorded changes."""
    changes: list[RuleChange] = []
    for rule in RULES:
        text, rule_changes = rule(text)
        changes.extend(rule_changes)
    return text, changes


def rule_hits(changes: list[RuleChange]) -> dict[str, int]:
    """Count rule hits per rule id for evidence output."""
    hits: dict[str, int] = {}
    for change in changes:
        hits[change.rule_id] = hits.get(change.rule_id, 0) + 1
    return hits
