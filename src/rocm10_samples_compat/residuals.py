"""Residual-CUDA inspection: report CUDA constructs left after HIPIFY.

Findings are review warnings, never automatic rewrites.
"""

from __future__ import annotations

from pathlib import Path

from .cscan import CUDA_API_PREFIXES, INCLUDE_RE, is_cuda_identifier, iter_identifiers
from .models import TEXT_SUFFIXES, ConversionIssue, ConversionState
from .rules.cpp import find_directives


def inspect_residuals(adapted: Path, state: ConversionState) -> None:
    findings: dict[tuple[str, str, str], dict[str, object]] = {}
    for path in sorted(adapted.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in TEXT_SUFFIXES:
            continue
        relative = path.relative_to(adapted).as_posix()
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue

        for start, _end, directive in find_directives(text):
            match = INCLUDE_RE.match(directive)
            if not match:
                continue
            header = match.group("angle") or match.group("quoted")
            lower = header.lower()
            if not any(lower.startswith(prefix) for prefix in CUDA_API_PREFIXES):
                continue
            line = text.count("\n", 0, start) + 1
            key = (relative, "residual-cuda-include", header)
            findings.setdefault(
                key,
                {
                    "line": line,
                    "message": f"CUDA-related include remains after HIPIFY: {header}",
                    "occurrences": 1,
                },
            )

        for name, offset in iter_identifiers(text):
            kind = None
            if name in {"asm", "__asm__", "__asm"}:
                kind = "inline-assembly"
                message = "inline assembly remains and requires semantic review"
            elif is_cuda_identifier(name):
                kind = "residual-cuda-identifier"
                message = f"CUDA identifier remains after HIPIFY: {name}"
            if kind is None:
                continue
            key = (relative, kind, name)
            if key in findings:
                findings[key]["occurrences"] = int(findings[key]["occurrences"]) + 1
                continue
            findings[key] = {
                "line": text.count("\n", 0, offset) + 1,
                "message": message,
                "occurrences": 1,
            }

    for (relative, kind, symbol), finding in sorted(findings.items()):
        state.add(
            ConversionIssue(
                kind=kind,
                path=relative,
                line=int(finding["line"]),
                symbol=symbol,
                occurrences=int(finding["occurrences"]),
                message=str(finding["message"]),
                severity="warning",
                blocking=False,
            )
        )
