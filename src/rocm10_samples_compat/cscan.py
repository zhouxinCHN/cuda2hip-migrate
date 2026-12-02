"""Comment- and literal-aware scanning helpers shared by conversion stages."""

from __future__ import annotations

import re

#: Prefixes used by residual-CUDA inspection. These produce review findings,
#: not automatic rewrites.
CUDA_API_PREFIXES = (
    "cuda",
    "cublas",
    "cufft",
    "curand",
    "cusolver",
    "cusparse",
    "cudnn",
    "nvrtc",
    "nvml",
)

INCLUDE_RE = re.compile(
    r"^\s*#\s*include\s*(?:<(?P<angle>[^>]+)>|\"(?P<quoted>[^\"]+)\")"
)
_IDENTIFIER_START_RE = re.compile(r"[A-Za-z_]")


def iter_identifiers(text: str):
    """Yield identifiers outside comments and literals with their offsets."""
    index = 0
    length = len(text)
    while index < length:
        ch = text[index]
        following = text[index + 1] if index + 1 < length else ""
        if ch == "/" and following == "/":
            newline = text.find("\n", index + 2)
            index = length if newline < 0 else newline + 1
            continue
        if ch == "/" and following == "*":
            end = text.find("*/", index + 2)
            index = length if end < 0 else end + 2
            continue
        if ch in ('"', "'"):
            quote = ch
            index += 1
            while index < length:
                if text[index] == "\\":
                    index += 2
                    continue
                if text[index] == quote:
                    index += 1
                    break
                index += 1
            continue
        if not _IDENTIFIER_START_RE.match(ch):
            index += 1
            continue
        end = index + 1
        while end < length and (text[end].isalnum() or text[end] == "_"):
            end += 1
        yield text[index:end], index
        index = end


def is_cuda_identifier(name: str) -> bool:
    for prefix in CUDA_API_PREFIXES:
        if not name.startswith(prefix) or name == prefix:
            continue
        remainder = name[len(prefix) :]
        if remainder[0].isupper() or remainder[0].isdigit() or remainder[0] == "_":
            return True
    return False
