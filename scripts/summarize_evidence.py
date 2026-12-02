#!/usr/bin/env python3
"""Render docs/evidence/baseline.md tables from artifacts/*/evidence.json.

Usage: summarize_evidence.py ARTIFACTS_DIR   (prints Markdown to stdout)
Reads only recorded evidence; it does not infer anything.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path


def main(argv: list[str]) -> int:
    root = Path(argv[1] if len(argv) > 1 else "artifacts")
    files = sorted(root.glob("*/evidence.json"), key=lambda p: p.parent.name.lower())
    if not files:
        print(f"no evidence under {root}", file=sys.stderr)
        return 1
    items = [json.loads(path.read_text(encoding="utf-8")) for path in files]
    env = items[0]["environment"]
    print("| Item | Value |\n|---|---|")
    print(f"| CUDA Samples | `{items[0]['cuda_samples']['tag']}` @ `{items[0]['cuda_samples']['commit']}` |")
    print(f"| ROCm | `{env['detected_rocm']}` (target `{env['target_rocm']}`) |")
    print(f"| hipcc | {env['hipcc_version']} |")
    print(f"| hipify-clang | {env['hipify_version']} |")
    print(f"| GPUs | {', '.join(env['gfx_architectures'])} |")
    print(f"| CUDA headers | {items[0]['cuda_root']['cuda_version_string']} "
          f"(`CUDA_VERSION {items[0]['cuda_root']['cuda_version']}`) |")
    print(f"| Generated | {min(i['generated_at'] for i in items)} .. {max(i['generated_at'] for i in items)} |")
    print("\n| Sample | Status | C1 | C2 | C3 | C3 mode | Rule hits | Limitations |")
    print("|---|---|---|---|---|---|---|---|")
    for item in items:
        build, run, c3 = item["build"], item["run"], item["c3"]
        hits = ", ".join(f"{k}:{v}" for k, v in item["rules"]["hits"].items()) or "-"
        limits = "; ".join(item.get("limitations", [])) or "-"
        mark = lambda ok: "PASS" if ok else "FAIL"  # noqa: E731
        print(
            f"| {item['sample']} | {item.get('status', '-')} | {mark(build['c1'])} | "
            f"{mark(run['c2'])} | {mark(c3['passed'])} | {c3['mode']} | {hits} | {limits} |"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
