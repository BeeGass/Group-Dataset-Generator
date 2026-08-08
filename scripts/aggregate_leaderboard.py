#!/usr/bin/env python
"""Render a leaderboard from benchmark_llm.py result files.

Usage: aggregate_leaderboard.py results/*.json [--md out.md]
Rows are sorted by overall score. The table carries the aggregate scores, the
per-class means, and L50 - the largest tested length at which the model still
scores at least 0.5 on some group of each class (a RULER-style depth summary).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def _l50(
    per_cell: dict[str, float],
    groups: list[str],
    lengths: list[int],
    solvable: bool,
    flags: dict[str, bool],
) -> int:
    best = 0
    for group in groups:
        if flags[group] != solvable:
            continue
        for length in lengths:
            if per_cell.get(f"{group}/len{length}", 0.0) >= 0.5 and length > best:
                best = length
    return best


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("results", nargs="+", help="result JSON files from benchmark_llm.py")
    parser.add_argument("--md", default="", help="also write the table to this markdown file")
    args = parser.parse_args(argv)

    from gdg.bench import registry  # deferred so --help stays instant

    rows = []
    protocol = None
    for path in args.results:
        summary = json.loads(Path(path).read_text())["summary"]
        proto = summary["protocol"]
        protocol = protocol or proto
        if proto != protocol:
            raise SystemExit(f"{path}: protocol differs from the first file; not comparable")
        groups, lengths = proto["groups"], proto["lengths"]
        flags = {g: registry.get(g).solvable for g in groups}
        rows.append(
            {
                "model": summary["model"],
                "score": summary["score"],
                "tc0": summary["score_tc0"],
                "nc1": summary["score_nc1"],
                "l50_tc0": _l50(summary["per_cell"], groups, lengths, True, flags),
                "l50_nc1": _l50(summary["per_cell"], groups, lengths, False, flags),
                "tokens": summary["tokens"]["completion"],
            }
        )
    rows.sort(key=lambda r: -r["score"])

    lines = [
        "| # | model | score | TC0 | NC1 | L50 TC0 | L50 NC1 |",
        "|---|---|---|---|---|---|---|",
    ]
    for rank, row in enumerate(rows, start=1):
        lines.append(
            f"| {rank} | {row['model']} | {row['score']:.3f} | {row['tc0']:.3f} | "
            f"{row['nc1']:.3f} | {row['l50_tc0']} | {row['l50_nc1']} |"
        )
    table = "\n".join(lines)
    print(table)
    if args.md:
        Path(args.md).write_text(table + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
