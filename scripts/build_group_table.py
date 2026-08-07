#!/usr/bin/env python3
"""Regenerate gdg/bench/group_table.json by constructing every group.

Order and degree are never hand-typed. Run this whenever the registry gains a
group or a generator's enumeration changes:

    python scripts/build_group_table.py
"""

from __future__ import annotations

import json
from pathlib import Path

from gdg.bench import registry
from gdg.bench.groups import build_elements

OUTPUT = Path(__file__).resolve().parents[1] / "gdg" / "bench" / "group_table.json"


def main() -> None:
    """Construct all registered groups and write their order and degree."""
    table: dict[str, dict[str, int]] = {}
    for name in sorted(registry.REGISTRY):
        spec = registry.REGISTRY[name]
        elements = build_elements(spec)
        table[name] = {"order": len(elements), "degree": len(elements[0])}
        print(f"{name:10} order={table[name]['order']:>7} degree={table[name]['degree']:>3}")

    OUTPUT.write_text(json.dumps(table, indent=2, sort_keys=True) + "\n")
    print(f"\nwrote {len(table)} entries to {OUTPUT}")


if __name__ == "__main__":
    main()
