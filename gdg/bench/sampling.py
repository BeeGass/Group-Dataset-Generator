"""Deterministic RNG derivation, seeded per task item.

Each task's randomness is derived from ``(schema, group, length, index, seed)``
alone. Nothing depends on generation order, on how many groups preceded this
one, or on the global numpy random state. That makes sweeps shardable and
resumable, and makes a single item regenerable in isolation.
"""

from __future__ import annotations

import hashlib

import numpy as np

__all__ = ["item_rng", "item_seed"]


def item_seed(schema: str, group: str, length: int, index: int, seed: int) -> int:
    """Derive a 64-bit seed for one task item.

    The components are joined with a delimiter that cannot appear in a group
    name, so ``("s5", 16)`` and ``("s", 516)`` cannot collide.

    Args:
        schema: Task-file schema string, so a format change can move the stream
            deliberately rather than colliding with earlier output.
        group: Group name, e.g. ``"s5"``.
        length: Sequence length for this task.
        index: Task index within its (group, length) cell.
        seed: The master seed from the CLI.

    Returns:
        A 64-bit unsigned integer.

    Raises:
        ValueError: If ``group`` contains the ``|`` delimiter. The schema may
            legitimately carry it (the export path derives per-split schemas
            that do), and the numeric fields cannot, so the group name is the
            one component whose freedom would let two different keys collide.
    """
    if "|" in group:
        raise ValueError(f"group name {group!r} contains the reserved delimiter '|'")
    key = f"{schema}|{group}|{length}|{index}|{seed}".encode()
    return int.from_bytes(hashlib.blake2b(key, digest_size=8).digest(), "big")


def item_rng(schema: str, group: str, length: int, index: int, seed: int) -> np.random.Generator:
    """Construct an independent PCG64 generator for one task item.

    Args:
        schema: Task-file schema string.
        group: Group name.
        length: Sequence length for this task.
        index: Task index within its (group, length) cell.
        seed: The master seed from the CLI.

    Returns:
        A generator whose stream depends only on the arguments.
    """
    return np.random.default_rng(item_seed(schema, group, length, index, seed))
