"""Tests for deterministic per-item RNG derivation."""

import numpy as np
import pytest

from gdg.bench import TASK_SCHEMA
from gdg.bench.sampling import item_rng, item_seed


def test_seed_is_reproducible():
    a = item_seed(TASK_SCHEMA, "s5", 16, 3, 0)
    b = item_seed(TASK_SCHEMA, "s5", 16, 3, 0)
    assert a == b


def test_seed_varies_with_every_component():
    base = item_seed(TASK_SCHEMA, "s5", 16, 3, 0)
    assert item_seed(TASK_SCHEMA, "a5", 16, 3, 0) != base
    assert item_seed(TASK_SCHEMA, "s5", 32, 3, 0) != base
    assert item_seed(TASK_SCHEMA, "s5", 16, 4, 0) != base
    assert item_seed(TASK_SCHEMA, "s5", 16, 3, 1) != base
    assert item_seed("gdg.tasks/2", "s5", 16, 3, 0) != base


def test_delimiters_prevent_field_collisions():
    """('s5', 16) and ('s', 516) must not hash to the same stream."""
    assert item_seed(TASK_SCHEMA, "s5", 16, 0, 0) != item_seed(TASK_SCHEMA, "s", 516, 0, 0)


def test_rng_draws_are_reproducible():
    a = item_rng(TASK_SCHEMA, "s5", 16, 3, 0).integers(0, 120, size=16)
    b = item_rng(TASK_SCHEMA, "s5", 16, 3, 0).integers(0, 120, size=16)
    assert a.tolist() == b.tolist()


def test_draws_are_independent_of_global_numpy_state():
    """The defect this replaces: unrelated global RNG use shifted the stream."""
    np.random.seed(1234)
    a = item_rng(TASK_SCHEMA, "s5", 16, 3, 0).integers(0, 120, size=16)
    np.random.rand(100)
    b = item_rng(TASK_SCHEMA, "s5", 16, 3, 0).integers(0, 120, size=16)
    assert a.tolist() == b.tolist()


def test_neighbouring_items_differ():
    a = item_rng(TASK_SCHEMA, "s5", 16, 0, 0).integers(0, 120, size=16)
    b = item_rng(TASK_SCHEMA, "s5", 16, 1, 0).integers(0, 120, size=16)
    assert a.tolist() != b.tolist()


# ---------------------------------------------------------------------------
# Golden values: the derivation itself is the contract
# ---------------------------------------------------------------------------

# Every test above pins a PROPERTY of the derivation (stability, component
# sensitivity, delimiter safety) and every one of them survives replacing
# blake2b with an entirely different hash - the 2026-08 audit proved it by
# mutation: a poly-31 rolling hash over the same key passed the whole suite.
# But the exported corpus and every generated sweep are functions of the
# actual VALUES item_seed returns, so a "harmless refactor" of the derivation
# silently regenerates a different dataset under a green suite - the same
# silent-invalidation class as element reordering, which is why element
# ordering is hash-pinned in tests/generators/test_element_ordering.py.
#
# These literals pin the derivation. They were computed from the shipped
# implementation: blake2b(digest_size=8) over "{schema}|{group}|{length}|"
# "{index}|{seed}", big-endian. A failure here means every previously
# published or shared sweep no longer regenerates. Do not update the numbers
# - revert the change to the derivation.

GOLDEN_SEEDS = [
    ((TASK_SCHEMA, "s5", 16, 3, 0), 5554973507621368455),
    # one variation per component, so a partial key change cannot hide:
    ((TASK_SCHEMA, "s5", 16, 3, 1), 16053217387107184323),
    ((TASK_SCHEMA, "s5", 16, 4, 0), 1748576484150472650),
    ((TASK_SCHEMA, "s5", 17, 3, 0), 12584392199578614611),
    ((TASK_SCHEMA, "s6", 16, 3, 0), 302207599747766974),
    (("other-schema", "s5", 16, 3, 0), 10151039964503536457),
    # the export path's schema decoration, as export_hf composes it:
    ((TASK_SCHEMA + "|hf|train", "c5", 0, 0, 0), 17478181676123040050),
]


def test_item_seed_matches_pinned_values():
    for args, expected in GOLDEN_SEEDS:
        assert item_seed(*args) == expected, (
            f"item_seed{args} changed: the derivation is a public contract; "
            f"every generated sweep and exported row depends on its exact values"
        )


def test_item_rng_first_draws_match_pinned_values():
    """Pin seed -> PCG64 -> integers end to end, the path generate.py uses."""
    draws = item_rng(TASK_SCHEMA, "s5", 16, 3, 0).integers(0, 120, size=8, dtype="int64")
    assert draws.tolist() == [11, 102, 98, 62, 85, 101, 5, 118]


def test_a_group_name_containing_the_delimiter_is_rejected():
    """The docstring's collision argument depends on this invariant.

    All 94 registry names are clean; this guards caller-supplied names, where
    ("a|b", ...) and ("a", ...) could otherwise collide with crafted fields.
    """
    with pytest.raises(ValueError, match="delimiter"):
        item_seed(TASK_SCHEMA, "s|5", 16, 0, 0)
