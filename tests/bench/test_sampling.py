"""Tests for deterministic per-item RNG derivation."""

import numpy as np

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
