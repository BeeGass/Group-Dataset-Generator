"""Tests for element construction and the generated group table."""

import numpy as np
import pytest

from gdg.bench import registry
from gdg.bench.compose import compose_sequence
from gdg.bench.groups import build_elements, element_index_map, table_sha256


def test_small_group_orders_and_degrees() -> None:
    for name, order, degree in [
        ("s5", 120, 5),
        ("a5", 60, 5),
        ("c5", 5, 5),
        ("m11", 7920, 11),
    ]:
        elements = build_elements(registry.get(name))
        assert len(elements) == order
        assert len(elements[0]) == degree


def test_registry_properties_match_constructed_groups() -> None:
    """The generated table must agree with what the generators actually build."""
    for name in ["s5", "a5", "c5", "d6", "v4", "q8", "z3_2", "f20", "psl2_7", "m11"]:
        spec = registry.get(name)
        elements = build_elements(spec)
        assert spec.order == len(elements), name
        assert spec.degree == len(elements[0]), name


def test_elements_are_closed_under_composition() -> None:
    """Sample products and confirm each lands back in the element set."""
    spec = registry.get("s5")
    elements = build_elements(spec)
    index = element_index_map(elements)
    rng = np.random.default_rng(0)
    for _ in range(200):
        i, j = rng.integers(0, len(elements), size=2)
        product = compose_sequence([elements[i], elements[j]], spec.degree)
        assert tuple(int(x) for x in product) in index


def test_element_index_map_round_trips() -> None:
    elements = build_elements(registry.get("c5"))
    index = element_index_map(elements)
    for i, perm in enumerate(elements):
        assert index[tuple(int(x) for x in perm)] == i


def test_build_elements_is_cached() -> None:
    spec = registry.get("s5")
    assert build_elements(spec) is build_elements(spec)


def test_table_sha256_is_stable_and_order_sensitive() -> None:
    elements = build_elements(registry.get("c5"))
    assert table_sha256(elements) == table_sha256(elements)
    assert len(table_sha256(elements)) == 64
    shuffled = [elements[i] for i in [1, 0, 2, 3, 4]]
    assert table_sha256(shuffled) != table_sha256(elements)


@pytest.mark.slow
def test_every_registry_entry_constructs_with_matching_order_and_degree() -> None:
    """Full sweep across all 94 groups. Slow: psl3_5 has 372000 elements."""
    for spec in registry.REGISTRY.values():
        elements = build_elements(spec)
        assert spec.order == len(elements), spec.name
        assert spec.degree == len(elements[0]), spec.name
