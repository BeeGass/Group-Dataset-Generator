"""Tests for element construction and the generated group table."""

import numpy as np
import pytest

from gdg.bench import registry
from gdg.bench.compose import compose_sequence
from gdg.bench.errors import UnknownGroupError
from gdg.bench.groups import (
    _generator_params,
    build_elements,
    element_index_map,
    table_sha256,
)
from gdg.bench.registry import GroupSpec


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


def test_build_elements_caches_per_group_not_per_family() -> None:
    """Two groups of one family must not share a cache entry.

    Keying the cache on ``spec.family`` instead of ``spec.name`` passes every
    other test in this file, because each one only ever builds a single group
    per family.
    """
    c5 = build_elements(registry.get("c5"))
    c7 = build_elements(registry.get("c7"))
    assert c5 is not c7
    assert len(c5) == 5
    assert len(c7) == 7


def test_generator_params_splits_a_prime_power_psl_field() -> None:
    """PSL is the one family whose registry params are not its generator's.

    The registry records ``q``; the generator wants ``p`` and ``n`` with
    ``q == p ** n``. Only a proper prime power distinguishes a real split from
    a naive ``p = q, n = 1``, so ``psl2_9`` (q = 9) is the case that matters.
    This asserts the translated parameters rather than the resulting group
    size, because Task 5 changes what psl2_9 builds.
    """
    assert _generator_params(registry.get("psl2_9")) == {"dim": 2, "p": 3, "n": 2}
    assert _generator_params(registry.get("psl3_4")) == {"dim": 3, "p": 2, "n": 2}
    assert _generator_params(registry.get("psl2_7")) == {"dim": 2, "p": 7, "n": 1}


def test_generator_params_passes_non_psl_families_through_unchanged() -> None:
    assert _generator_params(registry.get("z3_2")) == {"p": 3, "k": 2}
    assert _generator_params(registry.get("v4")) == {}


def test_generator_params_rejects_a_psl_field_that_is_not_a_prime_power() -> None:
    spec = GroupSpec("psl2_6", "psl", {"dim": 2, "q": 6})
    with pytest.raises(UnknownGroupError) as exc:
        _generator_params(spec)
    assert exc.value.name == "psl2_6"


def test_build_elements_rejects_a_family_with_no_generator() -> None:
    spec = GroupSpec("ghost", "no_such_family", {})
    with pytest.raises(UnknownGroupError) as exc:
        build_elements(spec)
    assert exc.value.name == "ghost"


def test_table_sha256_matches_the_pinned_encoding() -> None:
    """The encoding is a cross-task contract: task-file manifests embed this
    digest and the verifier compares against it. Asserting only stability and
    order-sensitivity does not catch an encoding change - swapping the compact
    separators for json.dumps defaults leaves those assertions green.
    """
    assert table_sha256(build_elements(registry.get("c5"))) == (
        "b723fa5e2b184224d90df97d3c1a6a3d85d675e65cf3d30573b4e64d943d81cc"
    )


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
