"""Tests for the group registry."""

import pytest

from gdg.bench import registry
from gdg.bench.errors import UnknownGroupError


def test_registry_has_94_groups() -> None:
    assert len(registry.REGISTRY) == 94


def test_complexity_split_is_72_22() -> None:
    """The docs claim 58/36; the correct split is 72/22. See spec 2.9."""
    tc0 = [s for s in registry.REGISTRY.values() if s.solvable]
    nc1 = [s for s in registry.REGISTRY.values() if not s.solvable]
    assert len(tc0) == 72
    assert len(nc1) == 22


def test_names_match_the_published_group_directories() -> None:
    expected = {
        *(f"s{n}" for n in range(3, 10)),
        *(f"a{n}" for n in range(3, 10)),
        *(f"c{n}" for n in range(2, 31)),
        *(f"d{n}" for n in range(3, 21)),
        "v4",
        "q8",
        "q16",
        "q32",
        *(f"z2_{k}" for k in range(1, 6)),
        *(f"z3_{k}" for k in range(1, 5)),
        *(f"z5_{k}" for k in range(1, 5)),
        "f20",
        "f21",
        "psl2_2",
        "psl2_3",
        "psl2_4",
        "psl2_5",
        "psl2_7",
        "psl2_8",
        "psl2_9",
        "psl2_11",
        "psl3_2",
        "psl3_3",
        "psl3_4",
        "psl3_5",
        "m11",
        "m12",
    }
    assert set(registry.REGISTRY) == expected


def test_known_solvability_assignments() -> None:
    assert registry.get("s4").solvable is True
    assert registry.get("s5").solvable is False
    assert registry.get("a4").solvable is True
    assert registry.get("a5").solvable is False
    assert registry.get("psl2_3").solvable is True  # isomorphic to A4
    assert registry.get("psl2_4").solvable is False  # isomorphic to A5
    assert registry.get("m11").solvable is False
    assert registry.get("c30").solvable is True


def test_group_spec_is_hashable_and_usable_in_sets() -> None:
    """Frozen value types must be hashable; params holds a dict, so this needs
    field(hash=False) rather than being free."""
    s5, a5 = registry.get("s5"), registry.get("a5")
    assert hash(s5) == hash(registry.get("s5"))
    assert len({s5, a5, registry.get("s5")}) == 2
    assert {s5: "x"}[registry.get("s5")] == "x"
    assert s5 == registry.get("s5")
    assert s5 != a5


def test_complexity_class_strings() -> None:
    assert registry.get("c5").complexity_class == "tc0"
    assert registry.get("s5").complexity_class == "nc1"


def test_get_unknown_group_suggests_near_matches() -> None:
    with pytest.raises(UnknownGroupError) as exc:
        registry.get("s55")
    assert "s5" in str(exc.value)


def test_select_by_class() -> None:
    assert len(registry.select(complexity_class="nc1")) == 22


def test_resolve_selectors() -> None:
    assert [s.name for s in registry.resolve("s5")] == ["s5"]
    assert len(registry.resolve("all")) == 94
    assert len(registry.resolve("tc0")) == 72
    assert len(registry.resolve("nc1")) == 22


def test_resolve_rejects_garbage() -> None:
    with pytest.raises(UnknownGroupError):
        registry.resolve("nonsense")
