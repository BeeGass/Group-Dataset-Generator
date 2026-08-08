"""Tests for the group registry.

The registry is hand-authored data, so these tests are written to fail loudly if
any of it is corrupted: the full solvable and non-solvable name sets are spelled
out rather than counted, and every group's family and params are asserted, since
those are what Task 4 feeds straight into the generator constructors.

Order and degree come from ``group_table.json``, which Task 4 generates. Tests
that need degrees patch the loader in memory rather than creating that file.
"""

from pathlib import Path
from unittest import mock

import pytest

from gdg.bench import registry
from gdg.bench.errors import UnknownGroupError

# The 72 solvable (TC0) groups, spelled out. The docs claim a 58/36 split; the
# correct one is 72/22. See spec 2.9.
SOLVABLE_NAMES = {
    # symmetric: S3 and S4 only
    "s3",
    "s4",
    # alternating: A3 and A4 only
    "a3",
    "a4",
    # cyclic
    "c2",
    "c3",
    "c4",
    "c5",
    "c6",
    "c7",
    "c8",
    "c9",
    "c10",
    "c11",
    "c12",
    "c13",
    "c14",
    "c15",
    "c16",
    "c17",
    "c18",
    "c19",
    "c20",
    "c21",
    "c22",
    "c23",
    "c24",
    "c25",
    "c26",
    "c27",
    "c28",
    "c29",
    "c30",
    # dihedral
    "d3",
    "d4",
    "d5",
    "d6",
    "d7",
    "d8",
    "d9",
    "d10",
    "d11",
    "d12",
    "d13",
    "d14",
    "d15",
    "d16",
    "d17",
    "d18",
    "d19",
    "d20",
    # Klein four-group and the quaternion 2-groups
    "v4",
    "q8",
    "q16",
    "q32",
    # elementary abelian
    "z2_1",
    "z2_2",
    "z2_3",
    "z2_4",
    "z2_5",
    "z3_1",
    "z3_2",
    "z3_3",
    "z3_4",
    "z5_1",
    "z5_2",
    "z5_3",
    "z5_4",
    # Frobenius
    "f20",
    "f21",
    # PSL(2,2) = S3 and PSL(2,3) = A4 are the only solvable PSLs
    "psl2_2",
    "psl2_3",
}

# The 22 non-solvable (NC1) groups, spelled out.
NON_SOLVABLE_NAMES = {
    # symmetric: S5 and above
    "s5",
    "s6",
    "s7",
    "s8",
    "s9",
    # alternating: A5 and above are simple
    "a5",
    "a6",
    "a7",
    "a8",
    "a9",
    # PSL(2,q) for q >= 4 is simple
    "psl2_4",
    "psl2_5",
    "psl2_7",
    "psl2_8",
    "psl2_9",
    "psl2_11",
    # every PSL(3,q) here is simple
    "psl3_2",
    "psl3_3",
    "psl3_4",
    "psl3_5",
    # sporadic simple
    "m11",
    "m12",
}

# The param keys each family's generator expects. Task 4 passes **spec.params
# straight into these constructors, so a wrong key surfaces there as a KeyError
# far from its cause.
FAMILY_PARAM_KEYS = {
    "symmetric": ["n"],
    "alternating": ["n"],
    "cyclic": ["n"],
    "dihedral": ["n"],
    "frobenius": ["n"],
    "mathieu": ["n"],
    "quaternion": ["k"],
    "elementary_abelian": ["k", "p"],
    "psl": ["dim", "q"],
    "klein": [],
}

_NAME_PREFIX_FAMILIES = {
    "s": "symmetric",
    "a": "alternating",
    "c": "cyclic",
    "d": "dihedral",
    "q": "quaternion",
    "f": "frobenius",
    "m": "mathieu",
}


def _expected_family(name: str) -> str:
    """Derive the family from a group name.

    The registry maps family and params to a name; this inverts that, so the
    assertion is not just a restatement of the construction.
    """
    if name == "v4":
        return "klein"
    if name.startswith("psl"):
        return "psl"
    if name.startswith("z"):
        return "elementary_abelian"
    return _NAME_PREFIX_FAMILIES[name[0]]


def _expected_params(name: str) -> dict[str, int]:
    """Derive the generator parameters from a group name.

    Inverting the name catches a wrong *value* as well as a wrong key, e.g.
    ``s6`` carrying ``{"n": 5}``, which would silently build S5 under the s6
    label in Task 4.
    """
    if name == "v4":
        return {}
    if name.startswith("psl"):
        dim, q = name[3:].split("_")
        return {"dim": int(dim), "q": int(q)}
    if name.startswith("z"):
        p, k = name[1:].split("_")
        return {"p": int(p), "k": int(k)}
    if name.startswith("q"):
        # q8 -> k=3, q16 -> k=4, q32 -> k=5.
        return {"k": int(name[1:]).bit_length() - 1}
    return {"n": int(name[1:])}


def _fake_table(overrides: dict[str, int]) -> dict[str, dict[str, int]]:
    """Build a synthetic order/degree table for in-memory patching.

    The values are invented, not real group data. Every group gets a unique
    degree so it forms no cohort, and ``overrides`` then deliberately collides
    the few groups a test cares about.
    """
    table = {
        name: {"order": 1, "degree": 1000 + i} for i, name in enumerate(sorted(registry.REGISTRY))
    }
    for name, degree in overrides.items():
        table[name]["degree"] = degree
    return table


# Degrees 5 (two solvable, two not), 11 (both non-solvable) and 2 (both
# solvable). Only degree 5 should form a cohort.
_DEGREE_OVERRIDES = {
    "s5": 5,
    "a5": 5,
    "c5": 5,
    "d5": 5,
    "m11": 11,
    "m12": 11,
    "c2": 2,
    "c3": 2,
}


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


def test_solvable_names_are_exactly_the_tc0_set() -> None:
    """Asserting the set, not the count, so a solvability swap cannot hide."""
    assert {s.name for s in registry.REGISTRY.values() if s.solvable} == SOLVABLE_NAMES


def test_non_solvable_names_are_exactly_the_nc1_set() -> None:
    """Asserting the set, not the count, so a solvability swap cannot hide."""
    assert {s.name for s in registry.REGISTRY.values() if not s.solvable} == NON_SOLVABLE_NAMES


def test_solvable_and_non_solvable_sets_partition_the_registry() -> None:
    """Every registry group is in exactly one of the two expected sets.

    Asserted per group against the registry rather than as a relation between
    the two test constants (their disjointness alone says nothing about
    production code).
    """
    for spec in registry.REGISTRY.values():
        assert (spec.name in SOLVABLE_NAMES) != (spec.name in NON_SOLVABLE_NAMES), spec.name
    assert set(registry.REGISTRY) == SOLVABLE_NAMES | NON_SOLVABLE_NAMES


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


def test_every_family_is_known_and_all_ten_appear() -> None:
    found = {s.family for s in registry.REGISTRY.values()}
    assert found == set(FAMILY_PARAM_KEYS)


def test_param_keys_match_the_family_contract() -> None:
    """Every group's param keys must match what its family's generator takes."""
    for name, spec in sorted(registry.REGISTRY.items()):
        assert sorted(spec.params) == FAMILY_PARAM_KEYS[spec.family], name


def test_family_and_params_match_the_group_name() -> None:
    """Invert each name back to its family and params and compare."""
    for name, spec in sorted(registry.REGISTRY.items()):
        assert spec.family == _expected_family(name), name
        assert dict(spec.params) == _expected_params(name), name


# A test asserting `spec.name == key` for REGISTRY items was removed here:
# the registry is built as `{spec.name: spec}`, so the key is derived from the
# exact value the assertion compared it against and the test could not fail.
# The real hazard a name mix-up creates - two specs colliding on one name and
# one silently vanishing - is caught by the exact-name-set tests above, which
# pin all 94 names individually.


def test_get_unknown_group_suggests_near_matches() -> None:
    with pytest.raises(UnknownGroupError) as exc:
        registry.get("s55")
    assert "s5" in str(exc.value)


def test_select_by_class() -> None:
    assert len(registry.select(complexity_class="nc1")) == 22


def test_select_by_family() -> None:
    assert [s.name for s in registry.select(family="mathieu")] == ["m11", "m12"]
    assert [s.name for s in registry.select(family="klein")] == ["v4"]
    assert {s.name for s in registry.select(family="psl")} == {
        n for n in registry.REGISTRY if n.startswith("psl")
    }


def test_select_combines_filters() -> None:
    assert [s.name for s in registry.select(family="psl", complexity_class="tc0")] == [
        "psl2_2",
        "psl2_3",
    ]


def test_resolve_expands_selectors() -> None:
    assert [s.name for s in registry.resolve("s5")] == ["s5"]
    assert len(registry.resolve("all")) == 94
    assert len(registry.resolve("tc0")) == 72
    assert len(registry.resolve("nc1")) == 22


def test_resolve_is_case_insensitive_and_strips_whitespace() -> None:
    """The legacy generate_all.parse_group_spec lowercased its input; dropping
    that would regress anyone typing group names by hand."""
    assert [s.name for s in registry.resolve("S5")] == ["s5"]
    assert [s.name for s in registry.resolve("  s5  ")] == ["s5"]
    assert len(registry.resolve("TC0")) == 72
    assert len(registry.resolve("ALL")) == 94


def test_resolve_rejects_garbage() -> None:
    with pytest.raises(UnknownGroupError):
        registry.resolve("nonsense")


def test_selectors_deduplicates_across_overlapping_selectors() -> None:
    """s5 is already in nc1, so asking for both must not list it twice."""
    result = [s.name for s in registry.selectors(["s5", "nc1"])]
    assert len(result) == 22
    assert result.count("s5") == 1
    assert result == sorted(result)


def test_selectors_combines_multiple_and_orders_by_name() -> None:
    assert [s.name for s in registry.selectors(["m12", "a5", "c5"])] == ["a5", "c5", "m12"]


def test_selectors_deduplicates_case_variants() -> None:
    assert [s.name for s in registry.selectors(["S5", "s5", " s5 "])] == ["s5"]


def test_selectors_on_empty_input_returns_nothing() -> None:
    assert registry.selectors([]) == []


def test_selectors_propagates_unknown_names() -> None:
    with pytest.raises(UnknownGroupError):
        registry.selectors(["s5", "nonsense"])


def test_missing_table_raises_with_a_regeneration_hint() -> None:
    """.order and .degree must fail loudly rather than return a guessed value."""
    registry._table.cache_clear()
    try:
        with (
            mock.patch.object(registry, "_TABLE_PATH", Path("/nonexistent/group_table.json")),
            pytest.raises(RuntimeError, match="build_group_table"),
        ):
            _ = registry.get("s5").order
    finally:
        registry._table.cache_clear()


def test_cohorts_pairs_only_degrees_spanning_both_classes() -> None:
    """Degrees with a single complexity class carry no TC0-vs-NC1 contrast."""
    with mock.patch.object(registry, "_table", lambda: _fake_table(_DEGREE_OVERRIDES)):
        found = registry.cohorts()
        assert list(found) == [5]
        cohort = found[5]
        assert cohort.degree == 5
        assert [s.name for s in cohort.solvable] == ["c5", "d5"]
        assert [s.name for s in cohort.non_solvable] == ["a5", "s5"]


def test_select_by_degree() -> None:
    with mock.patch.object(registry, "_table", lambda: _fake_table(_DEGREE_OVERRIDES)):
        assert [s.name for s in registry.select(degree=5)] == ["a5", "c5", "d5", "s5"]
        assert [s.name for s in registry.select(degree=5, complexity_class="nc1")] == ["a5", "s5"]
        assert [s.name for s in registry.select(degree=11)] == ["m11", "m12"]


def test_resolve_degree_cohort() -> None:
    with mock.patch.object(registry, "_table", lambda: _fake_table(_DEGREE_OVERRIDES)):
        assert [s.name for s in registry.resolve("degree5")] == ["a5", "c5", "d5", "s5"]
        assert [s.name for s in registry.resolve("DEGREE5")] == ["a5", "c5", "d5", "s5"]


def test_resolve_unmatched_degree_suggests_available_cohorts() -> None:
    """'unknown group degree11' reads as 'no such degree'; the real reason is
    that degree 11 has no solvable member to contrast against."""
    with mock.patch.object(registry, "_table", lambda: _fake_table(_DEGREE_OVERRIDES)):
        with pytest.raises(UnknownGroupError) as exc:
            registry.resolve("degree11")
        assert exc.value.suggestions == ("degree5",)
        assert "degree5" in str(exc.value)


def test_resolve_non_numeric_degree_suffix_falls_through_to_name_lookup() -> None:
    with pytest.raises(UnknownGroupError) as exc:
        registry.resolve("degreeX")
    assert exc.value.name == "degreex"


# ---------------------------------------------------------------------------
# Isomorphic duplicates: the documented map must be exactly right
# ---------------------------------------------------------------------------


def _table_set(name: str) -> frozenset[tuple[int, ...]]:
    from gdg.bench.groups import build_elements

    return frozenset(tuple(int(x) for x in perm) for perm in build_elements(registry.get(name)))


def _spectrum(name: str) -> dict[int, int]:
    from collections import Counter

    from gdg.bench.groups import build_elements

    counts: Counter[int] = Counter()
    for perm in build_elements(registry.get(name)):
        degree = len(perm)
        current = perm
        order = 1
        while not all(int(current[i]) == i for i in range(degree)):
            current = current[perm]
            order += 1
        counts[order] += 1
    return dict(counts)


def test_same_permutation_group_clusters_are_equal_as_sets() -> None:
    """Every documented cluster really is one subgroup under several names."""
    for cluster in registry.SAME_PERMUTATION_GROUP:
        names = sorted(cluster)
        reference = _table_set(names[0])
        for name in names[1:]:
            assert _table_set(name) == reference, (
                f"{name} is documented as the same permutation group as {names[0]} "
                f"but their element sets differ"
            )


def test_no_same_permutation_duplicates_are_undocumented() -> None:
    """Scan every equal-(order, degree) cluster for unlisted duplicates.

    Two configs can only be the same permutation group if they share order and
    degree, so this scan is complete. It is what caught nothing being said
    about a5 == psl2_4 before the map existed, and it is what fails if a
    future generator change silently collapses two configs into one group -
    the defective quaternion generator did exactly that (q8 was d4's abstract
    duplicate) until 2026-08.
    """
    by_shape: dict[tuple[int, int], list[str]] = {}
    for name, spec in registry.REGISTRY.items():
        by_shape.setdefault((spec.order, spec.degree), []).append(name)

    documented = {frozenset(cluster) for cluster in registry.SAME_PERMUTATION_GROUP}
    found: set[frozenset[str]] = set()
    for names in by_shape.values():
        if len(names) < 2:
            continue
        sets = {name: _table_set(name) for name in names}
        for index, left in enumerate(names):
            for right in names[index + 1 :]:
                if sets[left] == sets[right]:
                    cluster = next(
                        (c for c in documented if left in c and right in c),
                        None,
                    )
                    assert cluster is not None, (
                        f"{left} and {right} are the same permutation group but no "
                        f"SAME_PERMUTATION_GROUP cluster documents it"
                    )
                    found.add(cluster)

    assert found == documented, (
        f"documented clusters not observed in the registry: "
        f"{sorted(sorted(c) for c in documented - found)}"
    )


def test_isomorphism_classes_are_consistent() -> None:
    """Necessary conditions for every documented abstract-isomorphism class.

    Same order and same element-order spectrum do not prove isomorphism in
    general, but a violation disproves it, and the specific classes here are
    classical facts (PSL(2,4) = PSL(2,5) = A5, PSL(2,9) = A6, PSL(3,2) =
    PSL(2,7)). Every same-set cluster must also appear inside some class.
    """
    for cluster in registry.ISOMORPHISM_CLASSES:
        names = sorted(cluster)
        reference_order = registry.get(names[0]).order
        reference_spectrum = _spectrum(names[0])
        for name in names[1:]:
            assert registry.get(name).order == reference_order, cluster
            assert _spectrum(name) == reference_spectrum, (
                f"{name} and {names[0]} are documented as isomorphic but their "
                f"element-order spectra differ"
            )

    classes = list(map(frozenset, registry.ISOMORPHISM_CLASSES))
    for same in registry.SAME_PERMUTATION_GROUP:
        assert any(same <= cls for cls in classes), (
            f"{sorted(same)} is the same permutation group but no isomorphism class contains it"
        )


def test_quaternion_configs_duplicate_nothing() -> None:
    """The 2026-08 fix's structural consequence, pinned from the registry side.

    The defective generator made q8/q16/q32 abstract duplicates of d4/d8/d16
    (identical element-order spectra). True generalized quaternion groups have
    exactly one involution, dihedral groups of the same order have 2^(k-1)+1,
    so the spectra must now differ - and no isomorphism class may list them.
    """
    for quaternion, dihedral in (("q8", "d4"), ("q16", "d8"), ("q32", "d16")):
        assert _spectrum(quaternion) != _spectrum(dihedral)
        assert _spectrum(quaternion)[2] == 1
        for cluster in registry.ISOMORPHISM_CLASSES:
            assert quaternion not in cluster
