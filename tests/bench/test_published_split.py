"""Regression tests against the published v1 dataset.

Every published ``target`` is an index into that group's ``permutation_map``,
and that map must in turn be exactly what the generators construct. These tests
recompute the targets from the published permutations and require an exact
match, which makes both the composition convention and the element ordering
falsifiable against the shipped artifact rather than against current behaviour.

Marked ``network`` and ``slow``: they download from huggingface.co. Run with::

    pytest tests/bench/test_published_split.py -m network
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, TypedDict

import numpy as np
import pytest

from gdg.bench import registry
from gdg.bench.compose import compose_sequence
from gdg.bench.groups import build_elements

if TYPE_CHECKING:
    import pyarrow as pa

REPO = "BeeGass/Group-Theory-Collection"
# The v1 revision these regression tests are written against. Pinned on
# purpose: without it, hf_hub_download follows the repo HEAD, so the moment a
# v2 is uploaded every test in this module silently swaps its ground truth to
# the artifact it is supposed to be checking the code against. Bump this only
# together with a deliberate re-baselining of the expectations below.
REVISION = "878908af8299019d3fe0a2cc180af576e011f465"
ROWS = 300

pytestmark = [pytest.mark.network, pytest.mark.slow]


class PublishedMetadata(TypedDict):
    """The ``metadata.json`` fields these tests read.

    Attributes:
        group_order: Number of elements in the published group.
        group_degree: Number of points the published permutations act on.
        permutation_map: Element index, as a decimal string, to one-line
            notation. Published targets are keys of this mapping.
    """

    group_order: int
    group_degree: int
    permutation_map: dict[str, list[int]]


def _published(group: str) -> tuple[PublishedMetadata, pa.Table]:
    """Download a group's published metadata and test split.

    Imports are local so that collecting this module stays cheap on runs that
    deselect the ``network`` marker.

    Args:
        group: Registry group name, e.g. ``"s5"``.

    Returns:
        The parsed ``metadata.json`` and the test split as an Arrow table.
    """
    import pyarrow as pa
    from huggingface_hub import hf_hub_download

    meta_path = hf_hub_download(
        REPO, f"data/{group}/metadata.json", repo_type="dataset", revision=REVISION
    )
    metadata: PublishedMetadata = json.loads(Path(meta_path).read_text(encoding="utf-8"))

    arrow_path = hf_hub_download(
        REPO,
        f"data/{group}/test/data-00000-of-00001.arrow",
        repo_type="dataset",
        revision=REVISION,
    )
    with pa.memory_map(arrow_path, "rb") as source:
        try:
            table = pa.ipc.open_stream(source).read_all()
        except pa.ArrowInvalid:
            source.seek(0)
            table = pa.ipc.open_file(source).read_all()
    return metadata, table


def _match_counts(group: str) -> tuple[int, int, int]:
    """Recompute published targets under both composition conventions.

    Nothing here reads element ordering from our generators: the permutations
    come from the published ``permutation_map``, so the only thing under test is
    the composition order itself.

    Args:
        group: Registry group name, e.g. ``"s5"``.

    Returns:
        ``(rows, ours, backwards)``: the number of rows checked, how many
        targets :func:`~gdg.bench.compose.compose_sequence` reproduces, and how
        many the reversed convention reproduces.
    """
    metadata, table = _published(group)
    perms = {
        int(index): np.asarray(perm, dtype=np.int64)
        for index, perm in metadata["permutation_map"].items()
    }
    degree = metadata["group_degree"]

    sequences: list[str] = table.column("input_sequence").slice(0, ROWS).to_pylist()
    targets: list[str] = table.column("target").slice(0, ROWS).to_pylist()

    ours = 0
    backwards_matches = 0
    for sequence, target in zip(sequences, targets, strict=True):
        ids = [int(x) for x in sequence.split()]
        expected = perms[int(target)]

        if np.array_equal(compose_sequence([perms[i] for i in ids], degree), expected):
            ours += 1

        # The reversed convention, spelled out rather than delegated so that
        # flipping compose_sequence cannot flip both sides of the comparison at
        # once. In one-line notation `a[b]` is the map x -> a(b(x)), so folding
        # left to right from the identity builds p_n . ... . p_1: the FIRST
        # element listed acts on the point first. That is the order the
        # documentation used to claim.
        backwards = np.arange(degree)
        for i in ids:
            backwards = perms[i][backwards]
        if np.array_equal(backwards, expected):
            backwards_matches += 1

    return len(sequences), ours, backwards_matches


@pytest.mark.parametrize("group", ["s5", "a5", "m11"])
def test_published_targets_match_our_convention(group: str) -> None:
    """Published targets must reproduce exactly, and only under our order."""
    rows, ours, backwards = _match_counts(group)
    assert rows == ROWS
    assert ours == ROWS, f"{group}: only {ours}/{rows} matched"
    assert backwards < ROWS // 2, (
        f"{group}: the reversed convention matched {backwards}/{rows}; this test "
        f"is not discriminating"
    )


def test_abelian_control_matches_both_conventions() -> None:
    """c5 is abelian, so both orders agree. Confirms the test can tell them apart."""
    rows, ours, backwards = _match_counts("c5")
    assert rows == ROWS
    assert ours == rows
    assert backwards == rows


# psl2_4, psl2_8, psl2_9 and psl3_4 are deliberately absent: Task 5 corrected
# their enumeration, so their v1 published targets are void by design.
#
# psl2_2 is here for a specific reason. It is the one set-materialised group
# whose golden hash in tests/generators/test_element_ordering.py cannot detect
# reordering: its 6 elements of degree 3 land in a 32-slot CPython set table in
# 6 distinct slots with no collisions, so iteration order is hash(tuple) & 31
# and is independent of insertion order. That is measured, not assumed, and
# exhaustively so: inserting the 6 tuples in all 720 possible orders yields one
# single iteration order. The hash therefore pins psl2_2's element set but not
# its order. Comparing against the published permutation_map is a different
# mechanism and does pin the order, so this is where psl2_2's `n == 1` ordering
# is actually guarded.
@pytest.mark.parametrize("group", ["s5", "a5", "c5", "m11", "f20", "psl2_2", "psl2_7"])
def test_our_generators_reproduce_the_published_permutation_map(group: str) -> None:
    """Element ordering must be unchanged, or every published target breaks.

    ``m11``, ``f20``, ``psl2_2`` and ``psl2_7`` are the important cases: those
    families materialise their elements from a Python set, so their ordering is
    set-iteration order rather than an explicit sort.
    ``tests/generators/test_element_ordering.py`` pins that ordering against a
    golden hash, but only against current behaviour. This test is the only place
    the ordering is checked against the actually published artifact, which is
    what makes the "reproduces the published ordering" claim in those
    generators' docstrings falsifiable. ``s5`` (itertools order) and ``c5``
    (constructed directly) are controls.
    """
    metadata, _ = _published(group)
    permutation_map = metadata["permutation_map"]
    published = [
        [int(x) for x in permutation_map[str(index)]] for index in range(len(permutation_map))
    ]
    ours = [[int(x) for x in perm] for perm in build_elements(registry.get(group))]
    assert ours == published, f"{group}: element ordering no longer matches the published map"


@pytest.mark.parametrize("group", ["s5", "a5", "c5", "m11"])
def test_registry_order_and_degree_match_published_metadata(group: str) -> None:
    """The generated group table must agree with what was actually published."""
    metadata, _ = _published(group)
    spec = registry.get(group)
    assert spec.order == metadata["group_order"], group
    assert spec.degree == metadata["group_degree"], group
