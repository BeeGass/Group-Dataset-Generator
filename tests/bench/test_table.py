"""Tests for element-table operations."""

import numpy as np
import pytest

from gdg.bench.errors import GroupNotClosedError
from gdg.bench.table import build_index, compose_indices, find_index

# S3 in one-line notation. Closed under composition.
S3 = [
    np.array([0, 1, 2]),
    np.array([0, 2, 1]),
    np.array([1, 0, 2]),
    np.array([1, 2, 0]),
    np.array([2, 0, 1]),
    np.array([2, 1, 0]),
]

# Missing the products, so this set is NOT closed.
NOT_CLOSED = [np.array([0, 1, 2]), np.array([1, 2, 0])]


def test_build_index_round_trips() -> None:
    index = build_index(S3)
    for i, perm in enumerate(S3):
        assert index[tuple(int(x) for x in perm)] == i


def test_find_index_locates_every_element() -> None:
    index = build_index(S3)
    for i, perm in enumerate(S3):
        assert find_index(index, perm, "s3") == i


def test_find_index_raises_when_absent() -> None:
    index = build_index(S3)
    with pytest.raises(GroupNotClosedError) as exc:
        find_index(index, np.array([9, 9, 9]), "s3")
    assert exc.value.left_index is None
    assert exc.value.right_index is None


def test_compose_indices_matches_the_convention() -> None:
    """compose_indices(left, right) must equal elements[left] . elements[right]."""
    index = build_index(S3)
    for left in range(len(S3)):
        for right in range(len(S3)):
            got = compose_indices(S3, index, left, right, "s3")
            expected = S3[left][S3[right]]
            assert np.array_equal(S3[got], expected), (left, right)


def test_compose_indices_identity_is_neutral() -> None:
    index = build_index(S3)
    for i in range(len(S3)):
        assert compose_indices(S3, index, 0, i, "s3") == i
        assert compose_indices(S3, index, i, 0, "s3") == i


def test_compose_indices_is_not_commutative_for_s3() -> None:
    index = build_index(S3)
    assert compose_indices(S3, index, 3, 2, "s3") != compose_indices(S3, index, 2, 3, "s3")


def test_compose_indices_reports_both_operands_when_not_closed() -> None:
    index = build_index(NOT_CLOSED)
    with pytest.raises(GroupNotClosedError) as exc:
        compose_indices(NOT_CLOSED, index, 1, 1, "fake")
    assert exc.value.left_index == 1
    assert exc.value.right_index == 1
    assert exc.value.group == "fake"
    assert "element 1" in str(exc.value)


@pytest.mark.parametrize("left,right", [(-1, 0), (0, -1), (99, 0), (0, 99)])
def test_compose_indices_rejects_out_of_range(left: int, right: int) -> None:
    """Negative indices must not silently wrap around into a wrong answer."""
    index = build_index(S3)
    with pytest.raises(IndexError):
        compose_indices(S3, index, left, right, "s3")
