"""Tests for the exception hierarchy and group-closure enforcement."""

import numpy as np
import pytest

from gdg.bench.errors import (
    GdgError,
    GroupNotClosedError,
    RendererError,
    TaskFileError,
    UnknownGroupError,
)


def test_all_errors_share_a_base():
    for cls in (UnknownGroupError, GroupNotClosedError, TaskFileError, RendererError):
        assert issubclass(cls, GdgError)


def test_unknown_group_lists_suggestions():
    err = UnknownGroupError("s55", suggestions=["s5", "s6"])
    assert "s55" in str(err)
    assert "s5" in str(err)


def test_group_not_closed_names_the_offending_indices():
    err = GroupNotClosedError(group="fake", perm=np.array([9, 9, 9]), left_index=3, right_index=7)
    text = str(err)
    assert "fake" in text
    assert "3" in text and "7" in text


def test_find_permutation_index_raises_when_group_is_not_closed():
    """A non-closed element set must fail loudly, not scan and then raise."""
    from gdg.base_generator import BaseGroupGenerator

    class NotClosed(BaseGroupGenerator):
        def get_group_name(self) -> str:
            return "fake"

        def generate_group(self) -> list[np.ndarray]:
            # Missing the products, so this set is not closed.
            return [np.array([0, 1, 2]), np.array([1, 2, 0])]

    gen = NotClosed()
    gen.load_elements()
    assert gen.find_permutation_index(np.array([1, 2, 0])) == 1
    with pytest.raises(GroupNotClosedError):
        gen.find_permutation_index(np.array([2, 0, 1]))
