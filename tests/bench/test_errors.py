"""Tests for the exception hierarchy."""

import numpy as np

from gdg.bench.errors import (
    GdgError,
    GroupNotClosedError,
    RendererError,
    TaskFileError,
    UnknownGroupError,
)


def test_all_errors_share_a_base() -> None:
    for cls in (UnknownGroupError, GroupNotClosedError, TaskFileError, RendererError):
        assert issubclass(cls, GdgError)


def test_unknown_group_lists_suggestions() -> None:
    err = UnknownGroupError("s55", suggestions=["s5", "s6"])
    assert "s55" in str(err)
    assert "s5" in str(err)


def test_unknown_group_without_suggestions_is_still_readable() -> None:
    assert "s55" in str(UnknownGroupError("s55"))


def test_group_not_closed_names_the_offending_indices() -> None:
    err = GroupNotClosedError(group="fake", perm=np.array([9, 9, 9]), left_index=3, right_index=7)
    text = str(err)
    assert "fake" in text
    assert "element 3" in text
    assert "element 7" in text
    assert "[9, 9, 9]" in text


def test_group_not_closed_without_indices_does_not_claim_a_composition() -> None:
    """A direct lookup miss composed nothing; the message must not imply it did."""
    text = str(GroupNotClosedError(group="fake", perm=np.array([9, 9, 9])))
    assert "None" not in text
    assert "composing" not in text
    assert "fake" in text
    assert "[9, 9, 9]" in text
