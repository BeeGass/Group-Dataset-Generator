"""Operations on a group's element table.

These are functions, not methods: they act on an element list and its reverse
index, and have nothing to do with how those elements were produced.
"""

from collections.abc import Mapping, Sequence

import numpy as np

from gdg.bench.compose import compose_sequence
from gdg.bench.errors import GroupNotClosedError

__all__ = ["build_index", "compose_indices", "find_index"]


def build_index(elements: Sequence[np.ndarray]) -> dict[tuple[int, ...], int]:
    """Build the reverse lookup from permutation to index.

    Args:
        elements: Group elements in canonical order.

    Returns:
        A mapping from one-line-notation tuple to index.
    """
    return {tuple(int(x) for x in perm): i for i, perm in enumerate(elements)}


def find_index(index: Mapping[tuple[int, ...], int], perm: np.ndarray, group: str) -> int:
    """Look up a permutation's index in the element table.

    Args:
        index: Reverse lookup from :func:`build_index`.
        perm: A permutation in one-line notation.
        group: Group name, used only for the error message.

    Returns:
        The element's index.

    Raises:
        GroupNotClosedError: If the permutation is not in the element set.
    """
    key = tuple(int(x) for x in perm)
    try:
        return index[key]
    except KeyError:
        raise GroupNotClosedError(group, perm) from None


def compose_indices(
    elements: Sequence[np.ndarray],
    index: Mapping[tuple[int, ...], int],
    left: int,
    right: int,
    group: str,
) -> int:
    """Compose two elements by index and return the resulting index.

    Args:
        elements: Group elements in canonical order.
        index: Reverse lookup from :func:`build_index`.
        left: Index of the first element in the sequence.
        right: Index of the second element in the sequence.
        group: Group name, used only for the error message.

    Returns:
        Index of ``elements[left] . elements[right]``, composed so that the
        right operand acts on the point first.

    Raises:
        IndexError: If either index is outside ``range(len(elements))``.
            Checked explicitly because Python's negative indexing would
            otherwise wrap a bad index into a plausible wrong answer.
        GroupNotClosedError: If the product is outside the element set.
    """
    size = len(elements)
    for label, value in (("left", left), ("right", right)):
        if not 0 <= value < size:
            raise IndexError(
                f"{label} index {value} out of range for group {group!r} with {size} elements"
            )
    degree = len(elements[0])
    product = compose_sequence([elements[left], elements[right]], degree)
    key = tuple(int(x) for x in product)
    try:
        return index[key]
    except KeyError:
        raise GroupNotClosedError(group, product, left_index=left, right_index=right) from None
