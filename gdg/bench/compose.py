"""Permutation composition: the single definition of this package's convention.

For an input sequence ``[p_1, p_2, ..., p_n]`` the composed result is::

    result = p_1 . p_2 . ... . p_n

read with the standard function-composition meaning, so that::

    result(x) = p_1(p_2(...p_n(x)...))

**The last element listed acts on the point first.** Permutations are stored in
one-line notation, so ``p[i]`` is the image of ``i``.

This module is the only place in the package that composes permutations. Every
other module delegates here so that the convention and its documentation cannot
drift apart.

Example:
    In S_3 with ``a = (0 1 2)`` and ``b = (0 1)``:

    >>> import numpy as np
    >>> a = np.array([1, 2, 0])
    >>> b = np.array([1, 0, 2])
    >>> compose_sequence([a, b], degree=3).tolist()
    [2, 1, 0]
    >>> compose_sequence([b, a], degree=3).tolist()
    [0, 2, 1]

    The results differ, so this example distinguishes the two conventions.
    Reading the first: ``b(0) = 1``, then ``a(1) = 2``, giving ``result(0) = 2``.
"""

from collections.abc import Sequence

import numpy as np

__all__ = ["compose_sequence", "identity"]


def identity(degree: int) -> np.ndarray:
    """Return the identity permutation on ``degree`` points.

    Args:
        degree: Number of points the permutation acts on.

    Returns:
        The array ``[0, 1, ..., degree - 1]``.
    """
    return np.arange(degree, dtype=np.int64)


def compose_sequence(perms: Sequence[np.ndarray], degree: int) -> np.ndarray:
    """Compose a sequence of permutations left to right.

    Args:
        perms: Permutations in one-line notation, each of length ``degree``.
        degree: Number of points the permutations act on.

    Returns:
        The composed permutation ``p_1 . p_2 . ... . p_n``, meaning the last
        element of ``perms`` acts on the point first.

    Raises:
        ValueError: If any permutation length differs from ``degree``.
    """
    result = identity(degree)
    for position, perm in enumerate(perms):
        if len(perm) != degree:
            raise ValueError(
                f"permutation at position {position} has length {len(perm)}, "
                f"expected degree {degree}"
            )
        result = result[perm]
    return result
