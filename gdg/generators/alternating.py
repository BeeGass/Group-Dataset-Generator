"""Generator for alternating groups A_n."""

from itertools import permutations

import numpy as np

__all__ = ["AlternatingGroupGenerator"]


class AlternatingGroupGenerator:
    """Enumerates the alternating group A_n."""

    def __init__(self, n: int) -> None:
        """Initialise for degree ``n``.

        Args:
            n: Number of points the group acts on.

        Raises:
            ValueError: If ``n`` is less than 3.
        """
        if n < 3:
            raise ValueError(f"n must be at least 3 for alternating groups, got {n}")
        self.n = n

    def get_group_name(self) -> str:
        """Return the family name."""
        return "alternating"

    def _parity(self, perm: tuple[int, ...]) -> int:
        """Return the parity of a permutation.

        Args:
            perm: A permutation in one-line notation.

        Returns:
            ``0`` if the permutation is even, ``1`` if it is odd.
        """
        n = len(perm)
        inversions = 0
        for i in range(n):
            for j in range(i + 1, n):
                if perm[i] > perm[j]:
                    inversions += 1
        return inversions % 2

    def generate_group(self) -> list[np.ndarray]:
        """Enumerate the even permutations of ``n`` points.

        Element ordering is `itertools.permutations` order restricted to the
        even permutations, and is part of the public contract: published targets
        are indices into this list.

        Returns:
            All ``n! / 2`` even permutations in one-line notation.
        """
        return [np.array(perm) for perm in permutations(range(self.n)) if self._parity(perm) == 0]
