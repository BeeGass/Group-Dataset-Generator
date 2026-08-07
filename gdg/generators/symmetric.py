"""Generator for symmetric groups S_n."""

from itertools import permutations

import numpy as np

__all__ = ["SymmetricGroupGenerator"]


class SymmetricGroupGenerator:
    """Enumerates the symmetric group S_n."""

    def __init__(self, n: int) -> None:
        """Initialise for degree ``n``.

        Args:
            n: Number of points the group acts on.

        Raises:
            ValueError: If ``n`` is not positive.
        """
        if n < 1:
            raise ValueError(f"n must be positive, got {n}")
        self.n = n

    def get_group_name(self) -> str:
        """Return the family name."""
        return "symmetric"

    def generate_group(self) -> list[np.ndarray]:
        """Enumerate all permutations of ``n`` points.

        Element ordering is `itertools.permutations` order and is part of the
        public contract: published targets are indices into this list.

        Returns:
            All ``n!`` permutations in one-line notation.
        """
        return [np.asarray(perm, dtype=np.int64) for perm in permutations(range(self.n))]
