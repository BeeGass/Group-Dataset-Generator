"""Generator for cyclic groups C_n."""

import numpy as np

__all__ = ["CyclicGroupGenerator"]


class CyclicGroupGenerator:
    """Enumerates the cyclic group C_n as permutations on ``n`` points."""

    def __init__(self, n: int) -> None:
        """Initialise for order ``n``.

        Args:
            n: Order of the group, and the number of points it acts on.

        Raises:
            ValueError: If ``n`` is not positive.
        """
        if n < 1:
            raise ValueError(f"n must be positive, got {n}")
        self.n = n

    def get_group_name(self) -> str:
        """Return the family name."""
        return "cyclic"

    def generate_group(self) -> list[np.ndarray]:
        """Enumerate the powers of the basic ``n``-cycle.

        Element ``k`` is the ``k``-th power of ``(0 1 ... n-1)``. This ordering
        is part of the public contract: published targets are indices into this
        list.

        Returns:
            All ``n`` elements in one-line notation.
        """
        n = self.n
        return [np.array([(i + k) % n for i in range(n)]) for k in range(n)]
