"""Generator for dihedral groups D_n."""

import numpy as np

__all__ = ["DihedralGroupGenerator"]


class DihedralGroupGenerator:
    """Enumerates the dihedral group D_n, the symmetries of a regular n-gon."""

    def __init__(self, n: int) -> None:
        """Initialise for a regular ``n``-gon.

        Args:
            n: Number of vertices of the polygon.

        Raises:
            ValueError: If ``n`` is less than 3.
        """
        if n < 3:
            raise ValueError(f"n must be at least 3 for dihedral groups, got {n}")
        self.n = n

    def get_group_name(self) -> str:
        """Return the family name."""
        return "dihedral"

    def generate_group(self) -> list[np.ndarray]:
        """Enumerate the ``n`` rotations followed by the ``n`` reflections.

        Rotations come first, in increasing order of angle, then reflections.
        This ordering is part of the public contract: published targets are
        indices into this list.

        Returns:
            All ``2n`` elements in one-line notation.
        """
        n = self.n
        perms = []

        # n rotations
        for k in range(n):
            # Rotation by k * (360/n) degrees
            perm = np.array([(i + k) % n for i in range(n)])
            perms.append(perm)

        # n reflections
        for k in range(n):
            # Reflection followed by rotation by k positions
            perm = np.array([(k - i) % n for i in range(n)])
            perms.append(perm)

        return perms
