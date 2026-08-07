"""Generator for the Klein four-group V4."""

import numpy as np

__all__ = ["KleinFourGroupGenerator"]


class KleinFourGroupGenerator:
    """Enumerates the Klein four-group V4 as permutations on four points.

    V4 is Z2 x Z2, the symmetry group of a non-square rectangle. It takes no
    parameters.
    """

    def get_group_name(self) -> str:
        """Return the family name."""
        return "klein"

    def generate_group(self) -> list[np.ndarray]:
        """Enumerate the four elements of V4.

        The ordering is identity, horizontal reflection, vertical reflection,
        180-degree rotation, and is part of the public contract: published
        targets are indices into this list.

        Returns:
            All four elements in one-line notation.
        """
        return [
            np.array([0, 1, 2, 3]),  # identity
            np.array([1, 0, 3, 2]),  # horizontal reflection
            np.array([2, 3, 0, 1]),  # vertical reflection
            np.array([3, 2, 1, 0]),  # 180 degree rotation
        ]
