"""Generator for generalized quaternion groups Q_{2^k}."""

import numpy as np

__all__ = ["QuaternionGroupGenerator"]


class QuaternionGroupGenerator:
    """Enumerates the generalized quaternion group Q_{2^k}."""

    def __init__(self, k: int) -> None:
        """Initialise for the group of order ``2 ** k``.

        Args:
            k: Exponent of the group order, so ``k = 3`` gives Q8.

        Raises:
            ValueError: If ``k`` is less than 3.
        """
        if k < 3:
            raise ValueError(f"k must be at least 3 for quaternion groups (Q8 or larger), got {k}")
        self.k = k

    def get_group_name(self) -> str:
        """Return the family name."""
        return "quaternion"

    def generate_group(self) -> list[np.ndarray]:
        """Enumerate Q_{2^k} as permutations on ``2 ** k`` points.

        Built from the presentation
        ``<a, b | a^(2^(k-1)) = 1, b^2 = a^(2^(k-2)), b a b^-1 = a^-1>``: the
        powers ``a^i`` come first, then the elements ``a^i b``, each acting on
        the group's own 2^k elements by left multiplication. This ordering is
        part of the public contract for v2 targets.

        Published v1 data for q8, q16 and q32 is void by design: the generator
        that produced it dropped the ``b^2 = a^(2^(k-2))`` twist, so every
        ``a^i b`` element squared to the identity and the enumerated group was
        the dihedral group D_(2^(k-1)) - see the erratum in the dataset card.
        tests/generators/test_quaternion.py pins the defining invariants
        (exactly one involution) and tests/generators/test_element_ordering.py
        pins the corrected tables.

        Returns:
            All ``2 ** k`` elements in one-line notation.
        """
        n = 2**self.k  # Order of the group
        m = n // 2  # Q_{2^k} has a cyclic subgroup of order 2^{k-1}

        perms = []

        # Elements of form a^i for i = 0, ..., m-1
        for i in range(m):
            # a acts as a cyclic permutation on first m elements
            # and another cyclic permutation on last m elements
            perm = np.zeros(n, dtype=int)
            for j in range(m):
                perm[j] = (j + i) % m
                perm[m + j] = m + ((j + i) % m)
            perms.append(perm)

        # Elements of form a^i * b for i = 0, ..., m-1, acting by left
        # multiplication on the group itself (the regular representation):
        #
        #   (a^i b) . a^j     = a^(i-j) b        -> index m + ((i - j) % m)
        #   (a^i b) . (a^j b) = a^(i-j) b^2
        #                     = a^(i-j+m/2)      -> index (i - j + m//2) % m
        #
        # The + m//2 on the upper half is the relation b^2 = a^(2^(k-2)) and is
        # what makes these elements order 4 rather than involutions. Dropping
        # it (as this generator did until 2026-08) satisfies b^2 = 1 instead
        # and produces the dihedral group D_(2^(k-1)): that is what the
        # published v1 q8/q16/q32 data actually contains, which is why v1
        # targets for these three groups are void by design.
        half = m // 2
        for i in range(m):
            perm = np.zeros(n, dtype=int)
            for j in range(m):
                perm[j] = m + ((i - j) % m)
                perm[m + j] = (i - j + half) % m
            perms.append(perm)

        return perms
