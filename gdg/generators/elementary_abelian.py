"""Generator for elementary abelian groups Z_p^k."""

from itertools import product

import numpy as np

__all__ = ["ElementaryAbelianGroupGenerator"]


class ElementaryAbelianGroupGenerator:
    """Enumerates the elementary abelian group Z_p^k."""

    def __init__(self, p: int, k: int) -> None:
        """Initialise for the group ``Z_p^k``.

        Args:
            p: Prime characteristic.
            k: Rank, so the group has order ``p ** k``.

        Raises:
            ValueError: If ``p`` is not a prime of at least 2, or ``k`` is not
                positive.
        """
        if p < 2:
            raise ValueError(f"p must be at least 2, got {p}")
        if k < 1:
            raise ValueError(f"k must be positive, got {k}")

        # Check if p is prime
        if p > 2:
            for i in range(2, int(p**0.5) + 1):
                if p % i == 0:
                    raise ValueError(f"p must be prime, but {p} is not prime")

        self.p = p
        self.k = k

    def get_group_name(self) -> str:
        """Return the family name."""
        return "elementary_abelian"

    def generate_group(self) -> list[np.ndarray]:
        """Enumerate Z_p^k as permutations on ``p ** k`` points.

        Groups of order at most 16 are built by closing a generating set;
        larger ones are built directly as the translations of ``Z_p^k``. Both
        orderings are part of the public contract: published targets are
        indices into this list.

        Returns:
            All ``p ** k`` elements in one-line notation.
        """
        p, k = self.p, self.k
        n = p**k  # Order of the group

        # For small groups, generate as cyclic product
        if n <= 16:
            # Generate using direct product of cyclic groups
            generators = []

            # Create k generators, each cycling through p^(k-1) blocks
            for gen_idx in range(k):
                perm = np.arange(n, dtype=int)
                block_size = p**gen_idx
                num_blocks = n // (block_size * p)

                for block in range(num_blocks):
                    for i in range(p):
                        for j in range(block_size):
                            src = block * block_size * p + i * block_size + j
                            dst = block * block_size * p + ((i + 1) % p) * block_size + j
                            perm[src] = dst

                generators.append(perm)

            # Generate all group elements from generators
            perms = [np.arange(n)]  # Identity
            generated = {tuple(np.arange(n))}
            to_process = generators.copy()

            while to_process:
                g = to_process.pop()
                g_tuple = tuple(g)
                if g_tuple not in generated:
                    perms.append(g)
                    generated.add(g_tuple)

                    # Generate new elements by composing with all existing
                    for existing in perms[:]:
                        new_perm = existing[g]
                        if tuple(new_perm) not in generated:
                            to_process.append(new_perm)
        else:
            # For larger groups, use a more efficient representation
            # Generate permutations corresponding to addition in Z_p^k
            perms = []

            # Create mapping from tuples to indices
            tuple_to_idx = {}
            idx_to_tuple = {}
            for i, t in enumerate(product(range(p), repeat=k)):
                tuple_to_idx[t] = i
                idx_to_tuple[i] = t

            # Generate permutation for each element
            for vec in product(range(p), repeat=k):
                perm = np.zeros(n, dtype=int)

                for i in range(n):
                    source_tuple = idx_to_tuple[i]
                    # Add vec to source (mod p)
                    target_tuple = tuple((source_tuple[j] + vec[j]) % p for j in range(k))
                    perm[i] = tuple_to_idx[target_tuple]

                perms.append(perm)

        return perms
