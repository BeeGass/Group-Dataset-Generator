"""Generator for the Mathieu groups M_n."""

from collections import deque

import numpy as np
from tqdm import tqdm

__all__ = ["MathieuGroupGenerator"]

_GROUP_ORDERS = {11: 7920, 12: 95040, 22: 443520, 23: 10200960, 24: 244823040}


def _cycles_to_permutation(cycles: list[tuple[int, ...]], n: int) -> np.ndarray:
    """Convert a list of 1-indexed cycles to a 0-indexed permutation array.

    Args:
        cycles: Disjoint cycles, each a tuple of 1-indexed points.
        n: Number of points the permutation acts on.

    Returns:
        The permutation in one-line notation.
    """
    perm = np.arange(n)
    for cycle in cycles:
        cycle_0_indexed = [x - 1 for x in cycle]
        for i in range(len(cycle_0_indexed)):
            perm[cycle_0_indexed[i]] = cycle_0_indexed[(i + 1) % len(cycle_0_indexed)]
    return perm


class MathieuGroupGenerator:
    """Enumerates a Mathieu group M_n as permutations on ``n`` points."""

    def __init__(self, n: int) -> None:
        """Initialise for the Mathieu group M_n.

        Args:
            n: Degree of the group, one of 11, 12, 22, 23, 24.

        Raises:
            ValueError: If ``n`` is not the degree of a Mathieu group.
        """
        if n not in _GROUP_ORDERS:
            raise ValueError(
                f"Mathieu group M_{n} is not defined. n must be in {{11, 12, 22, 23, 24}}."
            )
        self.n = n

    def get_group_name(self) -> str:
        """Return the family name."""
        return "mathieu"

    def generate_group(self) -> list[np.ndarray]:
        """Enumerate the full permutation group M_n.

        Standard generators are taken from the ATLAS of Finite Groups. Element
        ordering is Python set-iteration order over the elements discovered by
        breadth-first expansion of those generators -- not BFS discovery order
        itself -- and is part of the public contract: published targets are
        indices into this list. Verified on CPython 3.14 to reproduce the
        published ordering exactly.

        Do not replace the set in :meth:`_expand_generators_to_full_group` with
        an ordered structure, sort the result, or change the insertion sequence
        "to make the order deterministic". Any of those changes the indices and
        invalidates every published target.

        Returns:
            All elements of M_n in one-line notation.
        """
        n = self.n

        # Standard generators from ATLAS of Finite Groups and other sources,
        # converted to 0-indexed permutations.
        if n == 11:
            # Source: ATLAS of Finite Group Representations
            gen_a = _cycles_to_permutation([(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11)], 11)
            gen_b = _cycles_to_permutation([(3, 7, 11, 8), (4, 10, 5, 6)], 11)
            perm_gens = [gen_a, gen_b]
        elif n == 12:
            # M12 generators that extend M11 by adding point 12
            # These are the standard generators used by GAP
            gen_a = _cycles_to_permutation([(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11)], 12)
            gen_b = _cycles_to_permutation([(3, 7, 11, 8), (4, 10, 5, 6)], 12)
            gen_c = _cycles_to_permutation([(1, 12), (2, 11), (3, 6), (4, 8), (5, 9), (7, 10)], 12)
            perm_gens = [gen_a, gen_b, gen_c]
        elif n == 22:
            # Source: ATLAS of Finite Group Representations
            gen_a = _cycles_to_permutation(
                [
                    (1, 2),
                    (3, 4),
                    (5, 6),
                    (7, 8),
                    (9, 10),
                    (11, 12),
                    (13, 14),
                    (15, 16),
                    (17, 18),
                    (19, 20),
                    (21, 22),
                ],
                22,
            )
            gen_b = _cycles_to_permutation(
                [
                    (1, 3, 5, 9, 17),
                    (2, 4, 6, 10, 18),
                    (7, 13, 21, 11, 14),
                    (8, 15, 22, 12, 16),
                ],
                22,
            )
            perm_gens = [gen_a, gen_b]
        elif n == 23:
            # Source: ATLAS of Finite Group Representations
            gen_a = _cycles_to_permutation(
                [
                    (
                        1,
                        2,
                        3,
                        4,
                        5,
                        6,
                        7,
                        8,
                        9,
                        10,
                        11,
                        12,
                        13,
                        14,
                        15,
                        16,
                        17,
                        18,
                        19,
                        20,
                        21,
                        22,
                        23,
                    )
                ],
                23,
            )
            gen_b = _cycles_to_permutation(
                [
                    (2, 16, 9, 6, 8),
                    (3, 12, 13, 18, 4),
                    (7, 17, 10, 11, 22),
                    (14, 19, 21, 20, 15),
                ],
                23,
            )
            perm_gens = [gen_a, gen_b]
        else:  # n == 24
            # Source: Robert A. Wilson
            gen_a = _cycles_to_permutation(
                [
                    (
                        1,
                        2,
                        3,
                        4,
                        5,
                        6,
                        7,
                        8,
                        9,
                        10,
                        11,
                        12,
                        13,
                        14,
                        15,
                        16,
                        17,
                        18,
                        19,
                        20,
                        21,
                        22,
                        23,
                        24,
                    )
                ],
                24,
            )
            gen_b = _cycles_to_permutation(
                [
                    (1, 24),
                    (2, 23),
                    (3, 12),
                    (4, 17),
                    (5, 14),
                    (6, 22),
                    (7, 13),
                    (8, 16),
                    (9, 18),
                    (10, 21),
                    (11, 20),
                    (15, 19),
                ],
                24,
            )
            perm_gens = [gen_a, gen_b]

        print(f"Expanding generators for M_{n} to full group...")
        return self._expand_generators_to_full_group(perm_gens, n)

    def _expand_generators_to_full_group(
        self, perm_gens: list[np.ndarray], num_points: int
    ) -> list[np.ndarray]:
        """Close a generating set into the full group by breadth-first search.

        Args:
            perm_gens: Generating permutations.
            num_points: Number of points the permutations act on.

        Returns:
            The enumerated elements in one-line notation.
        """
        expected_order = _GROUP_ORDERS.get(num_points)

        if num_points >= 23 and expected_order is not None:
            print(f"\nWarning: M{num_points} has {expected_order:,} elements.")
            print(
                f"This will require approximately "
                f"{expected_order * num_points * 4 / 1024**3:.1f} GB of memory."
            )
            if num_points == 24:
                print("Consider generating a smaller subset or using a streaming approach.")

        identity_tuple = tuple(range(num_points))
        gen_tuples = [tuple(p) for p in perm_gens]
        inv_gen_tuples = []
        for g in gen_tuples:
            inv = [0] * num_points
            for i in range(num_points):
                inv[g[i]] = i
            inv_gen_tuples.append(tuple(inv))
        all_gens = gen_tuples + inv_gen_tuples

        q = deque([identity_tuple])
        group_elements_set = {identity_tuple}
        element_count = 1

        with tqdm(total=expected_order, desc="Expanding group") as pbar:
            pbar.update(1)
            while q:
                current = q.popleft()
                for gen in all_gens:
                    new_perm = tuple(current[gen[i]] for i in range(num_points))
                    if new_perm not in group_elements_set:
                        group_elements_set.add(new_perm)
                        q.append(new_perm)
                        element_count += 1
                        pbar.update(1)
                        if expected_order and element_count >= expected_order:
                            break
                if expected_order and element_count >= expected_order:
                    break

        # Set-iteration order defines the published element indices. Do not
        # replace this set with an ordered structure or sort the result.
        result = [np.array(perm, dtype=np.int32) for perm in group_elements_set]
        if expected_order and len(result) != expected_order:
            print(f"Warning: Generated {len(result)} elements, expected {expected_order}")

        return result
