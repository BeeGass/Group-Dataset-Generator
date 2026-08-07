"""Generator for Frobenius groups.

Implements a general construction for a Frobenius group of order ``n = mk``,
where ``m`` is prime. The group is built as a semi-direct product of the cyclic
group ``C_m`` and a subgroup of ``Aut(C_m)`` of order ``k``, represented as a
permutation group on ``m`` points.
"""

from collections import deque

import numpy as np
from tqdm import tqdm

__all__ = ["FrobeniusGroupGenerator", "is_prime"]


def is_prime(n: int) -> bool:
    """Return whether ``n`` is prime.

    Args:
        n: Integer to test.

    Returns:
        True if ``n`` is prime.
    """
    if n <= 1:
        return False
    if n <= 3:
        return True
    if n % 2 == 0 or n % 3 == 0:
        return False
    i = 5
    while i * i <= n:
        if n % i == 0 or n % (i + 2) == 0:
            return False
        i += 6
    return True


class FrobeniusGroupGenerator:
    """Enumerates a Frobenius group of order ``n = mk`` on ``m`` points."""

    def __init__(self, n: int) -> None:
        """Initialise for order ``n``.

        Args:
            n: Order of the group. It must factor as ``mk`` with ``m`` prime and
                ``k`` dividing ``m - 1``; this is checked in
                :meth:`generate_group`, where the factors are computed.
        """
        self.n = n

    def get_group_name(self) -> str:
        """Return the family name."""
        return "frobenius"

    def generate_group(self) -> list[np.ndarray]:
        """Enumerate the Frobenius group ``C_m ⋊ C_k`` of order ``n``.

        Element ordering is Python set-iteration order over the elements
        discovered by breadth-first expansion of the two generators -- not BFS
        discovery order itself -- and is part of the public contract: published
        targets are indices into this list. Verified on CPython 3.14 to
        reproduce the published ordering exactly.

        Do not replace the set in :meth:`_expand_generators_to_full_group` with
        an ordered structure, sort the result, or change the insertion sequence
        "to make the order deterministic". Any of those changes the indices and
        invalidates every published target.

        Returns:
            All ``n`` elements as permutations on ``m`` points.

        Raises:
            ValueError: If no standard Frobenius group of order ``n`` exists.
        """
        n = self.n
        factors = self._find_frobenius_factors(n)
        if factors is None:
            raise ValueError(
                f"Cannot construct a standard Frobenius group of order {n}. "
                "Requires order n=mk where m is prime and k divides m-1."
            )
        m, k = factors

        degree = m
        print(f"Constructing Frobenius group of order {n} (degree {m}) as C_{m} ⋊ C_{k}")

        # Generator 1: Translation x -> x + 1 (mod m)
        # This generates the Frobenius kernel K, isomorphic to C_m.
        translation_gen = np.roll(np.arange(degree), -1)

        # Generator 2: Multiplication x -> a*x (mod m)
        # This generates the Frobenius complement H, isomorphic to C_k.
        # We need to find an element 'a' of order k in the multiplicative group (Z/mZ)*.
        multiplicative_gen_val = self._find_multiplicative_generator(m, k)

        multiplication_gen = np.array([(i * multiplicative_gen_val) % m for i in range(degree)])

        perm_gens = [translation_gen, multiplication_gen]

        print(f"Expanding generators for Frobenius group of order {n}...")
        return self._expand_generators_to_full_group(perm_gens, degree, n)

    def _find_frobenius_factors(self, n: int) -> tuple[int, int] | None:
        """Find factors ``m, k`` for a Frobenius group of order ``n = mk``.

        Args:
            n: Order of the group.

        Returns:
            The pair ``(m, k)``, or None if no such factorization exists.
        """
        for m in range(2, n):
            if n % m == 0 and is_prime(m):
                k = n // m
                if k > 0 and (m - 1) % k == 0:
                    return m, k
        return None

    def _find_multiplicative_generator(self, m: int, k: int) -> int:
        """Find an element of order ``k`` in the multiplicative group (Z/mZ)*.

        Args:
            m: Prime modulus.
            k: Desired multiplicative order.

        Returns:
            An element of order ``k``.
        """
        if k == 1:
            return 1

        # Find a primitive root g for (Z/mZ)*
        primitive_root = self._get_primitive_root(m)

        # An element of order k is g^((m-1)/k)
        power = (m - 1) // k
        return pow(primitive_root, power, m)

    def _get_primitive_root(self, p: int) -> int:
        """Find a primitive root modulo a prime ``p``.

        Args:
            p: Prime modulus.

        Returns:
            The smallest primitive root modulo ``p``.

        Raises:
            ValueError: If ``p`` is not prime.
            RuntimeError: If no primitive root is found.
        """
        if not is_prime(p):
            raise ValueError("p must be a prime number.")

        phi = p - 1
        prime_factors = self._get_prime_factors(phi)

        for g in range(2, p):
            is_primitive = True
            for factor in prime_factors:
                if pow(g, phi // factor, p) == 1:
                    is_primitive = False
                    break
            if is_primitive:
                return g
        raise RuntimeError(f"Could not find a primitive root for {p}")

    def _get_prime_factors(self, num: int) -> set[int]:
        """Return the distinct prime factors of ``num``.

        Args:
            num: Integer to factor.

        Returns:
            The set of distinct primes dividing ``num``.
        """
        factors = set()
        d = 2
        temp_num = num
        while d * d <= temp_num:
            if temp_num % d == 0:
                factors.add(d)
                while temp_num % d == 0:
                    temp_num //= d
            d += 1
        if temp_num > 1:
            factors.add(temp_num)
        return factors

    def _expand_generators_to_full_group(
        self, perm_gens: list[np.ndarray], degree: int, expected_order: int
    ) -> list[np.ndarray]:
        """Close a generating set into the full group by breadth-first search.

        Args:
            perm_gens: Generating permutations.
            degree: Number of points the permutations act on.
            expected_order: Order the expansion should reach.

        Returns:
            The enumerated elements in one-line notation.
        """
        identity_tuple = tuple(range(degree))
        gen_tuples = [tuple(p) for p in perm_gens]

        q = deque([identity_tuple])
        group_elements_set = {identity_tuple}

        with tqdm(total=expected_order, desc="Expanding group") as pbar:
            while q:
                current = q.popleft()
                for gen in gen_tuples:
                    new_perm = tuple(current[gen[i]] for i in range(degree))
                    if new_perm not in group_elements_set:
                        group_elements_set.add(new_perm)
                        q.append(new_perm)
                        pbar.update(1)
                        if len(group_elements_set) == expected_order:
                            q.clear()
                            break
                if len(group_elements_set) == expected_order:
                    break

        pbar.n = len(group_elements_set)
        pbar.refresh()

        if len(group_elements_set) != expected_order:
            print(
                f"Warning: Generated {len(group_elements_set)} elements, expected {expected_order}"
            )

        # Set-iteration order defines the published element indices. Do not
        # replace this set with an ordered structure or sort the result.
        return [np.array(p, dtype=np.int32) for p in group_elements_set]
