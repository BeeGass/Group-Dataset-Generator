"""Generator for PSL (Projective Special Linear) groups."""

import itertools
from collections import deque

import numpy as np

__all__ = ["PSLGroupGenerator"]


def is_prime(n: int) -> bool:
    """Test primality by trial division over 6k +/- 1 candidates.

    Args:
        n: The integer to test.

    Returns:
        ``True`` if ``n`` is prime.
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


def get_prime_power(q: int) -> tuple[int, int] | None:
    """Factor ``q`` as a prime power.

    Args:
        q: The field size to factor.

    Returns:
        ``(p, n)`` with ``q == p ** n`` and ``p`` prime, or ``None`` if ``q`` is
        not a prime power.
    """
    if q <= 1:
        return None
    if is_prime(q):
        return q, 1
    for p_base in range(2, int(q**0.5) + 1):
        if q % p_base == 0 and is_prime(p_base):
            n_exp = 1
            power = p_base
            while power < q:
                power *= p_base
                n_exp += 1
            if power == q:
                return p_base, n_exp
    return None


# --- Finite Field Arithmetic (largely unchanged) ---
class Polynomial:
    def __init__(self, coeffs, p):
        self.coeffs = [c % p for c in coeffs]
        self.p = p
        self._reduce()

    def _reduce(self):
        while len(self.coeffs) > 1 and self.coeffs[-1] == 0:
            self.coeffs.pop()

    def degree(self):
        return len(self.coeffs) - 1

    def __str__(self):
        if self.degree() < 0:
            return "0"
        s = []
        for i, c in enumerate(self.coeffs):
            if c == 0:
                continue
            if i == 0:
                s.append(str(c))
            elif i == 1:
                s.append(f"{c}*x" if c != 1 else "x")
            else:
                s.append(f"{c}*x^{i}" if c != 1 else f"x^{i}")
        return " + ".join(reversed(s))

    def __repr__(self):
        return str(self)

    def __add__(self, other):
        max_len = max(len(self.coeffs), len(other.coeffs))
        new_coeffs = [
            (self.coeffs[i] if i < len(self.coeffs) else 0)
            + (other.coeffs[i] if i < len(other.coeffs) else 0)
            for i in range(max_len)
        ]
        return Polynomial(new_coeffs, self.p)

    def __sub__(self, other):
        max_len = max(len(self.coeffs), len(other.coeffs))
        new_coeffs = [
            (self.coeffs[i] if i < len(self.coeffs) else 0)
            - (other.coeffs[i] if i < len(other.coeffs) else 0)
            for i in range(max_len)
        ]
        return Polynomial(new_coeffs, self.p)

    def __mul__(self, other):
        new_deg = self.degree() + other.degree()
        new_coeffs = [0] * (new_deg + 1)
        for i, c1 in enumerate(self.coeffs):
            for j, c2 in enumerate(other.coeffs):
                new_coeffs[i + j] += c1 * c2
        return Polynomial(new_coeffs, self.p)

    def __mod__(self, other):
        if other.degree() < 0:
            raise ZeroDivisionError
        num = Polynomial(self.coeffs[:], self.p)
        den = other
        if num.degree() < den.degree():
            return num
        while num.degree() >= den.degree():
            deg_diff = num.degree() - den.degree()
            inv = pow(den.coeffs[-1], -1, self.p)
            coeff = (num.coeffs[-1] * inv) % self.p
            term = Polynomial([0] * deg_diff + [coeff], self.p)
            num = num - (term * den)  # Use subtraction method
        return num

    def __eq__(self, other):
        return self.coeffs == other.coeffs and self.p == other.p

    def evaluate(self, x):
        res = 0
        for i, c in enumerate(self.coeffs):
            res = (res + c * pow(x, i, self.p)) % self.p
        return res


def is_irreducible(poly: Polynomial, p: int) -> bool:
    """Decide irreducibility over F_p by trial division.

    A polynomial of degree n is reducible iff it has a monic divisor of degree
    between 1 and n // 2, so dividing by every such candidate decides the
    question exactly. This replaces a root test: having no roots in F_p rules
    out only degree-1 factors, which is sufficient for degree 2 and 3 but
    wrong from degree 4 up - x^4 + 1 has no roots in F_3 yet factors into two
    quadratics, and the old root-test fallback would have built F_81 on it,
    silently producing a non-field and wrong groups, the same failure class as
    the prime-power PSL defect.

    Args:
        poly: Monic polynomial to test.
        p: The prime modulus.

    Returns:
        ``True`` if ``poly`` has no non-trivial monic divisor.
    """
    n = poly.degree()
    if n <= 0:
        return False
    for degree in range(1, n // 2 + 1):
        for coeffs_tuple in itertools.product(range(p), repeat=degree):
            divisor = Polynomial(list(coeffs_tuple) + [1], p)
            remainder = poly % divisor
            if not any(remainder.coeffs):
                return False
    return True


def find_irreducible_poly(p, n):
    if n == 1:
        return Polynomial([0, 1], p)
    for coeffs_tuple in itertools.product(range(p), repeat=n):
        poly = Polynomial(list(coeffs_tuple) + [1], p)
        if is_irreducible(poly, p):
            return poly
    raise ValueError(f"Could not find an irreducible polynomial for F_{p}^{n}")


class FiniteField:
    def __init__(self, p, n):
        if not is_prime(p):
            raise ValueError("p must be a prime number.")
        if n <= 0:
            raise ValueError("n must be a positive integer.")
        self.p, self.n, self.q = p, n, p**n
        if n == 1:
            self.reducing_poly = None
        elif p == 2 and n == 2:
            self.reducing_poly = Polynomial([1, 1, 1], 2)
        elif p == 3 and n == 2:
            self.reducing_poly = Polynomial([1, 0, 1], 3)
        elif p == 2 and n == 3:
            self.reducing_poly = Polynomial([1, 1, 0, 1], 2)
        else:
            self.reducing_poly = find_irreducible_poly(p, n)
        self.zero = FieldElement([0], self)
        self.one = FieldElement([1], self)

    def __str__(self):
        return f"Finite Field F_{self.p}^{self.n} (F_{self.q})"


class FieldElement:
    def __init__(self, coeffs, field):
        self.poly = Polynomial(coeffs, field.p)
        self.field = field
        if field.n > 1:
            self.poly = self.poly % field.reducing_poly

    @classmethod
    def from_integer(cls, i, field):
        coeffs = []
        temp_i = i
        while temp_i > 0:
            coeffs.append(temp_i % field.p)
            temp_i //= field.p
        return cls(coeffs if coeffs else [0], field)

    def __add__(self, other):
        return FieldElement((self.poly + other.poly).coeffs, self.field)

    def __sub__(self, other):
        return FieldElement((self.poly - other.poly).coeffs, self.field)

    def __mul__(self, other):
        res_poly = self.poly * other.poly
        if self.field.n > 1:
            res_poly = res_poly % self.field.reducing_poly
        return FieldElement(res_poly.coeffs, self.field)

    def inverse(self):
        if self == self.field.zero:
            raise ZeroDivisionError
        return self ** (self.field.q - 2)

    def __pow__(self, n):
        """Exponentiation for field elements."""
        if n == 0:
            return self.field.one
        if n < 0:
            return self.inverse() ** (-n)

        # Binary exponentiation
        result = self.field.one
        base = self
        while n > 0:
            if n % 2 == 1:
                result = result * base
            base = base * base
            n //= 2
        return result

    def __eq__(self, other):
        return self.poly == other.poly and self.field == other.field

    def __hash__(self):
        return hash(tuple(self.poly.coeffs))

    def __repr__(self):
        return str(self.poly)


# --- Matrix Generator Functions ---
def generate_psl2_matrices(p, n):
    """Build a generating set for SL(2, p^n) as matrices over the field.

    Args:
        p: Prime characteristic of the field.
        n: Degree of the field extension, so the field is ``F_(p^n)``.

    Returns:
        ``(matrices, field)``: the generating matrices and the field they are
        defined over.
    """
    field = FiniteField(p, n)

    if n == 1:
        # PRIME-FIELD PATH -- DO NOT TOUCH, DO NOT MERGE WITH THE BRANCH BELOW.
        #
        # Breadth-first expansion of this exact generating set defines the
        # element ordering that the published v1 targets for psl2_2, psl2_3,
        # psl2_5, psl2_7 and psl2_11 are indices into. Changing the generators,
        # their order, or the primitive-element search renumbers every element
        # and silently invalidates every target for those five groups.
        # tests/generators/test_element_ordering.py pins psl2_7 and psl2_11.
        order = field.q - 1
        gen_a = None
        for i in range(1, field.q):
            elem = FieldElement.from_integer(i, field)
            if elem == field.zero:
                continue
            powers = set()
            current = field.one
            is_generator = True
            for _ in range(order):
                current *= elem
                if current in powers:
                    is_generator = False
                    break
                powers.add(current)
            if is_generator and len(powers) == order:
                gen_a = elem
                break
        if gen_a is None:
            gen_a = FieldElement([0, 1], field)  # Fallback
        zero, one, neg_one = field.zero, field.one, field.zero - field.one
        shift = np.array([[zero, neg_one], [one, zero]], dtype=object)
        translation = np.array([[one, gen_a], [zero, one]], dtype=object)
        return [shift, translation], field

    # PRIME-POWER PATH (n > 1).
    #
    # One shift plus a single translation by one primitive element does not
    # generate SL(2, q) once q is a proper prime power: psl2_4 closed up at 10
    # elements instead of 60, psl2_8 at 18 instead of 504, and psl2_9 at 60
    # instead of 360. SL(2, q) is generated by its transvections, so emit both
    # unitriangular families over every nonzero coefficient of the field.
    one, zero = field.one, field.zero
    nonzero = [
        elem
        for elem in (FieldElement.from_integer(i, field) for i in range(1, field.q))
        if elem != zero
    ]
    generators = [np.array([[zero, zero - one], [one, zero]], dtype=object)]
    for lam in nonzero:
        generators.append(np.array([[one, lam], [zero, one]], dtype=object))
        generators.append(np.array([[one, zero], [lam, one]], dtype=object))
    return generators, field


def generate_psl3_matrices(p, n):
    """Build a generating set for SL(3, p^n) as matrices over the field.

    Args:
        p: Prime characteristic of the field.
        n: Degree of the field extension, so the field is ``F_(p^n)``.

    Returns:
        ``(matrices, field)``: the generating matrices and the field they are
        defined over.
    """
    field = FiniteField(p, n)
    one, zero = field.one, field.zero

    if n == 1:
        # PRIME-FIELD PATH -- DO NOT TOUCH, DO NOT MERGE WITH THE BRANCH BELOW.
        #
        # Breadth-first expansion of this exact generating set defines the
        # element ordering that the published v1 targets for psl3_2, psl3_3 and
        # psl3_5 are indices into. Changing the generators or their order
        # renumbers every element and silently invalidates every target for
        # those three groups.
        gens = {
            "E12(1)": [[one, one, zero], [zero, one, zero], [zero, zero, one]],
            "E21(1)": [[one, zero, zero], [one, one, zero], [zero, zero, one]],
            "E23(1)": [[one, zero, zero], [zero, one, one], [zero, zero, one]],
            "E32(1)": [[one, zero, zero], [zero, one, zero], [zero, one, one]],
        }
        return [np.array(m, dtype=object) for m in gens.values()], field

    # PRIME-POWER PATH (n > 1).
    #
    # Elementary matrices whose only coefficient is the field's one generate
    # just the SL(3, p) subgroup once q is a proper prime power, which is why
    # psl3_4 closed up at exactly |PSL(3,2)| = 168 instead of 20160. SL(3, q) is
    # generated by its transvections E_ij(lambda) for all i != j and all nonzero
    # lambda, so range the coefficient over the whole field.
    nonzero = [
        elem
        for elem in (FieldElement.from_integer(i, field) for i in range(1, field.q))
        if elem != zero
    ]
    generators = []
    for lam in nonzero:
        for i in range(3):
            for j in range(3):
                if i == j:
                    continue
                matrix = [[one if r == c else zero for c in range(3)] for r in range(3)]
                matrix[i][j] = lam
                generators.append(np.array(matrix, dtype=object))
    return generators, field


# --- Main Generator Class ---
class PSLGroupGenerator:
    """Enumerates PSL(dim, p^n) as permutations of projective space points."""

    def __init__(self, dim: int, p: int, n: int) -> None:
        """Initialise for PSL(``dim``, ``p ** n``).

        Args:
            dim: Dimension of the linear group, either 2 or 3.
            p: Prime characteristic of the field.
            n: Degree of the field extension, so the field is ``F_(p^n)``.

        Raises:
            ValueError: If ``dim`` is neither 2 nor 3.
        """
        if dim not in (2, 3):
            raise ValueError(f"PSL({dim},q) not implemented.")
        self.dim = dim
        self.p = p
        self.n = n

    def get_group_name(self) -> str:
        """Return the family name."""
        return "psl"

    def generate_group(self) -> list[np.ndarray]:
        """Enumerate PSL(dim, q) acting on the points of projective space.

        Element ordering is Python set-iteration order over the elements
        discovered by breadth-first expansion of the matrix generators -- not
        BFS discovery order itself -- and is part of the public contract:
        published targets are indices into this list. Verified on CPython 3.14
        to reproduce the published ordering exactly.

        Do not replace the set in :meth:`_expand_generators_to_full_group` with
        an ordered structure, sort the result, or change the insertion sequence
        "to make the order deterministic". Any of those changes the indices and
        invalidates every published target.

        Returns:
            All group elements in one-line notation.
        """
        dim, p, n = self.dim, self.p, self.n

        # Special case: PSL(3,2) is isomorphic to PSL(2,7)
        if dim == 3 and p == 2 and n == 1:
            print("PSL(3,2) is isomorphic to PSL(2,7), generating PSL(2,7) instead")
            return PSLGroupGenerator(dim=2, p=7, n=1).generate_group()

        if dim == 2:
            matrix_gens, field = generate_psl2_matrices(p=p, n=n)
        else:
            matrix_gens, field = generate_psl3_matrices(p=p, n=n)

        print("Finding points in projective space...")
        points = self._get_projective_space_points(dim, field)
        point_map = {tuple(point): i for i, point in enumerate(points)}

        print("Converting matrix generators to permutation generators...")
        perm_gens = self._convert_matrices_to_permutations(matrix_gens, points, point_map, field)

        print("Expanding generators to full group...")
        return self._expand_generators_to_full_group(perm_gens, len(points))

    def _get_projective_space_points(self, dim: int, field: FiniteField) -> list[np.ndarray]:
        """Enumerate one representative vector per projective point.

        Args:
            dim: Dimension of the ambient vector space.
            field: The finite field to work over.

        Returns:
            Normalized representative vectors, one per projective point.
        """
        points = []
        seen_lines = set()

        # Iterate through all vectors in F_q^dim
        for vec_coords in itertools.product(range(field.q), repeat=dim):
            if all(c == 0 for c in vec_coords):
                continue

            vec = np.array([FieldElement.from_integer(c, field) for c in vec_coords], dtype=object)

            # Normalize to get a canonical representative for the line
            first_nonzero_idx = next(i for i, x in enumerate(vec) if x != field.zero)
            inv = vec[first_nonzero_idx].inverse()
            normalized_vec = np.array([v * inv for v in vec], dtype=object)

            if tuple(normalized_vec) not in seen_lines:
                points.append(normalized_vec)
                seen_lines.add(tuple(normalized_vec))
        return points

    def _convert_matrices_to_permutations(
        self, matrix_gens, points, point_map, field
    ) -> list[np.ndarray]:
        """Convert matrix generators into permutations of the projective points.

        Args:
            matrix_gens: Generating matrices over the field.
            points: Representative vectors from
                :meth:`_get_projective_space_points`.
            point_map: Lookup from representative vector to point index.
            field: The finite field to work over.

        Returns:
            The generators as permutations in one-line notation.
        """
        perm_gens = []
        num_points = len(points)
        for matrix in matrix_gens:
            perm = np.zeros(num_points, dtype=int)
            for i, point_vec in enumerate(points):
                # Apply matrix to vector: Mv
                new_vec = matrix @ point_vec

                # Normalize the resulting vector to find its point
                first_nonzero_idx = next(j for j, x in enumerate(new_vec) if x != field.zero)
                inv = new_vec[first_nonzero_idx].inverse()
                normalized_new_vec = np.array([v * inv for v in new_vec], dtype=object)

                # Find the index of the new point
                j = point_map[tuple(normalized_new_vec)]
                perm[i] = j
            perm_gens.append(perm)
        return perm_gens

    def _expand_generators_to_full_group(
        self, perm_gens: list[np.ndarray], num_points: int
    ) -> list[np.ndarray]:
        """Close a generating set into the full group by breadth-first search.

        Args:
            perm_gens: Generating permutations.
            num_points: Number of projective points acted on.

        Returns:
            The enumerated elements in one-line notation.
        """
        identity = np.arange(num_points)
        q = deque([identity])
        group_elements = {tuple(identity)}

        while q:
            current = q.popleft()
            for gen in perm_gens:
                # Composition: current o gen
                new_perm = current[gen]
                if tuple(new_perm) not in group_elements:
                    group_elements.add(tuple(new_perm))
                    q.append(new_perm)

        # Set-iteration order defines the published element indices. Do not
        # replace this set with an ordered structure or sort the result.
        return [np.array(p) for p in group_elements]
