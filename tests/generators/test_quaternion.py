"""The quaternion generator must build Q_{2^k}, not another 2-group of that order.

Until 2026-08 this generator satisfied ``b^2 = 1`` instead of
``b^2 = a^(2^(k-2))``, which is the dihedral relation: q8/q16/q32 enumerated
D4/D8/D16 in their regular representations, in the code and in the published
v1 data. Order and degree matched, every composition was internally
consistent, and no test computed a single element order - which is exactly how
it survived. The invariant that separates Q_{2^k} from the dihedral,
semidihedral and modular groups of the same order is the involution count: a
generalized quaternion group has exactly ONE element of order 2. These tests
pin that invariant, the full defining presentation, and the element-order
spectrum, from the constructed permutations alone.
"""

from collections import Counter

import numpy as np
import pytest

from gdg.bench import registry
from gdg.bench.compose import compose_sequence
from gdg.bench.groups import build_elements
from gdg.bench.table import build_index

QUATERNION_GROUPS = [("q8", 3), ("q16", 4), ("q32", 5)]


def _element_order(perm: np.ndarray) -> int:
    """Multiplicative order of a permutation in one-line notation."""
    degree = len(perm)
    current = perm
    order = 1
    while not np.array_equal(current, np.arange(degree)):
        current = current[perm]
        order += 1
    return order


@pytest.mark.parametrize(("name", "k"), QUATERNION_GROUPS)
def test_order_and_degree(name: str, k: int) -> None:
    elements = build_elements(registry.get(name))
    assert len(elements) == 2**k
    assert all(len(p) == 2**k for p in elements)


@pytest.mark.parametrize(("name", "k"), QUATERNION_GROUPS)
def test_exactly_one_involution(name: str, k: int) -> None:
    """THE quaternion invariant. D_(2^(k-1)) has 2^(k-1)+1 involutions."""
    elements = build_elements(registry.get(name))
    involutions = [p for p in elements if _element_order(p) == 2]
    assert len(involutions) == 1, (
        f"{name} has {len(involutions)} involutions; Q_(2^{k}) must have exactly 1. "
        f"More than one means the group is dihedral/semidihedral/modular, not quaternion."
    )


@pytest.mark.parametrize(("name", "k"), QUATERNION_GROUPS)
def test_element_order_spectrum(name: str, k: int) -> None:
    """Q_{2^k}: one identity, one involution, every outer element order 4.

    Spectra: Q8 {1:1, 2:1, 4:6}; Q16 {1:1, 2:1, 4:10, 8:4};
    Q32 {1:1, 2:1, 4:18, 8:4, 16:8}. Derived from the presentation: a^j has
    order (2^(k-1))/gcd(j, 2^(k-1)) and every a^j b squares to the central
    involution a^(2^(k-2)), hence has order 4.
    """
    m = 2 ** (k - 1)
    # Cyclic part: a^j has order m / gcd(j, m). Outer part: all m elements
    # a^j b have order 4, because each squares to the central involution.
    expected: Counter[int] = Counter({1: 1})
    for j in range(1, m):
        expected[m // int(np.gcd(j, m))] += 1
    expected[4] += m
    elements = build_elements(registry.get(name))
    actual = Counter(_element_order(p) for p in elements)
    assert dict(actual) == dict(expected)


@pytest.mark.parametrize(("name", "k"), QUATERNION_GROUPS)
def test_presentation_relations(name: str, k: int) -> None:
    """a = element 1, b = element 2^(k-1): a^m = 1, b^2 = a^(m/2), bab^-1 = a^-1."""
    m = 2 ** (k - 1)
    elements = build_elements(registry.get(name))
    a, b = elements[1], elements[m]
    degree = len(a)

    assert _element_order(a) == m
    a_half = compose_sequence([a] * (m // 2), degree)
    assert np.array_equal(compose_sequence([b, b], degree), a_half)
    a_inverse = np.argsort(a)
    b_inverse = np.argsort(b)
    assert np.array_equal(compose_sequence([b, a, b_inverse], degree), a_inverse)


@pytest.mark.parametrize(("name", "k"), QUATERNION_GROUPS)
def test_left_regular_layout(name: str, k: int) -> None:
    """Element i acts by left multiplication on the indexed group itself.

    With indices a^j -> j and a^j b -> m + j, left multiplication by element i
    must send index of x to index of (element i) * x; in particular column 0
    (the image of the identity's index) recovers the element's own index.
    """
    elements = build_elements(registry.get(name))
    index_of = build_index(elements)
    for i, perm in enumerate(elements):
        assert perm[0] == i

    # L_g . L_h = L_(g*h): composing two rows lands on the row of the product.
    degree = len(elements[0])
    for i in (0, 1, len(elements) // 2, len(elements) - 1):
        for j in (0, 1, len(elements) // 2, len(elements) - 1):
            product = compose_sequence([elements[i], elements[j]], degree)
            assert tuple(int(x) for x in product) in index_of


@pytest.mark.parametrize(("name", "k"), QUATERNION_GROUPS)
def test_closure_identity_inverses(name: str, k: int) -> None:
    """Exhaustive group axioms; the groups are tiny."""
    elements = build_elements(registry.get(name))
    degree = len(elements[0])
    table = {tuple(int(x) for x in p) for p in elements}
    assert tuple(range(degree)) in table
    for p in elements:
        assert tuple(int(x) for x in np.argsort(p)) in table
        for q in elements:
            assert tuple(int(x) for x in compose_sequence([p, q], degree)) in table


@pytest.mark.parametrize(("name", "k"), QUATERNION_GROUPS)
def test_not_the_dihedral_group(name: str, k: int) -> None:
    """Regression against the shipped defect: no outer element may square to 1."""
    m = 2 ** (k - 1)
    elements = build_elements(registry.get(name))
    degree = len(elements[0])
    identity = np.arange(degree)
    outer_squares = [compose_sequence([p, p], degree) for p in elements[m:]]
    assert not any(np.array_equal(square, identity) for square in outer_squares), (
        f"an a^i b element of {name} is an involution: that is D_{m}, not Q_{2 * m}"
    )
