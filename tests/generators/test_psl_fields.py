"""Field-construction guards for the PSL generator.

``FiniteField`` hardcodes reducing polynomials for the three registry fields
F4, F9 and F8 and falls back to ``find_irreducible_poly`` for anything else.
Until the 2026-08 audit that fallback tested only "no roots in F_p", which is
equivalent to irreducibility for degree 2 and 3 but wrong from degree 4 up:
it returned x^5 + x^4 + 1 = (x^2+x+1)(x^3+x+1) for F_32 and x^4 + 1 (which
factors) for F_81. A composite reducing polynomial makes the "field" a ring
with zero divisors, and every group built over it silently wrong - the same
failure class as the prime-power PSL defect. No registry group can reach the
broken cases today (all registry prime powers use the hardcoded, verified
polynomials), so this is a guard on extension, not on published data.
"""

import itertools

import pytest

from gdg.generators.psl import (
    FieldElement,
    FiniteField,
    Polynomial,
    find_irreducible_poly,
    is_irreducible,
)


def _all_monic_products(p: int, n: int) -> set[tuple[int, ...]]:
    """Coefficient tuples of every reducible monic polynomial of degree n."""
    products: set[tuple[int, ...]] = set()
    for d in range(1, n // 2 + 1):
        for g_coeffs in itertools.product(range(p), repeat=d):
            g = Polynomial(list(g_coeffs) + [1], p)
            for h_coeffs in itertools.product(range(p), repeat=n - d):
                h = Polynomial(list(h_coeffs) + [1], p)
                gh = g * h
                coeffs = tuple(gh.coeffs + [0] * (n + 1 - len(gh.coeffs)))
                products.add(coeffs)
    return products


@pytest.mark.parametrize(("p", "n"), [(2, 2), (3, 2), (2, 3)])
def test_hardcoded_reducing_polynomials_are_irreducible(p: int, n: int) -> None:
    """The three registry fields rest on these exact polynomials.

    Verified independently of ``is_irreducible``: the polynomial must not
    appear among all products of two smaller monic polynomials.
    """
    poly = FiniteField(p, n).reducing_poly
    assert poly is not None and poly.degree() == n
    coeffs = tuple(poly.coeffs)
    assert coeffs not in _all_monic_products(p, n)


@pytest.mark.parametrize(("p", "n"), [(2, 4), (2, 5), (3, 4), (5, 2), (2, 6)])
def test_fallback_returns_a_genuinely_irreducible_polynomial(p: int, n: int) -> None:
    """The fallback's output must not be a product of smaller polynomials."""
    poly = find_irreducible_poly(p, n)
    assert poly.degree() == n
    coeffs = tuple(poly.coeffs + [0] * (n + 1 - len(poly.coeffs)))
    assert coeffs not in _all_monic_products(p, n)


def test_the_audit_counterexamples_are_classified_reducible() -> None:
    """The exact polynomials the old root test wrongly accepted."""
    assert not is_irreducible(Polynomial([1, 0, 0, 0, 1, 1], 2), 2)  # x^5+x^4+1
    assert not is_irreducible(Polynomial([1, 0, 0, 0, 1], 3), 3)  # x^4+1 over F3


def test_f16_polynomial_is_unchanged_by_the_fix() -> None:
    """x^4 + x^3 + 1 was the old output for (2, 4) - by luck, since every
    earlier candidate has a root - and element orderings for any future
    psl2_16 config will be indices into a field built on it. The fix must not
    move it."""
    assert find_irreducible_poly(2, 4).coeffs == [1, 0, 0, 1, 1]


@pytest.mark.parametrize(("p", "n"), [(5, 2), (2, 4), (3, 4)])
def test_fallback_fields_satisfy_the_multiplicative_axioms(p: int, n: int) -> None:
    """Zero divisors are what a composite reducing polynomial produces.

    In a genuine field every nonzero element satisfies x^(q-1) = 1 and has a
    working inverse; over a composite modulus the zero divisors fail both.
    """
    field = FiniteField(p, n)
    q = field.q
    one = field.one
    for value in range(1, q):
        element = FieldElement.from_integer(value, field)
        assert element ** (q - 1) == one, f"x^(q-1) != 1 for element {value}"
        assert element * element.inverse() == one, f"no inverse for element {value}"


def test_polynomial_equality_compares_the_modulus() -> None:
    """Regression: __eq__ compared self.p to itself, so [1,1] over F2 equalled
    [1,1] over F3."""
    assert Polynomial([1, 1], 2) != Polynomial([1, 1], 3)
    assert Polynomial([1, 1], 2) == Polynomial([1, 1], 2)
