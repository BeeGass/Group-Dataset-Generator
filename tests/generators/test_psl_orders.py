"""Every PSL group must build the group its name claims.

Four of these (psl2_4, psl2_8, psl2_9, psl3_4) built a proper subgroup before
this task, in both the code and the published v1 dataset. Every affected case
has q a proper prime power, so the guard is: does the constructed order match
the closed form for all q, prime or not?
"""

from math import gcd

import numpy as np
import pytest

from gdg.bench import registry
from gdg.bench.compose import compose_sequence
from gdg.bench.groups import build_elements
from gdg.bench.table import build_index


def psl_order(dim: int, q: int) -> int:
    """Closed-form order of PSL(dim, q).

    Args:
        dim: Dimension of the linear group, either 2 or 3.
        q: Size of the finite field.

    Returns:
        The order of PSL(``dim``, ``q``).

    Raises:
        ValueError: If no closed form is wired up for ``dim``.
    """
    if dim == 2:
        return q * (q * q - 1) // gcd(2, q - 1)
    if dim == 3:
        return q**3 * (q**3 - 1) * (q**2 - 1) // gcd(3, q - 1)
    raise ValueError(f"no closed form wired up for dim={dim}")


PSL_GROUPS = [
    ("psl2_2", 2, 2),
    ("psl2_3", 2, 3),
    ("psl2_4", 2, 4),
    ("psl2_5", 2, 5),
    ("psl2_7", 2, 7),
    ("psl2_8", 2, 8),
    ("psl2_9", 2, 9),
    ("psl2_11", 2, 11),
    ("psl3_2", 3, 2),
    ("psl3_3", 3, 3),
    ("psl3_4", 3, 4),
    ("psl3_5", 3, 5),
]


@pytest.mark.parametrize(("name", "dim", "q"), PSL_GROUPS)
def test_psl_builds_the_group_its_name_claims(name: str, dim: int, q: int) -> None:
    spec = registry.get(name)
    assert len(build_elements(spec)) == psl_order(dim, q), (
        f"{name} enumerates a proper subgroup; it is not PSL({dim},{q})"
    )


@pytest.mark.parametrize(("name", "dim", "q"), PSL_GROUPS)
def test_psl_registry_order_matches_the_closed_form(name: str, dim: int, q: int) -> None:
    assert registry.get(name).order == psl_order(dim, q)


@pytest.mark.slow
@pytest.mark.parametrize("name", ["psl2_4", "psl2_8", "psl2_9", "psl3_4"])
def test_repaired_psl_groups_are_closed(name: str) -> None:
    """Closure is the property a wrong generating set silently preserves."""
    spec = registry.get(name)
    elements = build_elements(spec)
    index = build_index(elements)
    rng = np.random.default_rng(0)
    for _ in range(300):
        i, j = rng.integers(0, len(elements), size=2)
        product = compose_sequence([elements[i], elements[j]], spec.degree)
        assert tuple(int(x) for x in product) in index


def test_solvability_labels_match_the_repaired_groups() -> None:
    """psl2_4 and psl2_8 were labelled nc1 while building solvable groups."""
    assert registry.get("psl2_4").solvable is False  # PSL(2,4) = A5
    assert registry.get("psl2_8").solvable is False  # PSL(2,8) is simple
    assert registry.get("psl2_9").solvable is False  # PSL(2,9) = A6
    assert registry.get("psl3_4").solvable is False  # PSL(3,4) is simple
