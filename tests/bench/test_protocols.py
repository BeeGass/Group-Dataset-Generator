"""Conformance tests for the GroupGenerator Protocol."""

import numpy as np

from gdg.bench.protocols import GroupGenerator
from gdg.generators import (
    AlternatingGroupGenerator,
    CyclicGroupGenerator,
    DihedralGroupGenerator,
    ElementaryAbelianGroupGenerator,
    FrobeniusGroupGenerator,
    KleinFourGroupGenerator,
    MathieuGroupGenerator,
    PSLGroupGenerator,
    QuaternionGroupGenerator,
    SymmetricGroupGenerator,
)

# One instance per family. The annotation is the load-bearing part: any family
# that drifts from the Protocol fails `mypy`/`ty` here before a test can run.
# Constructors only store parameters, so building this list is cheap.
GENERATORS: list[GroupGenerator] = [
    SymmetricGroupGenerator(n=3),
    AlternatingGroupGenerator(n=3),
    CyclicGroupGenerator(n=3),
    DihedralGroupGenerator(n=3),
    KleinFourGroupGenerator(),
    QuaternionGroupGenerator(k=3),
    ElementaryAbelianGroupGenerator(p=2, k=2),
    FrobeniusGroupGenerator(n=20),
    PSLGroupGenerator(dim=2, p=3, n=1),
    MathieuGroupGenerator(n=11),
]


def test_every_family_is_covered() -> None:
    assert len(GENERATORS) == 10
    assert len({type(gen).__name__ for gen in GENERATORS}) == 10


def test_every_family_satisfies_the_protocol() -> None:
    for gen in GENERATORS:
        assert isinstance(gen, GroupGenerator), type(gen).__name__


def test_group_name_is_a_string() -> None:
    for gen in GENERATORS:
        name = gen.get_group_name()
        assert isinstance(name, str)
        assert name


def test_generate_group_is_nullary_and_returns_permutations() -> None:
    """Calling through the Protocol proves the nullary signature is real."""
    for gen in GENERATORS:
        elements = gen.generate_group()
        assert elements
        degree = len(elements[0])
        for perm in elements:
            assert isinstance(perm, np.ndarray)
            assert len(perm) == degree
        # Every element must be a permutation of range(degree).
        assert sorted(int(x) for x in elements[0]) == list(range(degree))
