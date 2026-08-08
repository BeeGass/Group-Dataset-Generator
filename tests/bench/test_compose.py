"""Tests for the normative composition convention."""

import numpy as np
import pytest

from gdg.bench.compose import compose_sequence, identity


def test_identity_is_arange():
    assert identity(4).tolist() == [0, 1, 2, 3]


def test_worked_example_from_spec():
    """S_3 with a = (0 1 2), b = (0 1). Hand-checkable, see spec section 3."""
    a = np.array([1, 2, 0])
    b = np.array([1, 0, 2])
    assert compose_sequence([a, b], degree=3).tolist() == [2, 1, 0]
    assert compose_sequence([b, a], degree=3).tolist() == [0, 2, 1]


def test_order_matters_for_non_abelian_group():
    a = np.array([1, 2, 0])
    b = np.array([1, 0, 2])
    assert compose_sequence([a, b], 3).tolist() != compose_sequence([b, a], 3).tolist()


def test_empty_sequence_is_identity():
    assert compose_sequence([], degree=5).tolist() == [0, 1, 2, 3, 4]


def test_last_element_acts_on_the_point_first():
    """The discriminating property: fold from the right.

    Note: do NOT replace this with the palindrome-inverse property
    compose(seq + reversed(inverses)) == identity. That was measured to hold
    200/200 under BOTH this convention and the reversed one, so it cannot
    catch the bug this test exists to prevent.
    """
    rng = np.random.default_rng(0)
    degree = 6
    for _ in range(50):
        seq = [rng.permutation(degree) for _ in range(5)]
        result = compose_sequence(seq, degree)
        for x in range(degree):
            y = x
            for p in reversed(seq):
                y = int(p[y])
            assert int(result[x]) == y


def test_rejects_wrong_degree():
    with pytest.raises(ValueError, match="degree"):
        compose_sequence([np.array([1, 0])], degree=3)


def test_the_module_docstring_worked_example_runs() -> None:
    """Execute compose.py's doctest, which default addopts never run.

    The module docstring carries the normative worked example of the
    composition convention; without --doctest-modules in addopts it was
    documentation only. Running it here makes the example load-bearing.
    """
    import doctest

    import gdg.bench.compose

    result = doctest.testmod(gdg.bench.compose)
    assert result.attempted >= 2, "the worked example has disappeared"
    assert result.failed == 0
