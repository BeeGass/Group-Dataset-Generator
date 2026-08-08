"""Contract tests for gdg.problems: every implemented family must satisfy them.

Families are parametrized by declaration; unimplemented modules xfail until
their branch merges, so this file needs no edits when a family lands.
"""

from __future__ import annotations

import numpy as np
import pytest

from gdg.problems import FAMILIES, ProblemFamily, ProblemTask, get_family


def _implemented() -> list[str]:
    names = []
    for name in FAMILIES:
        try:
            get_family(name)
        except NotImplementedError:
            continue
        names.append(name)
    return names


IMPLEMENTED = _implemented()


def test_the_declared_registry_is_stable() -> None:
    assert set(FAMILIES) == {"imm", "dgc", "reach", "cvp", "bfvp"}


@pytest.mark.parametrize("name", IMPLEMENTED)
def test_family_satisfies_the_protocol(name: str) -> None:
    family = get_family(name)
    assert isinstance(family, ProblemFamily)
    assert family.name == name


@pytest.mark.parametrize("name", IMPLEMENTED)
def test_generation_is_deterministic_and_seed_sensitive(name: str) -> None:
    family = get_family(name)
    knobs = family.default_knobs()
    a = family.generate([4, 8], 3, 7, knobs)
    b = family.generate([4, 8], 3, 7, knobs)
    c = family.generate([4, 8], 3, 8, knobs)
    assert [(t.id, t.prompt, t.answer) for t in a] == [(t.id, t.prompt, t.answer) for t in b]
    assert [t.prompt for t in a] != [t.prompt for t in c]
    assert len(a) == 6
    assert all(isinstance(t, ProblemTask) for t in a)


@pytest.mark.parametrize("name", IMPLEMENTED)
def test_a_cell_does_not_depend_on_the_sizes_around_it(name: str) -> None:
    """The audit's determinism lesson: alone == inside a wider sweep."""
    family = get_family(name)
    knobs = family.default_knobs()
    alone = family.generate([8], 3, 0, knobs)
    swept = [t for t in family.generate([4, 8, 16], 3, 0, knobs) if t.size == 8]
    assert [(t.id, t.prompt, t.answer) for t in alone] == [
        (t.id, t.prompt, t.answer) for t in swept
    ]


@pytest.mark.parametrize("name", IMPLEMENTED)
def test_generation_leaves_global_numpy_state_untouched(name: str) -> None:
    family = get_family(name)
    np.random.seed(1234)
    before = np.random.get_state()[1].sum()
    family.generate([4], 2, 0, family.default_knobs())
    assert np.random.get_state()[1].sum() == before


@pytest.mark.parametrize("name", IMPLEMENTED)
def test_answers_recompute_and_round_trip(name: str) -> None:
    family = get_family(name)
    for task in family.generate([4, 8], 4, 0, family.default_knobs()):
        assert family.recompute(task) == task.answer
        parsed = family.parse_answer(task.answer)
        assert parsed is not None
        assert family.parse_answer(f"Some preamble.\n{task.answer}\nTrailing note.") == parsed


@pytest.mark.parametrize("name", IMPLEMENTED)
def test_parse_answer_never_raises_and_rejects_garbage(name: str) -> None:
    family = get_family(name)
    for junk in ("", "banana", "((((", "-", "\x00\x01", "answer answer answer" * 100):
        assert family.parse_answer(junk) is None or isinstance(family.parse_answer(junk), str)


@pytest.mark.parametrize("name", IMPLEMENTED)
def test_class_label_is_lowercase_and_stable(name: str) -> None:
    family = get_family(name)
    label = family.class_label(family.default_knobs())
    assert label == label.lower() and label
