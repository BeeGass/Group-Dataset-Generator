"""Tests for the cycle-notation renderer.

``perm_to_cycles`` and ``cycles_to_perm`` are tested directly, so this module
imports ``gdg.bench.render.cycle`` at scope and thereby registers the renderer as
an import side effect. Every in-process ``get_renderer("cycle")`` below therefore
passes whether or not the module is listed in ``_load_builtin_renderers``. Only
``test_lookup_self_populates_...`` covers that listing, and it needs a subprocess
to do so; do not rewrite it to run in process.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from gdg.bench import registry
from gdg.bench.groups import build_elements
from gdg.bench.render import get_renderer
from gdg.bench.render.cycle import cycles_to_perm, perm_to_cycles

_REPO_ROOT = Path(__file__).resolve().parents[2]


def _elements(name: str) -> dict[int, tuple[int, ...]]:
    return {
        i: tuple(int(x) for x in perm) for i, perm in enumerate(build_elements(registry.get(name)))
    }


def _parse(text: str, degree: int) -> list[int]:
    """Parse text that is expected to be valid, narrowing away the None case."""
    perm = cycles_to_perm(text, degree)
    assert perm is not None, f"expected {text!r} to parse"
    return [int(x) for x in perm]


def test_identity_renders_as_empty_cycle() -> None:
    assert perm_to_cycles(np.array([0, 1, 2])) == "()"


def test_known_cycle_renderings() -> None:
    assert perm_to_cycles(np.array([1, 2, 0])) == "(0 1 2)"
    assert perm_to_cycles(np.array([1, 0, 2])) == "(0 1)"
    assert perm_to_cycles(np.array([1, 0, 3, 2])) == "(0 1)(2 3)"


def test_parse_identity() -> None:
    assert _parse("()", 3) == [0, 1, 2]


def test_parse_is_insensitive_to_cycle_spelling() -> None:
    """(0 1 2), (1 2 0) and (2 0 1) denote the same permutation."""
    expected = [1, 2, 0]
    for text in ["(0 1 2)", "(1 2 0)", "(2 0 1)"]:
        assert _parse(text, 3) == expected


def test_parse_is_insensitive_to_disjoint_cycle_order() -> None:
    assert _parse("(0 1)(2 3)", 4) == _parse("(2 3)(0 1)", 4)


def test_parse_composes_non_disjoint_cycles_rightmost_first() -> None:
    """Pins the section 3 convention, which disjoint cycles cannot distinguish.

    Every other parsing test uses disjoint cycles, where the composition order is
    immaterial, so an implementation that composed left-to-right would pass all
    of them while contradicting :mod:`gdg.bench.compose` and the prompt text.

    Applying ``(0 2)`` first and then ``(0 1)`` sends 0 to 2, 1 to 0 and 2 to 1.
    Composing the other way round would give ``[1, 2, 0]`` instead.
    """
    assert _parse("(0 1)(0 2)", 3) == [2, 0, 1]


def test_parse_tolerates_whitespace_and_commas() -> None:
    assert _parse(" ( 0 , 1 , 2 ) ", 3) == [1, 2, 0]


def test_parse_rejects_malformed_input() -> None:
    assert cycles_to_perm("(0 1", 3) is None
    assert cycles_to_perm("(0 9)", 3) is None  # point outside the degree
    assert cycles_to_perm("(0 0)", 3) is None  # repeated point
    assert cycles_to_perm("garbage", 3) is None
    assert cycles_to_perm("(0 1) trailing", 3) is None  # stray text outside a cycle


def test_parse_rejects_empty_or_whitespace_only_text() -> None:
    """An empty generation is among the most common things a runner sees.

    It must score as wrong, not as the identity, which is a real element and
    would otherwise be credited whenever the answer happened to be ``"()"``.
    """
    assert cycles_to_perm("", 3) is None
    assert cycles_to_perm("   \n", 3) is None


@pytest.mark.parametrize(
    ("text", "why"),
    [
        pytest.param("(3²)", "isdigit() accepts superscripts", id="superscript"),
        pytest.param("(②)", "isdigit() accepts enclosed digits", id="enclosed"),
        pytest.param("(-1)", "a negative point", id="negative"),
        pytest.param(f"({'1' * 5000})", "int() refuses more than 4300 digits", id="oversized"),
    ],
)
def test_parse_returns_none_rather_than_raising(text: str, why: str) -> None:
    """Junk between the parentheses must come back as None, never as an exception.

    That is the whole reason parse_answer returns None: a runner scores a parse
    failure as a wrong answer and keeps going, so anything raised here aborts a
    sweep over one piece of model output. ``"3²"`` and ``"②"`` are True for
    isdigit() but ValueError for int(), so a digit guard built on isdigit()
    lets them through to raise. Five thousand digits pass isdecimal() too and
    still raise, and a model stuck repeating a token is exactly how input that
    long arrives.
    """
    spec = registry.get("s3")
    renderer = get_renderer("cycle")
    assert cycles_to_perm(text, 3) is None, why
    assert renderer.parse_answer(text, spec, _elements("s3")) is None, why


def test_render_parse_round_trip_across_groups() -> None:
    for name in ["s3", "s5", "a5", "c5", "d6", "q8"]:
        spec = registry.get(name)
        elements = _elements(name)
        renderer = get_renderer("cycle")
        for target in range(min(spec.order, 60)):
            text = renderer.render_answer(target, spec, elements)
            assert renderer.parse_answer(text, spec, elements) == target, (name, target)


def test_prompt_mentions_every_input_element() -> None:
    spec = registry.get("s5")
    elements = _elements("s5")
    renderer = get_renderer("cycle")
    prompt = renderer.render_prompt((3, 17, 42), spec, elements)
    for index in (3, 17, 42):
        assert perm_to_cycles(np.array(elements[index])) in prompt


def test_prompt_lists_factors_in_the_order_given() -> None:
    """Composition does not commute, so factor order is part of the question.

    A substring check alone is satisfied by an implementation that reverses or
    sorts ``input_ids``, which would ask a different question than the one the
    reference answer was computed for.
    """
    spec = registry.get("s5")
    elements = _elements("s5")
    renderer = get_renderer("cycle")
    input_ids = (3, 17, 42)
    prompt = renderer.render_prompt(input_ids, spec, elements)
    rendered = [perm_to_cycles(np.array(elements[i])) for i in input_ids]
    assert len(set(rendered)) == len(rendered), "inputs must render distinguishably"
    positions = [prompt.index(text) for text in rendered]
    assert positions == sorted(positions)


def test_lookup_self_populates_without_the_caller_importing_the_renderer() -> None:
    """``--renderer cycle`` must work for a caller that never imports the module.

    A fresh interpreter is the only honest way to check this. This module imports
    ``gdg.bench.render.cycle`` at scope for the helper functions, which registers
    the renderer, so an in-process assertion passes even with ``cycle`` removed
    from ``_load_builtin_renderers`` -- verified by mutation, not assumed.
    """
    source = (
        "import sys\n"
        "from gdg.bench.render import available_renderers, get_renderer\n"
        "assert 'gdg.bench.render.cycle' not in sys.modules, 'imported eagerly'\n"
        "assert get_renderer('cycle').name == 'cycle'\n"
        "assert 'cycle' in available_renderers()\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", source],
        cwd=_REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_parse_returns_none_for_permutation_outside_the_group() -> None:
    """A valid S5 permutation that is not in A5 must not resolve."""
    spec = registry.get("a5")
    elements = _elements("a5")
    renderer = get_renderer("cycle")
    assert renderer.parse_answer("(0 1)", spec, elements) is None


def test_leading_zero_points_are_rejected() -> None:
    """ "(01 2)" is not a spelling of the transposition (1 2).

    int("01") == 1 made the old parser credit it. A leading zero means the
    writer was not naming this group's point labels.
    """
    assert cycles_to_perm("(01 2)", 3) is None
    assert cycles_to_perm("(0 01)", 3) is None
    # A bare "0" is a real label and must keep working.
    assert cycles_to_perm("(0 1)", 3) is not None
    # Multi-digit labels without a leading zero are untouched.
    assert cycles_to_perm("(0 12)", 13) is not None
