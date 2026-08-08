"""Tests for the inline one-line-array renderer.

``gdg.bench.render.inline`` is deliberately **not** imported at module scope.
The registry populates itself lazily, and a module-scope import would register
the renderer as an import side effect, so every lookup below would pass even
with ``inline`` removed from ``_load_builtin_renderers`` -- a break that would
hit every real ``--renderer inline`` caller while leaving this file green. The
one place that needs the class imports it inside the test body, and
``test_lookup_self_populates_...`` re-checks the same thing in a subprocess so
the guarantee does not depend on the order pytest happens to collect tests in.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from gdg.bench import registry
from gdg.bench.groups import build_elements
from gdg.bench.render import Renderer, available_renderers, get_renderer

_REPO_ROOT = Path(__file__).resolve().parents[2]

# Groups small enough to round-trip exhaustively, spanning several families and
# both complexity classes.
_ROUND_TRIP_GROUPS = ["s3", "v4", "c5", "q8", "d6", "a5", "s5"]


def _elements(name: str) -> dict[int, tuple[int, ...]]:
    return {
        i: tuple(int(x) for x in perm) for i, perm in enumerate(build_elements(registry.get(name)))
    }


def _ids(count: int, order: int) -> tuple[int, ...]:
    """Pick ``count`` element indices deterministically, without repeating early."""
    return tuple((7 * k + 3) % order for k in range(count))


def test_inline_renderer_is_registered() -> None:
    assert "inline" in available_renderers()


def test_registered_renderer_satisfies_the_protocol_and_names_itself() -> None:
    """``Manifest.renderer`` records ``renderer.name``, so it must say "inline".

    ``register_renderer`` keeps the decorator argument and the class attribute as
    two separate records of the same fact; a disagreement would mislabel every
    task file written under this renderer.
    """
    renderer = get_renderer("inline")
    assert isinstance(renderer, Renderer)
    assert renderer.name == "inline"


def test_answer_is_a_bracketed_array() -> None:
    spec = registry.get("s3")
    elements = _elements("s3")
    renderer = get_renderer("inline")
    assert elements[0] == (0, 1, 2), "S3's first element is the identity"
    assert renderer.render_answer(0, spec, elements) == "[0, 1, 2]"


def test_render_parse_round_trips_every_element() -> None:
    """Exhaustive over each group, not a prefix: no element may be unreachable."""
    for name in _ROUND_TRIP_GROUPS:
        spec = registry.get(name)
        elements = _elements(name)
        renderer = get_renderer("inline")
        for target in range(spec.order):
            text = renderer.render_answer(target, spec, elements)
            assert renderer.parse_answer(text, spec, elements) == target, (name, target)


def test_every_element_renders_to_the_same_width() -> None:
    """The renderer's entire justification: one element is always one fixed width.

    Checked on D11, whose 11 points include the two-digit label ``10``, so an
    implementation that is fixed-width only while every label is a single digit
    fails here. Every element is a permutation of the same labels, so the
    character count is constant too, not merely the integer count -- and the
    character count is what actually drives prompt width.
    """
    spec = registry.get("d11")
    elements = _elements("d11")
    renderer = get_renderer("inline")
    assert spec.degree > 10, "the point labels must not all be single digits"
    rendered = [renderer.render_answer(t, spec, elements) for t in range(spec.order)]
    assert len({len(text) for text in rendered}) == 1, sorted({len(t) for t in rendered})
    assert {text.count(",") for text in rendered} == {spec.degree - 1}


def test_prompt_width_is_affine_in_sequence_length() -> None:
    """Why this renderer exists as a control: width must be linear in length.

    A fixed per-element width is only useful if it survives into the prompt, so
    this measures ``render_prompt`` rather than ``render_answer``. Successive
    lengths must differ by a constant, and that constant must be non-zero, or
    the "clean linear function of sequence length" claim is empty.
    """
    spec = registry.get("s5")
    elements = _elements("s5")
    renderer = get_renderer("inline")
    widths = [len(renderer.render_prompt(_ids(n, spec.order), spec, elements)) for n in range(1, 9)]
    steps = {widths[i + 1] - widths[i] for i in range(len(widths) - 1)}
    assert len(steps) == 1, dict(zip(range(1, 9), widths, strict=True))
    assert steps != {0}


def test_prompt_mentions_every_input_element() -> None:
    spec = registry.get("s5")
    elements = _elements("s5")
    renderer = get_renderer("inline")
    input_ids = (3, 17, 42)
    prompt = renderer.render_prompt(input_ids, spec, elements)
    for index in input_ids:
        assert renderer.render_answer(index, spec, elements) in prompt


def test_prompt_lists_factors_in_the_order_given() -> None:
    """Composition does not commute, so factor order is part of the question.

    A substring check alone is satisfied by an implementation that reverses or
    sorts ``input_ids``, which would ask a different question than the one the
    reference answer was computed for.
    """
    spec = registry.get("s5")
    elements = _elements("s5")
    renderer = get_renderer("inline")
    input_ids = (3, 17, 42)
    prompt = renderer.render_prompt(input_ids, spec, elements)
    rendered = [renderer.render_answer(i, spec, elements) for i in input_ids]
    assert len(set(rendered)) == len(rendered), "inputs must render distinguishably"
    positions = [prompt.index(text) for text in rendered]
    assert positions == sorted(positions)


def test_prompt_states_the_same_composition_convention_as_the_cycle_renderer() -> None:
    """The two renderers pose the same question, so they must state one convention.

    :mod:`gdg.bench.compose` defines the product so the **last** factor listed
    acts on a point first, and every reference answer is computed that way. A
    prompt phrased "apply A, then B" instructs the opposite order, and nothing
    else in this file would notice: the round-trip tests never read the prompt.
    """
    spec = registry.get("s5")
    elements = _elements("s5")
    convention = "rightmost factor acts on a point first"
    cycle_prompt = get_renderer("cycle").render_prompt((1, 2, 3), spec, elements)
    inline_prompt = get_renderer("inline").render_prompt((1, 2, 3), spec, elements)
    assert convention in cycle_prompt, "the cycle renderer is the reference wording"
    assert convention in inline_prompt


def test_prompt_names_the_group_and_the_point_labels() -> None:
    """One-line arrays are meaningless without saying what the positions denote."""
    spec = registry.get("s5")
    elements = _elements("s5")
    prompt = get_renderer("inline").render_prompt((1, 2), spec, elements)
    assert "S5" in prompt
    assert "0 to 4" in prompt


def test_parse_tolerates_missing_brackets_and_extra_prose() -> None:
    spec = registry.get("s3")
    elements = _elements("s3")
    renderer = get_renderer("inline")
    assert renderer.parse_answer("0, 1, 2", spec, elements) == 0
    assert renderer.parse_answer("The answer is [0, 1, 2].", spec, elements) == 0
    assert renderer.parse_answer("[0, 1, 2]\n", spec, elements) == 0
    assert renderer.parse_answer("0 1 2", spec, elements) == 0


def test_parse_reads_the_last_array_when_the_question_is_echoed() -> None:
    """Restating the factors before answering is ordinary model behaviour.

    S3's element 3 is ``[1, 2, 0]``; an echo of two other elements ahead of it
    must not be mistaken for the answer.
    """
    spec = registry.get("s3")
    elements = _elements("s3")
    renderer = get_renderer("inline")
    text = "Given [0, 2, 1] . [1, 0, 2], the product is [1, 2, 0]."
    assert elements[3] == (1, 2, 0)
    assert renderer.parse_answer(text, spec, elements) == 3


def test_parse_rejects_wrong_length_and_non_permutations() -> None:
    spec = registry.get("s3")
    elements = _elements("s3")
    renderer = get_renderer("inline")
    assert renderer.parse_answer("[0, 1]", spec, elements) is None
    assert renderer.parse_answer("[0, 0, 0]", spec, elements) is None
    assert renderer.parse_answer("[0, 1, 3]", spec, elements) is None  # point past the degree
    assert renderer.parse_answer("[]", spec, elements) is None
    assert renderer.parse_answer("nothing here", spec, elements) is None


def test_parse_rejects_an_oversized_array_rather_than_reading_its_tail() -> None:
    """A degree-4 answer in a degree-3 group is wrong, not the identity.

    ``[3, 0, 1, 2]`` ends in ``0, 1, 2``, so a parser that simply takes the last
    ``degree`` integers credits it as the identity -- a wrong answer scored
    correct, which is worse than refusing to parse. The brackets say exactly how
    many points the model meant, so a bracketed answer of the wrong length is
    rejected outright.
    """
    spec = registry.get("s3")
    elements = _elements("s3")
    renderer = get_renderer("inline")
    assert renderer.parse_answer("[3, 0, 1, 2]", spec, elements) is None
    assert renderer.parse_answer("[0, 1, 2, 3]", spec, elements) is None


def test_parse_rejects_empty_or_whitespace_only_text() -> None:
    """An empty generation is among the most common things a runner sees.

    It must score as wrong rather than as the identity, which is a real element
    and would otherwise be credited whenever the answer happened to be it.
    """
    spec = registry.get("s3")
    elements = _elements("s3")
    renderer = get_renderer("inline")
    assert elements[0] == (0, 1, 2), "the identity is a real, creditable element"
    assert renderer.parse_answer("", spec, elements) is None
    assert renderer.parse_answer("   \n", spec, elements) is None
    assert renderer.parse_answer("[]", spec, elements) is None


@pytest.mark.parametrize(
    ("text", "why"),
    [
        pytest.param("[3², 1, 2]", "isdigit() accepts superscripts", id="superscript"),
        pytest.param("[②, 1, 2]", "isdigit() accepts enclosed digits", id="enclosed"),
        pytest.param(f"[{'1' * 5000}, 0, 2]", "int() refuses over 4300 digits", id="oversized"),
        pytest.param("[-1, -2, -3]", "negative point labels", id="negative"),
    ],
)
def test_parse_returns_none_rather_than_raising(text: str, why: str) -> None:
    """Junk must come back as None, never as an exception.

    That is the entire reason ``parse_answer`` returns ``int | None``: a runner
    scores a parse failure as a wrong answer and keeps going, so anything raised
    here aborts a whole sweep over one piece of model output. The five-thousand
    digit case is the one that actually reaches ``int()`` -- it passes every
    digit predicate and still raises, and a model stuck repeating a token is
    exactly how input that long arrives.
    """
    spec = registry.get("s3")
    renderer = get_renderer("inline")
    assert renderer.parse_answer(text, spec, _elements("s3")) is None, why


def test_parse_rejects_signed_zero_rather_than_crediting_the_identity() -> None:
    """``int("-0")`` is ``0``, so a sign-blind parser scores this as the identity.

    ``[-0, 1, 2]`` is the only shape where dropping the sign still yields a valid
    permutation, so it is the one case that separates a parser which rejects
    signed tokens from one which merely happens to fail the permutation check.
    """
    spec = registry.get("s3")
    elements = _elements("s3")
    renderer = get_renderer("inline")
    assert int("-0") == 0, "the trap this guards against"
    assert renderer.parse_answer("[-0, 1, 2]", spec, elements) is None


def test_parse_returns_none_for_a_permutation_outside_the_group() -> None:
    """A transposition is a valid S5 permutation but is odd, so it is not in A5."""
    spec = registry.get("a5")
    elements = _elements("a5")
    renderer = get_renderer("inline")
    assert (1, 0, 2, 3, 4) not in set(elements.values())
    assert renderer.parse_answer("[1, 0, 2, 3, 4]", spec, elements) is None


def test_parse_returns_none_for_an_element_absent_from_the_supplied_subset() -> None:
    """A manifest carries only the indices its file references, not the group.

    Resolving against the whole group rather than the mapping handed in would
    credit an answer the file never mentions, and score it under an index the
    reader cannot look up.
    """
    spec = registry.get("s5")
    full = _elements("s5")
    subset = {index: full[index] for index in (0, 5, 11)}
    renderer = get_renderer("inline")
    absent = full[7]
    text = "[" + ", ".join(str(p) for p in absent) + "]"
    assert renderer.parse_answer(text, spec, subset) is None
    assert renderer.parse_answer(text, spec, full) == 7


def test_renderer_registration_returns_the_class_not_the_instance() -> None:
    """The decorator registers an instance but must hand back the class.

    Returning the instance would rebind the module-level name, so
    ``InlineRenderer`` would stop being constructible or subclassable.

    The import is local: at module scope it would register the renderer as a
    side effect and mask a broken ``_load_builtin_renderers``.
    """
    from gdg.bench.render.inline import InlineRenderer

    assert isinstance(InlineRenderer, type)
    assert isinstance(get_renderer("inline"), InlineRenderer)


def test_lookup_self_populates_without_the_caller_importing_the_renderer() -> None:
    """``--renderer inline`` must work for a caller that never imports the module.

    A fresh interpreter is the only order-independent way to check this. Within
    one pytest session any earlier import of ``gdg.bench.render.inline`` -- from
    the local import above, or from a future test module -- registers it as a
    side effect, so an in-process assertion could pass against a
    ``_load_builtin_renderers`` that had dropped it.
    """
    source = (
        "import sys\n"
        "from gdg.bench.render import available_renderers, get_renderer\n"
        "assert 'gdg.bench.render.inline' not in sys.modules, 'imported eagerly'\n"
        "assert get_renderer('inline').name == 'inline'\n"
        "assert 'inline' in available_renderers()\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", source],
        cwd=_REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


# ---------------------------------------------------------------------------
# Scoring strictness (2026-08 audit): what must NOT be credited
# ---------------------------------------------------------------------------

_S3_IDENTITY_IMPOSTORS = [
    "[+0, 1, 2]",  # plus sign silently dropped by the old digit-run harvest
    "[\u22120, 1, 2]",  # U+2212 minus, ditto
    "[-0, 1, 2]",  # ASCII minus
    "[0.1, 2]",  # fraction chopped into 0 and 1 by the old harvest
    "[0 then 1 then 2]",  # words between digit runs
    "[0; 1; 2]",  # non-list separators
    "0.1, 2",  # unbracketed fraction
]


@pytest.mark.parametrize("text", _S3_IDENTITY_IMPOSTORS)
def test_junk_that_merely_contains_the_right_digits_is_not_credited(text: str) -> None:
    """A bracket body is an integer array or it is nothing.

    The old parser harvested digit runs out of arbitrary bracket junk, so all
    of these scored as the identity. Each must now be unparseable.
    """
    spec = registry.get("s3")
    elements = _elements("s3")
    renderer = get_renderer("inline")
    assert renderer.parse_answer(text, spec, elements) is None


def test_an_answer_stated_after_an_echoed_factor_wins() -> None:
    """The last stated answer is the answer, bracketed or not.

    "Given [0, 2, 1] . [1, 0, 2], the product is 1 2 0." used to score the
    echoed second factor, because the old parser preferred the last bracket
    unconditionally. The stated product must win.
    """
    spec = registry.get("s3")
    elements = _elements("s3")
    renderer = get_renderer("inline")

    text = "Given [0, 2, 1] . [1, 0, 2], the product is 1 2 0."
    assert renderer.parse_answer(text, spec, elements) == elements_index(elements, (1, 2, 0))

    bracketed = "Given [0, 2, 1] . [1, 0, 2], the product is [1, 2, 0]."
    assert renderer.parse_answer(bracketed, spec, elements) == elements_index(elements, (1, 2, 0))


def test_prompt_echo_after_a_bracketed_answer_does_not_override_it() -> None:
    """Trailing integers only supersede the bracket when they spell an answer.

    A completion that ends by restating the question's prose ("... on 3 points
    labelled 0 to 2.") has trailing digits that are not a permutation; the
    bracketed answer before them must still score.
    """
    spec = registry.get("s3")
    elements = _elements("s3")
    renderer = get_renderer("inline")
    text = "[1, 2, 0] in the group S3, a permutation group on 3 points labelled 0 to 2."
    assert renderer.parse_answer(text, spec, elements) == elements_index(elements, (1, 2, 0))


def elements_index(elements: dict[int, tuple[int, ...]], perm: tuple[int, ...]) -> int:
    """Index of ``perm`` in the manifest mapping, for expected values."""
    for index, candidate in elements.items():
        if candidate == perm:
            return index
    raise AssertionError(f"{perm} is not an element of the fixture group")
