"""Tests for the answer-span extraction in scripts/benchmark_llm.py.

The cycle parser is strict by design, so the runner owns extraction; these
pin the extraction rules against the completion shapes observed in real runs
(LaTeX boxes, escaped spacing, trailing prose parentheticals).
"""

import importlib.util
from pathlib import Path

_SPEC = importlib.util.spec_from_file_location(
    "benchmark_llm", Path(__file__).resolve().parents[2] / "scripts" / "benchmark_llm.py"
)
# spec_from_file_location returns None for a path it cannot load, so the
# assertion has to come before the spec is used, not after: a missing script
# would otherwise surface as an AttributeError on None during collection.
assert _SPEC is not None and _SPEC.loader is not None
_MODULE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MODULE)
extract_answer_span = _MODULE.extract_answer_span


def test_boxed_latex_with_escaped_spaces_wins() -> None:
    text = r"Long derivation... $$\boxed{(0\ 9\ 8\ 7\ 6\ 5\ 4\ 3\ 2\ 1)}$$"
    assert extract_answer_span(text, "cycle") == "(0  9  8  7  6  5  4  3  2  1)"


def test_last_boxed_wins_over_earlier_ones() -> None:
    text = r"First guess \boxed{(0 1)} ... correcting: \boxed{(1 2)}"
    assert extract_answer_span(text, "cycle") == "(1 2)"


def test_last_cycle_span_wins_in_free_text() -> None:
    text = "maybe (0 1)? No - recomputing gives (2 3 4)."
    assert extract_answer_span(text, "cycle") == "(2 3 4)"


def test_multi_cycle_product_is_kept_whole() -> None:
    text = r"\boxed{(1\,3\,9\,7)(2\,6\,8\,4)}"
    span = extract_answer_span(text, "cycle")
    assert span.count("(") == 2 and span.endswith(")")


def test_trailing_prose_parenthetical_does_not_shadow_the_answer() -> None:
    text = "The product is (0 2)(1 4 3). (0 and 5 are fixed points and are omitted.)"
    assert extract_answer_span(text, "cycle") == "(0 2)(1 4 3)"


def test_identity_spelling_survives() -> None:
    assert extract_answer_span("it is the identity: ()", "cycle") == "()"


def test_no_span_returns_the_original_text() -> None:
    assert extract_answer_span("no cycles here", "cycle") == "no cycles here"


def test_non_cycle_renderers_pass_through_untouched() -> None:
    text = "The answer is [1, 0, 2]."
    assert extract_answer_span(text, "inline") == text
    assert extract_answer_span(text, "index") == text
