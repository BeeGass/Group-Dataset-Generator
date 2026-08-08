"""One-line-array renderer: the fixed-width alternative to cycle notation.

Every element renders as exactly ``degree`` integers, and every element of a
group is a permutation of the same point labels, so a rendered element has a
constant character width and prompt width is an affine function of sequence
length. That makes this the control condition for a length sweep, where the
cycle renderer's per-element width variation would otherwise be confounded with
length.
"""

from __future__ import annotations

import contextlib
import re
from collections.abc import Sequence

from gdg.bench.registry import GroupSpec
from gdg.bench.render import Elements, register_renderer

__all__ = ["InlineRenderer"]

# A bracketed group delimits an answer exactly, so it is preferred over a scan
# of the whole text - unless integers stated after it supersede it, which is
# how "restates the factors, then answers in prose" completions score their
# actual answer rather than the echoed factor.
_ARRAY_PATTERN = re.compile(r"\[([^\[\]]*)\]")
# A bracket body may contain nothing but decimal digits, whitespace and
# commas. Anything else - a sign, a decimal point, a word - makes the body
# unreadable as an integer array rather than a source of digit runs to
# harvest: "[0.1, 2]" and "[0 then 1 then 2]" must not be credited as the
# identity, and "[+0, 1, 2]" and "[\u22120, 1, 2]" must not have their signs
# silently dropped.
_CLEAN_BODY = re.compile(r"[\s,0-9]*")
# A standalone integer in free text: a digit run not preceded by a sign
# (ASCII or U+2212 minus), a decimal point, or another digit, and not part of
# a decimal fraction. "0.1" yields nothing; a sentence-final "2." yields 2.
_STANDALONE_INT = re.compile(r"(?<![0-9.+\-\u2212])\d+(?!\.?\d)")


def _format(perm: Sequence[int]) -> str:
    """Render a permutation as a bracketed one-line array.

    Args:
        perm: Permutation in one-line notation.

    Returns:
        The array, e.g. ``"[1, 2, 0]"``.
    """
    return "[" + ", ".join(str(int(x)) for x in perm) + "]"


def _standalone_ints(text: str) -> list[int]:
    """Collect the standalone non-negative integers stated in free text.

    Args:
        text: Raw model output, or a slice of it.

    Returns:
        The integers in written order. Signed tokens, decimal fractions and
        over-long digit runs contribute nothing.
    """
    values: list[int] = []
    for match in _STANDALONE_INT.finditer(text):
        token = match.group()
        # isdecimal(), not isdigit(): isdigit() also accepts superscripts and
        # enclosed digits such as "3²" and "②", which int() then rejects with
        # ValueError. Neither reaches here through \d, which matches Unicode
        # category Nd alone; the guard is kept so the invariant does not
        # depend on the regex. gdg.bench.render.index and .cycle make the
        # same choice.
        if not token.isdecimal():
            continue
        try:
            values.append(int(token))
        except ValueError:
            # CPython refuses int() on more than 4300 digits, and a model
            # stuck repeating a token is precisely how input that long
            # arrives.
            continue
    return values


def _candidates(text: str, degree: int) -> list[tuple[int, ...]]:
    """Collect answer candidates from model output, in positional order.

    Two places can hold the answer. The last bracketed group holds it when the
    model answers in this renderer's own notation, even after restating the
    question. Integers stated after that bracket hold it when the model echoes
    a factor and then answers in prose - "Given [0, 2, 1] . [1, 0, 2], the
    product is 1 2 0." answers 1 2 0, not the echoed factor. The caller takes
    the LAST candidate that spells a permutation, which is how a human reads
    both completions.

    Args:
        text: Raw model output.
        degree: Number of points the permutation acts on.

    Returns:
        Candidate point tuples, ordered by where they appear in the text.
    """
    found: list[tuple[int, ...]] = []
    matches = list(_ARRAY_PATTERN.finditer(text))
    if matches:
        last = matches[-1]
        body = last.group(1)
        if _CLEAN_BODY.fullmatch(body):
            tokens = [tok for tok in re.split(r"[\s,]+", body.strip()) if tok]
            # The count must match exactly, because "[3, 0, 1, 2]" in a
            # degree-3 group is a wrong answer, not the identity that its
            # last three integers happen to spell.
            if len(tokens) == degree and all(tok.isdecimal() for tok in tokens):
                # CPython refuses int() on more than 4300 digits; such a token
                # simply contributes no candidate.
                with contextlib.suppress(ValueError):
                    found.append(tuple(int(tok) for tok in tokens))
        trailing = _standalone_ints(text[last.end() :])
        if len(trailing) >= degree:
            found.append(tuple(trailing[-degree:]))
    else:
        # Unbracketed output such as "0, 1, 2" is common enough to accept, and
        # there is nothing there to delimit the answer except its length.
        loose = _standalone_ints(text)
        if len(loose) >= degree:
            found.append(tuple(loose[-degree:]))
    return found


def _extract_points(text: str, degree: int) -> tuple[int, ...] | None:
    """Pull ``degree`` point labels out of free-form model output.

    Never raises, for the reason given on :meth:`InlineRenderer.parse_answer`.

    Args:
        text: Raw model output.
        degree: Number of points the permutation acts on.

    Returns:
        The last stated candidate that spells a permutation of
        ``range(degree)``, or ``None`` if nothing in the text does.
    """
    points = set(range(degree))
    for candidate in reversed(_candidates(text, degree)):
        if set(candidate) == points and len(candidate) == degree:
            return candidate
    return None


@register_renderer("inline")
class InlineRenderer:
    """Renders permutations as explicit one-line arrays."""

    name = "inline"

    def render_prompt(self, input_ids: Sequence[int], spec: GroupSpec, elements: Elements) -> str:
        """Render the composition question as a product of one-line arrays.

        Args:
            input_ids: Element indices to compose, in order.
            spec: The group being asked about.
            elements: Index-to-permutation mapping from the task file.

        Returns:
            The prompt text.
        """
        factors = " . ".join(_format(elements[i]) for i in input_ids)
        return (
            f"Compute the product {factors} in the group {spec.name.upper()}, a "
            f"permutation group on {spec.degree} points labelled 0 to {spec.degree - 1}. "
            f"Each factor is written in one-line notation: position i holds the image of "
            f"point i. Compose so that the rightmost factor acts on a point first. Answer "
            f"with a single array of {spec.degree} integers in the same notation."
        )

    def render_answer(self, target: int, spec: GroupSpec, elements: Elements) -> str:
        """Render the reference answer as a one-line array.

        Args:
            target: Index of the answer element.
            spec: The group being asked about.
            elements: Index-to-permutation mapping from the task file.

        Returns:
            The answer text.
        """
        return _format(elements[target])

    def parse_answer(self, text: str, spec: GroupSpec, elements: Elements) -> int | None:
        """Parse a one-line array and resolve it to an element index.

        Never raises. A runner scores unparseable output as a wrong answer and
        carries on, so any exception escaping here would abort a whole sweep
        over one piece of model junk.

        Scans ``elements`` linearly, and only ``elements``: a manifest carries
        just the indices its own file references, so a permutation that is a
        real group element but absent from that mapping is correctly
        unresolvable rather than scored under an index the file never names.

        Args:
            text: Raw model output.
            spec: The group the answer is scored against.
            elements: Index-to-permutation mapping from the task file.

        Returns:
            The element index, or ``None`` if the text does not name a
            permutation present in ``elements``.
        """
        candidate = _extract_points(text, spec.degree)
        # _extract_points already keeps only permutations of range(degree);
        # the recheck is belt and braces before the linear scan, and anything
        # it lets through is still only accepted if the scan finds it.
        if candidate is None or sorted(candidate) != list(range(spec.degree)):
            return None
        for index, perm in elements.items():
            if perm == candidate:
                return index
        return None
