"""One-line-array renderer: the fixed-width alternative to cycle notation.

Every element renders as exactly ``degree`` integers, and every element of a
group is a permutation of the same point labels, so a rendered element has a
constant character width and prompt width is an affine function of sequence
length. That makes this the control condition for a length sweep, where the
cycle renderer's per-element width variation would otherwise be confounded with
length.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

from gdg.bench.registry import GroupSpec
from gdg.bench.render import Elements, register_renderer

__all__ = ["InlineRenderer"]

# A bracketed group delimits an answer exactly, so it is preferred over a scan
# of the whole text. The integer pattern keeps a leading sign rather than
# skipping it, so that a signed token can be rejected instead of silently
# losing its minus.
_ARRAY_PATTERN = re.compile(r"\[([^\[\]]*)\]")
_INT_PATTERN = re.compile(r"-?\d+")


def _format(perm: Sequence[int]) -> str:
    """Render a permutation as a bracketed one-line array.

    Args:
        perm: Permutation in one-line notation.

    Returns:
        The array, e.g. ``"[1, 2, 0]"``.
    """
    return "[" + ", ".join(str(int(x)) for x in perm) + "]"


def _extract_points(text: str, degree: int) -> tuple[int, ...] | None:
    """Pull ``degree`` point labels out of free-form model output.

    Never raises, for the reason given on :meth:`InlineRenderer.parse_answer`.

    Args:
        text: Raw model output.
        degree: Number of points the permutation acts on.

    Returns:
        The point labels in the order written, or ``None`` if the text does not
        hold exactly ``degree`` non-negative integers where the answer belongs.
    """
    arrays = _ARRAY_PATTERN.findall(text)
    if arrays:
        # This renderer emits brackets, so where the output has them the last
        # group is the answer: a model that restates the question before
        # answering is still read correctly. The count must match exactly,
        # because "[3, 0, 1, 2]" in a degree-3 group is a wrong answer, not the
        # identity that its last three integers happen to spell.
        tokens = _INT_PATTERN.findall(arrays[-1])
        if len(tokens) != degree:
            return None
    else:
        # Unbracketed output such as "0, 1, 2" is common enough to accept, and
        # there is nothing there to delimit the answer except its length.
        tokens = _INT_PATTERN.findall(text)
        if len(tokens) < degree:
            return None
        tokens = tokens[-degree:]
    # isdecimal(), not isdigit(): isdigit() also accepts superscripts and
    # enclosed digits such as "3²" and "②", which int() then rejects with
    # ValueError. Neither reaches here through \d, which matches Unicode
    # category Nd alone, but the guard is what rejects a signed token:
    # int("-0") is 0, so "[-0, 1, 2]" would otherwise be credited as the
    # identity. gdg.bench.render.index and .cycle make the same choice.
    if not all(tok.isdecimal() for tok in tokens):
        return None
    try:
        return tuple(int(tok) for tok in tokens)
    except ValueError:
        # CPython refuses int() on more than 4300 digits, and a model stuck
        # repeating a token is precisely how input that long arrives.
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
        # The sorted comparison is a cheap pre-filter, not the decision: it
        # rejects repeats and out-of-range points before the linear scan, but
        # anything it lets through is still only accepted if the scan finds it.
        if candidate is None or sorted(candidate) != list(range(spec.degree)):
            return None
        for index, perm in elements.items():
            if perm == candidate:
                return index
        return None
