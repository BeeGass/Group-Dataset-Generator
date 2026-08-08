"""Cycle-notation renderer: the default for prompting pretrained models.

Cycle notation is compact and self-describing, and its width grows with sequence
length rather than group order, so it scales to the largest groups here. It is
not unique, so :func:`cycles_to_perm` resolves any valid spelling to the same
permutation and hence the same element index.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

import numpy as np

from gdg.bench.compose import compose_sequence, identity
from gdg.bench.registry import GroupSpec
from gdg.bench.render import Elements, register_renderer

__all__ = ["CycleRenderer", "cycles_to_perm", "perm_to_cycles"]

_CYCLE_PATTERN = re.compile(r"\(([^()]*)\)")


def perm_to_cycles(perm: Sequence[int] | np.ndarray) -> str:
    """Render a permutation as disjoint cycles.

    Each cycle starts at its smallest point and the cycles are emitted in
    increasing order of that point, so a permutation has exactly one rendering
    here even though cycle notation itself admits several.

    Args:
        perm: Permutation in one-line notation.

    Returns:
        Cycle notation with fixed points omitted, or ``"()"`` for the identity.

    Example:
        >>> perm_to_cycles([1, 2, 0])
        '(0 1 2)'
    """
    seen = [False] * len(perm)
    cycles: list[str] = []
    for start in range(len(perm)):
        if seen[start] or perm[start] == start:
            seen[start] = True
            continue
        cycle: list[int] = []
        point = start
        while not seen[point]:
            seen[point] = True
            cycle.append(point)
            point = int(perm[point])
        cycles.append("(" + " ".join(str(p) for p in cycle) + ")")
    return "".join(cycles) or "()"


def cycles_to_perm(text: str, degree: int) -> np.ndarray | None:
    """Parse cycle notation into one-line notation.

    Accepts any spelling of the same permutation, tolerates whitespace and
    commas between points, and parses a product of cycles under the section 3
    convention so the rightmost cycle acts on the point first. For the disjoint
    cycles this module emits, that ordering is immaterial.

    Never raises. Callers score unparseable text as a wrong answer and continue,
    so an exception escaping here would abort a whole sweep over one piece of
    model output.

    Args:
        text: Cycle notation, e.g. ``"(0 1 2)(3 4)"``.
        degree: Number of points the permutation acts on.

    Returns:
        The permutation, or ``None`` if the text is malformed, references a
        point outside ``range(degree)``, or repeats a point within one cycle.
    """
    stripped = text.strip()
    if not stripped:
        return None
    # Reject stray characters outside cycle groups.
    if _CYCLE_PATTERN.sub("", stripped).strip():
        return None

    matches = _CYCLE_PATTERN.findall(stripped)
    if not matches:
        return None

    cycle_perms: list[np.ndarray] = []
    for body in matches:
        tokens = [tok for tok in re.split(r"[\s,]+", body.strip()) if tok]
        if not tokens:
            continue  # "()" contributes the identity
        # isdecimal(), not isdigit(): isdigit() also accepts superscript and
        # circled digit characters, which int() then rejects with ValueError.
        # gdg.bench.render.index made the same choice for the same reason.
        # isdecimal() also admits no sign character, so points cannot come out
        # negative and only the upper bound needs checking below.
        if not all(tok.isdecimal() for tok in tokens):
            return None
        # A leading zero means the writer was not spelling one of this group's
        # point labels: "(01 2)" would otherwise parse as the transposition
        # (1 2), crediting text that never named those points.
        if any(len(tok) > 1 and tok.startswith("0") for tok in tokens):
            return None
        try:
            points = [int(tok) for tok in tokens]
        except ValueError:
            # CPython refuses int() on more than 4300 digits, and a model stuck
            # repeating a token is precisely how input that long arrives.
            return None
        if any(p >= degree for p in points) or len(set(points)) != len(points):
            return None
        perm = identity(degree)
        for position, point in enumerate(points):
            perm[point] = points[(position + 1) % len(points)]
        cycle_perms.append(perm)

    if not cycle_perms:
        return identity(degree)
    return compose_sequence(cycle_perms, degree)


@register_renderer("cycle")
class CycleRenderer:
    """Renders composition tasks in standard cycle notation."""

    name = "cycle"

    def render_prompt(self, input_ids: Sequence[int], spec: GroupSpec, elements: Elements) -> str:
        """Render the composition question in cycle notation."""
        factors = " . ".join(perm_to_cycles(elements[i]) for i in input_ids)
        return (
            f"Compute the product {factors} in the group {spec.name.upper()}, "
            f"a permutation group on {spec.degree} points labelled 0 to "
            f"{spec.degree - 1}. Compose so that the rightmost factor acts on a "
            f"point first. Answer in cycle notation."
        )

    def render_answer(self, target: int, spec: GroupSpec, elements: Elements) -> str:
        """Render the reference answer in cycle notation."""
        return perm_to_cycles(elements[target])

    def parse_answer(self, text: str, spec: GroupSpec, elements: Elements) -> int | None:
        """Parse cycle notation and resolve it to an element index.

        Scans ``elements`` linearly. That is acceptable because ``elements``
        holds only the indices referenced by one file, not the whole group.
        """
        perm = cycles_to_perm(text, spec.degree)
        if perm is None:
            return None
        key = tuple(int(x) for x in perm)
        for index, candidate in elements.items():
            if candidate == key:
                return index
        return None
