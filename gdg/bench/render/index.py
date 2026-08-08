"""Raw-index renderer, matching the published corpus format.

Only meaningful for models trained from scratch on a fixed group, which learn
what each label denotes. A pretrained LLM cannot use this format, because the
labels are arbitrary to it.
"""

from __future__ import annotations

from collections.abc import Sequence

from gdg.bench.registry import GroupSpec
from gdg.bench.render import Elements, register_renderer

__all__ = ["IndexRenderer"]


@register_renderer("index")
class IndexRenderer:
    """Renders inputs and answers as bare element indices."""

    name = "index"

    def render_prompt(self, input_ids: Sequence[int], spec: GroupSpec, elements: Elements) -> str:
        """Render the input as space-separated indices."""
        return " ".join(str(i) for i in input_ids)

    def render_answer(self, target: int, spec: GroupSpec, elements: Elements) -> str:
        """Render the answer as a bare index."""
        return str(target)

    def parse_answer(self, text: str, spec: GroupSpec, elements: Elements) -> int | None:
        """Parse a bare index, returning None if absent or out of range.

        Never raises. A runner scores unparseable output as a wrong answer and
        carries on, so any exception escaping here would abort a whole sweep
        over one piece of model junk.
        """
        stripped = text.strip()
        # isdecimal(), not isdigit(): isdigit() also accepts superscripts and
        # enclosed digits such as "3²" and "②", which int() then
        # rejects with ValueError.
        if not stripped.isdecimal():
            return None
        try:
            value = int(stripped)
        except ValueError:
            # CPython refuses int() on more than 4300 digits, and a model stuck
            # repeating a token is precisely how input that long arrives.
            return None
        # The lower bound cannot trip while the guard above is isdecimal(), which
        # admits no sign character. It is kept so the accepted range stays stated
        # in one place if that guard is ever loosened.
        return value if 0 <= value < spec.order else None
