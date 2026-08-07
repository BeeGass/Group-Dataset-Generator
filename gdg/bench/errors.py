"""Exception hierarchy for the benchmark core.

These are caught only at the CLI boundary in :mod:`gdg.cli`, which renders them
as a one-line message and a non-zero exit code.
"""

from collections.abc import Sequence

import numpy as np

__all__ = [
    "GdgError",
    "GroupNotClosedError",
    "RendererError",
    "TaskFileError",
    "UnknownGroupError",
]


class GdgError(Exception):
    """Base class for every error this package raises deliberately."""


class UnknownGroupError(GdgError):
    """Raised when a group name is not in the registry."""

    def __init__(self, name: str, suggestions: Sequence[str] = ()) -> None:
        self.name = name
        self.suggestions = tuple(suggestions)
        message = f"unknown group {name!r}"
        if self.suggestions:
            message += f"; did you mean {', '.join(self.suggestions)}?"
        super().__init__(message)


class GroupNotClosedError(GdgError):
    """Raised when a permutation is absent from the enumerated element set.

    This signals a real defect in element enumeration, not a lookup miss to be
    worked around. When the permutation arose from composing two known elements,
    both operand indices are recorded so the failure can be reproduced.
    """

    def __init__(
        self,
        group: str,
        perm: np.ndarray,
        left_index: int | None = None,
        right_index: int | None = None,
    ) -> None:
        self.group = group
        self.perm = perm
        self.left_index = left_index
        self.right_index = right_index
        listed = [int(x) for x in perm]
        if left_index is None or right_index is None:
            message = (
                f"group {group!r} is not closed: permutation {listed} is not in the "
                f"enumerated element set"
            )
        else:
            message = (
                f"group {group!r} is not closed: composing element {left_index} with "
                f"element {right_index} produced {listed}, which is not in the "
                f"enumerated element set"
            )
        super().__init__(message)


class TaskFileError(GdgError):
    """Raised for malformed or unsupported-schema task files."""


class RendererError(GdgError):
    """Raised for an unknown renderer or a renderer contract violation."""
