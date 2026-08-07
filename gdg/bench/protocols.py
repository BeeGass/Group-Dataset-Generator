"""Structural interfaces for the benchmark core.

A Protocol rather than an ABC: the ten group families take genuinely different
constructor parameters, so any single inherited `generate_group` signature makes
every concrete override a Liskov violation. Structural typing lets each family
declare a strongly typed constructor with no inheritance and no `Any`.
"""

from typing import Protocol, runtime_checkable

import numpy as np

__all__ = ["GroupGenerator"]


@runtime_checkable
class GroupGenerator(Protocol):
    """Enumerates the elements of one permutation group.

    Implementations take their family-specific parameters in ``__init__`` and
    expose a nullary :meth:`generate_group`.
    """

    def get_group_name(self) -> str:
        """Return the family name, e.g. ``"symmetric"``."""
        ...

    def generate_group(self) -> list[np.ndarray]:
        """Enumerate the group's elements in one-line notation.

        The ordering is part of the public contract: index ``i`` must denote the
        same permutation across runs and package versions, because published
        targets are indices into this list.
        """
        ...
