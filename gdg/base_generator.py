"""Abstract base class for permutation group element enumeration.

Subclasses in :mod:`gdg.generators` are responsible only for enumerating the
elements of a group. Sampling, composition, and serialization all live in
:mod:`gdg.bench`.
"""

from abc import ABC, abstractmethod

import numpy as np

from gdg.bench.compose import compose_sequence
from gdg.bench.errors import GroupNotClosedError

__all__ = ["BaseGroupGenerator"]


class BaseGroupGenerator(ABC):
    """Enumerates the elements of a permutation group."""

    def __init__(self) -> None:
        self._elements: list[np.ndarray] | None = None
        self._index: dict[tuple[int, ...], int] | None = None

    @abstractmethod
    def get_group_name(self) -> str:
        """Return the family name, e.g. ``"symmetric"``."""

    @abstractmethod
    def generate_group(self, **params: int) -> list[np.ndarray]:
        """Enumerate the group's elements in one-line notation.

        The ordering is part of the public contract: index ``i`` must denote the
        same permutation across runs and package versions, because published
        targets are indices into this list.
        """

    def load_elements(self, **params: int) -> list[np.ndarray]:
        """Enumerate elements and build the reverse lookup.

        Args:
            **params: Family-specific parameters, e.g. ``n=5``.

        Returns:
            The enumerated elements.
        """
        self._elements = self.generate_group(**params)
        self._index = {tuple(int(x) for x in p): i for i, p in enumerate(self._elements)}
        return self._elements

    def find_permutation_index(self, perm: np.ndarray) -> int:
        """Look up a permutation's index in the enumerated element set.

        Args:
            perm: A permutation in one-line notation.

        Returns:
            The element's index.

        Raises:
            GroupNotClosedError: If the permutation is not in the element set.
            RuntimeError: If called before :meth:`load_elements`.
        """
        if self._index is None:
            raise RuntimeError("load_elements() must be called before lookup")
        key = tuple(int(x) for x in perm)
        try:
            return self._index[key]
        except KeyError:
            raise GroupNotClosedError(self.get_group_name(), perm) from None

    def compose_indices(self, left: int, right: int) -> int:
        """Compose two elements by index and return the resulting index.

        Args:
            left: Index of the first element in the sequence.
            right: Index of the second element in the sequence.

        Returns:
            Index of ``elements[left] . elements[right]``.

        Raises:
            GroupNotClosedError: If the product is outside the element set.
            RuntimeError: If called before :meth:`load_elements`.
        """
        if self._elements is None:
            raise RuntimeError("load_elements() must be called before composition")
        degree = len(self._elements[0])
        product = compose_sequence([self._elements[left], self._elements[right]], degree)
        try:
            return self.find_permutation_index(product)
        except GroupNotClosedError:
            raise GroupNotClosedError(
                self.get_group_name(), product, left_index=left, right_index=right
            ) from None
