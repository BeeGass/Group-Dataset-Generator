"""Construct group elements from a :class:`~gdg.bench.registry.GroupSpec`.

Element ordering comes from :mod:`gdg.generators` and is preserved exactly.
Published targets are indices into these lists, so reordering would silently
invalidate them.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Mapping

import numpy as np

from gdg.bench.errors import UnknownGroupError
from gdg.bench.protocols import GroupGenerator
from gdg.bench.registry import GroupSpec
from gdg.bench.table import build_index
from gdg.generators.alternating import AlternatingGroupGenerator
from gdg.generators.cyclic import CyclicGroupGenerator
from gdg.generators.dihedral import DihedralGroupGenerator
from gdg.generators.elementary_abelian import ElementaryAbelianGroupGenerator
from gdg.generators.frobenius import FrobeniusGroupGenerator
from gdg.generators.klein import KleinFourGroupGenerator
from gdg.generators.mathieu import MathieuGroupGenerator
from gdg.generators.psl import PSLGroupGenerator, get_prime_power
from gdg.generators.quaternion import QuaternionGroupGenerator
from gdg.generators.symmetric import SymmetricGroupGenerator

__all__ = ["build_elements", "element_index_map", "table_sha256"]

# Classes are callables returning instances. Typing them as
# Callable[..., GroupGenerator] avoids type[Protocol], which mypy rejects.
_GENERATORS: Mapping[str, Callable[..., GroupGenerator]] = {
    "symmetric": SymmetricGroupGenerator,
    "alternating": AlternatingGroupGenerator,
    "cyclic": CyclicGroupGenerator,
    "dihedral": DihedralGroupGenerator,
    "klein": KleinFourGroupGenerator,
    "quaternion": QuaternionGroupGenerator,
    "elementary_abelian": ElementaryAbelianGroupGenerator,
    "frobenius": FrobeniusGroupGenerator,
    "psl": PSLGroupGenerator,
    "mathieu": MathieuGroupGenerator,
}

_CACHE: dict[str, list[np.ndarray]] = {}


def _generator_params(spec: GroupSpec) -> dict[str, int]:
    """Translate registry params into generator keyword arguments.

    PSL is the only family whose registry params differ from its generator
    signature: the registry records ``q`` while the generator wants the prime
    power split into ``p`` and ``n``.

    Args:
        spec: The group whose parameters are being translated.

    Returns:
        Keyword arguments for the family's generator constructor.

    Raises:
        UnknownGroupError: If a PSL entry's ``q`` is not a prime power.
    """
    if spec.family != "psl":
        return dict(spec.params)
    q = spec.params["q"]
    factored = get_prime_power(q)
    if not factored:
        raise UnknownGroupError(spec.name)
    p, n = factored
    return {"dim": spec.params["dim"], "p": p, "n": n}


def build_elements(spec: GroupSpec) -> list[np.ndarray]:
    """Construct the group's elements, caching per process.

    Args:
        spec: The group to construct.

    Returns:
        Elements in one-line notation, in the generators' canonical order.

    Raises:
        UnknownGroupError: If the family has no registered generator.
    """
    cached = _CACHE.get(spec.name)
    if cached is not None:
        return cached
    try:
        generator_cls = _GENERATORS[spec.family]
    except KeyError:
        raise UnknownGroupError(spec.name) from None
    elements = generator_cls(**_generator_params(spec)).generate_group()
    normalised = [np.asarray(p, dtype=np.int64) for p in elements]
    _CACHE[spec.name] = normalised
    return normalised


def element_index_map(elements: list[np.ndarray]) -> dict[tuple[int, ...], int]:
    """Build the reverse lookup from permutation to index.

    Args:
        elements: Group elements in canonical order.

    Returns:
        A mapping from one-line-notation tuple to index.
    """
    return build_index(elements)


def table_sha256(elements: list[np.ndarray]) -> str:
    """Hash the full element table.

    The encoding is ``json.dumps(table, separators=(",", ":"))`` over a list of
    one-line-notation lists in canonical index order, so the hash is
    reproducible from any language without a byte-order convention.

    Args:
        elements: Group elements in canonical order.

    Returns:
        Lowercase hex SHA-256 digest.
    """
    table = [[int(x) for x in perm] for perm in elements]
    payload = json.dumps(table, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()
