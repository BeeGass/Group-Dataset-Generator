"""Problem families beyond the group word problem: the v0 contract.

The group benchmark generalizes along the complexity ladder (see
docs/EXPRESSIVITY_ROADMAP.md) by swapping what gets composed. Each family in
this package is one rung: a synthetic, exactly-verifiable problem that is
complete for its class under weak reductions, generated per-item from a seed
so every model sees identical tasks.

The contract every family module must satisfy
--------------------------------------------

A family module exposes a module-level ``FAMILY`` object satisfying
:class:`ProblemFamily`. Requirements beyond the type signatures:

Determinism
    Task ``i`` of a given ``size`` depends only on
    ``(family key, size, i, seed)`` - derived through :func:`problem_rng`,
    never the global numpy state. Golden-value tests must pin at least one
    generated task per family (id, prompt hash, answer), because the audit
    proved property tests alone cannot catch a derivation swap.

Self-contained prompts
    ``ProblemTask.prompt`` states the question AND the exact answer format.
    ``parse_answer`` accepts that format embedded anywhere in free-form model
    output, prefers the LAST well-formed candidate (models restate inputs
    before answering), returns the canonical form, and returns ``None`` -
    never raises - on garbage. ``parse_answer(task.answer)`` must round-trip
    to a non-None value for every generated task.

Verification before trust
    ``recompute(task)`` re-derives the reference answer from the task's
    ``payload`` alone (the encoded instance), independently of the sampling
    path that produced it. Tests must corrupt payloads and answers and watch
    verification fail; a family lands only with its verifier.

Scoring
    A completion is correct iff
    ``parse_answer(completion) == parse_answer(task.answer) != None``.
    Family-internal canonicalization (sign normalization, whitespace) lives
    in ``parse_answer`` so scoring stays a string equality.

Class labels
    ``class_label(knobs)`` returns the complexity-class tag the instance
    family targets under its knobs (e.g. ``"pnc1"``, ``"l"``, ``"nc^2"``),
    lowercase, for aggregation in leaderboards.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

import numpy as np

from gdg.bench.sampling import item_rng

__all__ = ["FAMILIES", "ProblemFamily", "ProblemTask", "get_family", "problem_rng"]

# Declared up front so family implementations never edit a shared file:
# adding a family means creating exactly the module named here.
FAMILIES: dict[str, str] = {
    "imm": "gdg.problems.imm",
    "dgc": "gdg.problems.dgc",
    "reach": "gdg.problems.reach",
    "cvp": "gdg.problems.cvp",
    "bfvp": "gdg.problems.bfvp",
}

_SCHEMA_VERSION = "gdg.problems/v0"


@dataclass(frozen=True)
class ProblemTask:
    """One generated problem instance.

    Attributes:
        id: ``{family}/{size}/{index:04d}`` plus any knob suffix the family
            needs for uniqueness.
        size: The primary difficulty knob's value for this task (sequence
            length, node count, gate count - the family documents which).
        knobs: The full knob assignment the task was generated under.
        prompt: Self-contained question text stating the answer format.
        answer: Canonical reference answer text.
        payload: Family-specific encoding of the instance, sufficient for
            ``recompute`` to re-derive ``answer`` with no other state.
    """

    id: str
    size: int
    knobs: Mapping[str, str | int] = field(hash=False)
    prompt: str
    answer: str
    payload: Mapping[str, object] = field(hash=False)


@runtime_checkable
class ProblemFamily(Protocol):
    """Structural interface for a problem family (see module docstring)."""

    name: str

    def default_knobs(self) -> dict[str, str | int]:
        """Knob assignment used when the caller specifies nothing."""
        ...

    def class_label(self, knobs: Mapping[str, str | int]) -> str:
        """Complexity-class tag targeted under ``knobs``."""
        ...

    def generate(
        self, sizes: Sequence[int], n: int, seed: int, knobs: Mapping[str, str | int]
    ) -> list[ProblemTask]:
        """Generate ``n`` tasks per size, deterministically per item."""
        ...

    def parse_answer(self, text: str) -> str | None:
        """Canonical answer parsed from free-form text, or ``None``."""
        ...

    def recompute(self, task: ProblemTask) -> str:
        """Reference answer re-derived from ``task.payload`` alone."""
        ...


def problem_rng(family_key: str, size: int, index: int, seed: int) -> np.random.Generator:
    """Per-item generator for problem families.

    Args:
        family_key: Family name plus canonicalized knobs, e.g.
            ``"imm;d=3;query=positive"``. Must not contain ``|`` (the seed
            derivation's reserved delimiter); use ``;`` between knobs.
        size: Primary difficulty value of the task's cell.
        index: Task index within its (family_key, size) cell.
        seed: Master seed.

    Returns:
        An independent PCG64 generator, derived exactly as the group
        benchmark derives per-item streams.

    Raises:
        ValueError: If ``family_key`` contains ``|``.
    """
    return item_rng(_SCHEMA_VERSION, family_key, size, index, seed)


def get_family(name: str) -> ProblemFamily:
    """Import and return a registered family.

    Args:
        name: Key in :data:`FAMILIES`.

    Returns:
        The module-level ``FAMILY`` object.

    Raises:
        KeyError: If the name is not declared.
        NotImplementedError: If the family module does not exist yet.
    """
    import importlib

    module_path = FAMILIES[name]
    try:
        module = importlib.import_module(module_path)
    except ModuleNotFoundError as exc:
        raise NotImplementedError(
            f"problem family {name!r} is declared but {module_path} is not implemented yet"
        ) from exc
    family = module.FAMILY
    assert isinstance(family, ProblemFamily)
    return family
