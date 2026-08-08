# Generatable Group-Composition Benchmark Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Turn a one-shot corpus generator into a benchmark that produces deterministic, self-describing group-composition tasks on demand from a seed and a config.

**Architecture:** A declarative registry of 94 permutation groups feeds a single sampler and a single composer. Two serializers hang off that core: JSONL task files for the benchmark, and a HuggingFace `DatasetDict` for the corpus dump. The existing group generators are kept unchanged in behaviour; everything above them is rewritten.

**Tech Stack:** Python 3.11+, numpy, `datasets` (only for `export-hf`), argparse, pytest, ruff, mypy.

Spec: `docs/superpowers/specs/2026-08-07-generatable-group-benchmark-design.md`

## Global Constraints

- Composition convention is normative and defined in spec section 3: for `[p_1, ..., p_n]` the result is `p_1 . p_2 . ... . p_n`, i.e. `result(x) = p_1(p_2(...p_n(x)...))`. **The last element listed acts on the point first.** In array terms `result = result[p]` accumulated left to right.
- Permutations are one-line notation: `p[i]` is the image of `i`.
- No global `np.random` calls anywhere in `gdg/bench/`. All randomness comes from `np.random.Generator` instances derived in `gdg/bench/sampling.py`.
- Element ordering from `gdg/generators/*` must never change. Index `i` denotes the same permutation across runs and versions; changing it silently invalidates every published v1 target.
- **One authorised exception, Task 5 only:** `psl2_4`, `psl2_8`, `psl2_9` and `psl3_4` build a proper subgroup of their namesake and are deliberately being corrected, which changes their ordering and voids their v1 targets. The user authorised exactly this. No other group's ordering may change, and within `psl.py` the `n == 1` (prime field) path must stay byte-identical so the other eight PSL groups keep their valid ordering.
- The 94 authoritative group names are `TC0_GROUPS | NC1_GROUPS` from `gdg/generate_all.py` (verified to match the published directory names exactly). Do **not** use `get_valid_parameters()` — it diverges from what was published.
- The correct complexity split is **72 TC0 / 22 NC1**, not the 58/36 the docs claim.
- Published splits are 100 000 train / 20 000 test per group.
- New code in `gdg/bench/` and `gdg/cli.py` is fully annotated and passes `mypy --strict`. Google-style docstrings on public functions.
- Type-checker coverage is split deliberately: `mypy --strict` owns `gdg/bench` and `gdg/cli.py` (its `files` list); `ty` owns `gdg/generators/`, which mypy does not report on. A green bare `mypy` therefore says nothing about the generator modules — use `ty check gdg/bench gdg/generators` for those. Do not "fix" this by widening mypy's `files`: that surfaces ~66 pre-existing errors in `psl.py`'s legacy field-arithmetic block, which the element-ordering constraint forbids restructuring, and the only remedy would be blanket suppression.
- Errors use exceptions from `gdg/bench/errors.py`, caught only at the CLI boundary. No `Result[T, E]` type in this repo.
- No emojis in code, comments, or commit messages.
- Commit messages MUST follow Conventional Commits: `type(scope): description`,
  lowercase description, no trailing period. Valid types: feat, fix, docs, style,
  refactor, perf, test, chore, ci, build, revert. Append `!` before the colon for
  breaking changes. A pre-commit hook rejects anything else, so a non-conforming
  message will block your commit step. The exact subject line to use is given in
  each task's commit step; use it verbatim.
  The subject line must also be 72 characters or fewer - a second hook check
  rejects longer ones.
- `TASK_SCHEMA = "gdg.tasks/1"` is the task-file schema string, used both in the manifest and as a term in seed derivation.
- **Any mutation testing must run with `PYTHONDONTWRITEBYTECODE=1` and a purged `__pycache__` between runs.** This has already produced two wrong results in this plan. CPython invalidates a `.pyc` on `(mtime, size)`, so a mutation that preserves file length and lands in the same mtime tick as its revert leaves stale bytecode in place. Both a false *failure* (observed twice) and a false *pass* are possible, and a false pass silently invalidates the whole mutation result — which is the evidence a "these tests actually bite" claim rests on.

---

## File Structure

**Create:**

| Path | Responsibility |
|---|---|
| `gdg/bench/__init__.py` | Package marker, exports `TASK_SCHEMA` |
| `gdg/bench/compose.py` | `identity`, `compose_sequence` — the only composition implementation |
| `gdg/bench/errors.py` | `GdgError` hierarchy |
| `gdg/bench/protocols.py` | `GroupGenerator` Protocol |
| `gdg/bench/table.py` | `build_index`, `find_index`, `compose_indices` |
| `gdg/bench/registry.py` | `GroupSpec`, `Cohort`, `REGISTRY`, `get`, `select`, `cohorts`, `resolve` |
| `gdg/bench/group_table.json` | Generated: exact order/degree per group |
| `gdg/bench/groups.py` | `build_elements`, `element_index_map`, `table_sha256` |
| `gdg/bench/sampling.py` | `item_seed`, `item_rng` |
| `gdg/bench/task.py` | `Task`, `Manifest`, `write_tasks`, `read_tasks` |
| `gdg/bench/render/__init__.py` | `Renderer` Protocol, `register_renderer`, `get_renderer` |
| `gdg/bench/render/index.py` | Raw-index renderer |
| `gdg/bench/render/cycle.py` | Cycle-notation renderer (default) |
| `gdg/bench/render/inline.py` | One-line-array renderer |
| `gdg/bench/generate.py` | `generate_tasks` sweep |
| `gdg/bench/verify.py` | `verify_file`, `VerifyReport` |
| `gdg/bench/export_hf.py` | Corpus dump serializer |
| `gdg/cli.py` | argparse dispatch for `groups`, `generate`, `verify`, `export-hf` |
| `scripts/build_group_table.py` | Regenerates `group_table.json` |
| `scripts/hf_handover/` | Prepared, unexecuted HF repo changes |
| `tests/bench/*` | Tests for the above |

**Modify:** `gdg/__init__.py`, `gdg/generators/*.py`, `pyproject.toml`, `README.md`, `docs/HF_README.md`, `tests/test_base_individual.py`, `tests/test_data_correctness.py`

**Delete:** `gdg/generate_all.py`, `gdg/base_generator.py`

---

### Task 1: Project tooling and the composition module

**Files:**
- Create: `gdg/bench/__init__.py`, `gdg/bench/compose.py`
- Modify: `pyproject.toml`
- Test: `tests/bench/__init__.py`, `tests/bench/test_compose.py`

**Interfaces:**
- Consumes: nothing
- Produces: `gdg.bench.TASK_SCHEMA: str`; `gdg.bench.compose.identity(degree: int) -> np.ndarray`; `gdg.bench.compose.compose_sequence(perms: Sequence[np.ndarray], degree: int) -> np.ndarray`

- [ ] **Step 1: Add tooling config to `pyproject.toml`**

Append these sections (keep the existing `[project]`, `[build-system]`, `[dependency-groups]` as they are).

Do **not** add `[project.scripts]` or name `gdg/cli.py` anywhere here — neither exists yet, and Task 12 adds both. A console-script entry pointing at a missing module installs a `gdg` command that crashes on invocation, and a `files` entry naming a missing path makes a bare `mypy` fail outright.

```toml
[tool.ruff]
line-length = 100
target-version = "py311"

[tool.ruff.lint]
select = ["E", "W", "F", "I", "N", "UP", "B", "A", "C4", "RET", "SIM"]

[tool.mypy]
python_version = "3.11"
strict = true
files = ["gdg/bench"]

[[tool.mypy.overrides]]
module = ["datasets.*", "huggingface_hub.*"]
ignore_missing_imports = true
```

Also update `[tool.pytest.ini_options]` markers to:

```toml
[tool.pytest.ini_options]
addopts = "-v"
markers = [
    "slow: marks tests as slow (deselect with '-m \"not slow\"')",
    "network: requires network access to huggingface.co",
]
```

- [ ] **Step 2: Write the failing test**

Create `tests/bench/__init__.py` as an empty file, then `tests/bench/test_compose.py`:

```python
"""Tests for the normative composition convention."""

import numpy as np
import pytest

from gdg.bench.compose import compose_sequence, identity


def test_identity_is_arange():
    assert identity(4).tolist() == [0, 1, 2, 3]


def test_worked_example_from_spec():
    """S_3 with a = (0 1 2), b = (0 1). Hand-checkable, see spec section 3."""
    a = np.array([1, 2, 0])
    b = np.array([1, 0, 2])
    assert compose_sequence([a, b], degree=3).tolist() == [2, 1, 0]
    assert compose_sequence([b, a], degree=3).tolist() == [0, 2, 1]


def test_order_matters_for_non_abelian_group():
    a = np.array([1, 2, 0])
    b = np.array([1, 0, 2])
    assert compose_sequence([a, b], 3).tolist() != compose_sequence([b, a], 3).tolist()


def test_empty_sequence_is_identity():
    assert compose_sequence([], degree=5).tolist() == [0, 1, 2, 3, 4]


def test_last_element_acts_on_the_point_first():
    """The discriminating property: fold from the right.

    Note: do NOT replace this with the palindrome-inverse property
    compose(seq + reversed(inverses)) == identity. That was measured to hold
    200/200 under BOTH this convention and the reversed one, so it cannot
    catch the bug this test exists to prevent.
    """
    rng = np.random.default_rng(0)
    degree = 6
    for _ in range(50):
        seq = [rng.permutation(degree) for _ in range(5)]
        result = compose_sequence(seq, degree)
        for x in range(degree):
            y = x
            for p in reversed(seq):
                y = int(p[y])
            assert int(result[x]) == y


def test_rejects_wrong_degree():
    with pytest.raises(ValueError, match="degree"):
        compose_sequence([np.array([1, 0])], degree=3)
```

- [ ] **Step 3: Run test to verify it fails**

Run: `.venv/bin/python -m pytest tests/bench/test_compose.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'gdg.bench'`

- [ ] **Step 4: Write the implementation**

Create `gdg/bench/__init__.py`:

```python
"""Benchmark core for generating group-composition tasks on demand."""

TASK_SCHEMA = "gdg.tasks/1"

__all__ = ["TASK_SCHEMA"]
```

Create `gdg/bench/compose.py`:

```python
"""Permutation composition: the single definition of this package's convention.

For an input sequence ``[p_1, p_2, ..., p_n]`` the composed result is::

    result = p_1 . p_2 . ... . p_n

read with the standard function-composition meaning, so that::

    result(x) = p_1(p_2(...p_n(x)...))

**The last element listed acts on the point first.** Permutations are stored in
one-line notation, so ``p[i]`` is the image of ``i``.

This module is the only place in the package that composes permutations. Every
other module delegates here so that the convention and its documentation cannot
drift apart.

Example:
    In S_3 with ``a = (0 1 2)`` and ``b = (0 1)``:

    >>> import numpy as np
    >>> a = np.array([1, 2, 0])
    >>> b = np.array([1, 0, 2])
    >>> compose_sequence([a, b], degree=3).tolist()
    [2, 1, 0]
    >>> compose_sequence([b, a], degree=3).tolist()
    [0, 2, 1]

    The results differ, so this example distinguishes the two conventions.
    Reading the first: ``b(0) = 1``, then ``a(1) = 2``, giving ``result(0) = 2``.
"""

from collections.abc import Sequence

import numpy as np

__all__ = ["compose_sequence", "identity"]


def identity(degree: int) -> np.ndarray:
    """Return the identity permutation on ``degree`` points.

    Args:
        degree: Number of points the permutation acts on.

    Returns:
        The array ``[0, 1, ..., degree - 1]``.
    """
    return np.arange(degree, dtype=np.int64)


def compose_sequence(perms: Sequence[np.ndarray], degree: int) -> np.ndarray:
    """Compose a sequence of permutations left to right.

    Args:
        perms: Permutations in one-line notation, each of length ``degree``.
        degree: Number of points the permutations act on.

    Returns:
        The composed permutation ``p_1 . p_2 . ... . p_n``, meaning the last
        element of ``perms`` acts on the point first.

    Raises:
        ValueError: If any permutation length differs from ``degree``.
    """
    result = identity(degree)
    for position, perm in enumerate(perms):
        if len(perm) != degree:
            raise ValueError(
                f"permutation at position {position} has length {len(perm)}, "
                f"expected degree {degree}"
            )
        result = result[perm]
    return result
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `.venv/bin/python -m pytest tests/bench/test_compose.py -v --doctest-modules gdg/bench/compose.py`
Expected: PASS, including the two doctests.

- [ ] **Step 6: Run linters**

Run: `.venv/bin/python -m ruff check gdg/bench tests/bench && .venv/bin/python -m ruff format --check gdg/bench tests/bench`
Expected: clean. If `ruff format --check` fails, run `.venv/bin/python -m ruff format gdg/bench tests/bench` and re-run.

- [ ] **Step 7: Commit**

```bash
git add pyproject.toml gdg/bench/__init__.py gdg/bench/compose.py tests/bench/
git commit -m "feat(bench): add composition module defining the normative convention

Single implementation of permutation composition, with the spec's
hand-checkable S3 example as a doctest. The property test folds from
the right rather than using the palindrome-inverse identity, which was
measured to pass under both conventions and so cannot catch the bug."
```

---

### Task 2: Exceptions, generator Protocol, and element-table operations

**Files:**
- Create: `gdg/bench/errors.py`, `gdg/bench/protocols.py`, `gdg/bench/table.py`
- Delete: `gdg/base_generator.py`
- Modify: `gdg/__init__.py`, all ten files in `gdg/generators/`, the affected files in `tests/generators/`
- Test: `tests/bench/test_errors.py`, `tests/bench/test_table.py`

**Interfaces:**
- Consumes: `compose_sequence` (Task 1)
- Produces: `GdgError`, `UnknownGroupError(name, suggestions)`, `GroupNotClosedError(group, perm, left_index, right_index)`, `TaskFileError`, `RendererError` from `gdg.bench.errors`; `GroupGenerator` Protocol from `gdg.bench.protocols`; `build_index(elements) -> dict[tuple[int, ...], int]`, `find_index(index, perm, group) -> int`, `compose_indices(elements, index, left, right, group) -> int` from `gdg.bench.table`; every generator class now takes its parameters in `__init__` and exposes a nullary `generate_group()`

**Why a Protocol and not an ABC.** An ABC forces one `generate_group` signature on ten families that genuinely take different parameters (`n`, `k`, `p`+`k`, `dim`+`p`+`n`). Declaring it `**params: int` makes every concrete override a Liskov violation — confirmed independently by both `mypy --strict` and `ty` on all ten families — and the only ways out are an `Any` signature or blanket suppression. A structural `Protocol` removes the problem instead of hiding it: each generator declares a strongly typed constructor, no inheritance is needed, and both checkers pass with zero `Any`. This shape was verified against both checkers before being written down.

**Why the table operations are free functions.** `find_index` and `compose_indices` operate on an element table, not on a generator. Hanging them off the generator class was what made the ABC carry implementation at all. As functions in `gdg/bench/table.py` they are independently testable and the Protocol stays a pure interface.

**Context on the removed fallback.** `BaseGroupGenerator._find_permutation_index` fell back to a linear scan when the dict lookup missed. That fallback was measured to be unreachable: `tuple(perm) in dict` and `np.array_equal` agree on every input tested, including int64/int32/float dtype variation, absent elements, and mismatched lengths. A miss means the element set is not closed under composition, which is a correctness bug that must be loud.

- [ ] **Step 1: Write the failing tests**

Create `tests/bench/test_errors.py`:

```python
"""Tests for the exception hierarchy."""

import numpy as np

from gdg.bench.errors import (
    GdgError,
    GroupNotClosedError,
    RendererError,
    TaskFileError,
    UnknownGroupError,
)


def test_all_errors_share_a_base() -> None:
    for cls in (UnknownGroupError, GroupNotClosedError, TaskFileError, RendererError):
        assert issubclass(cls, GdgError)


def test_unknown_group_lists_suggestions() -> None:
    err = UnknownGroupError("s55", suggestions=["s5", "s6"])
    assert "s55" in str(err)
    assert "s5" in str(err)


def test_unknown_group_without_suggestions_is_still_readable() -> None:
    assert "s55" in str(UnknownGroupError("s55"))


def test_group_not_closed_names_the_offending_indices() -> None:
    err = GroupNotClosedError(
        group="fake", perm=np.array([9, 9, 9]), left_index=3, right_index=7
    )
    text = str(err)
    assert "fake" in text
    assert "element 3" in text
    assert "element 7" in text
    assert "[9, 9, 9]" in text


def test_group_not_closed_without_indices_does_not_claim_a_composition() -> None:
    """A direct lookup miss composed nothing; the message must not imply it did."""
    text = str(GroupNotClosedError(group="fake", perm=np.array([9, 9, 9])))
    assert "None" not in text
    assert "composing" not in text
    assert "fake" in text
    assert "[9, 9, 9]" in text
```

Create `tests/bench/test_table.py`:

```python
"""Tests for element-table operations."""

import numpy as np
import pytest

from gdg.bench.errors import GroupNotClosedError
from gdg.bench.table import build_index, compose_indices, find_index

# S3 in one-line notation. Closed under composition.
S3 = [
    np.array([0, 1, 2]),
    np.array([0, 2, 1]),
    np.array([1, 0, 2]),
    np.array([1, 2, 0]),
    np.array([2, 0, 1]),
    np.array([2, 1, 0]),
]

# Missing the products, so this set is NOT closed.
NOT_CLOSED = [np.array([0, 1, 2]), np.array([1, 2, 0])]


def test_build_index_round_trips() -> None:
    index = build_index(S3)
    for i, perm in enumerate(S3):
        assert index[tuple(int(x) for x in perm)] == i


def test_find_index_locates_every_element() -> None:
    index = build_index(S3)
    for i, perm in enumerate(S3):
        assert find_index(index, perm, "s3") == i


def test_find_index_raises_when_absent() -> None:
    index = build_index(S3)
    with pytest.raises(GroupNotClosedError) as exc:
        find_index(index, np.array([9, 9, 9]), "s3")
    assert exc.value.left_index is None
    assert exc.value.right_index is None


def test_compose_indices_matches_the_convention() -> None:
    """compose_indices(left, right) must equal elements[left] . elements[right]."""
    index = build_index(S3)
    for left in range(len(S3)):
        for right in range(len(S3)):
            got = compose_indices(S3, index, left, right, "s3")
            expected = S3[left][S3[right]]
            assert np.array_equal(S3[got], expected), (left, right)


def test_compose_indices_identity_is_neutral() -> None:
    index = build_index(S3)
    for i in range(len(S3)):
        assert compose_indices(S3, index, 0, i, "s3") == i
        assert compose_indices(S3, index, i, 0, "s3") == i


def test_compose_indices_is_not_commutative_for_s3() -> None:
    index = build_index(S3)
    assert compose_indices(S3, index, 3, 2, "s3") != compose_indices(S3, index, 2, 3, "s3")


def test_compose_indices_reports_both_operands_when_not_closed() -> None:
    index = build_index(NOT_CLOSED)
    with pytest.raises(GroupNotClosedError) as exc:
        compose_indices(NOT_CLOSED, index, 1, 1, "fake")
    assert exc.value.left_index == 1
    assert exc.value.right_index == 1
    assert exc.value.group == "fake"
    assert "element 1" in str(exc.value)


@pytest.mark.parametrize("left,right", [(-1, 0), (0, -1), (99, 0), (0, 99)])
def test_compose_indices_rejects_out_of_range(left: int, right: int) -> None:
    """Negative indices must not silently wrap around into a wrong answer."""
    index = build_index(S3)
    with pytest.raises(IndexError):
        compose_indices(S3, index, left, right, "s3")
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/bin/python -m pytest tests/bench/test_errors.py tests/bench/test_table.py -v`
Expected: FAIL with `ModuleNotFoundError` for `gdg.bench.errors` and `gdg.bench.table`.

- [ ] **Step 3: Write `gdg/bench/errors.py`**

```python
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
```

- [ ] **Step 4: Write `gdg/bench/protocols.py`**

```python
"""Structural interfaces for the benchmark core.

A Protocol rather than an ABC: the ten group families take genuinely different
constructor parameters, so any single inherited `generate_group` signature makes
every concrete override a Liskov violation. Structural typing lets each family
declare a strongly typed constructor with no inheritance and no `Any`.
"""

from typing import Protocol, TypeVar, runtime_checkable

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
```

- [ ] **Step 5: Write `gdg/bench/table.py`**

```python
"""Operations on a group's element table.

These are functions, not methods: they act on an element list and its reverse
index, and have nothing to do with how those elements were produced.
"""

from collections.abc import Mapping, Sequence

import numpy as np

from gdg.bench.compose import compose_sequence
from gdg.bench.errors import GroupNotClosedError

__all__ = ["build_index", "compose_indices", "find_index"]


def build_index(elements: Sequence[np.ndarray]) -> dict[tuple[int, ...], int]:
    """Build the reverse lookup from permutation to index.

    Args:
        elements: Group elements in canonical order.

    Returns:
        A mapping from one-line-notation tuple to index.
    """
    return {tuple(int(x) for x in perm): i for i, perm in enumerate(elements)}


def find_index(
    index: Mapping[tuple[int, ...], int], perm: np.ndarray, group: str
) -> int:
    """Look up a permutation's index in the element table.

    Args:
        index: Reverse lookup from :func:`build_index`.
        perm: A permutation in one-line notation.
        group: Group name, used only for the error message.

    Returns:
        The element's index.

    Raises:
        GroupNotClosedError: If the permutation is not in the element set.
    """
    key = tuple(int(x) for x in perm)
    try:
        return index[key]
    except KeyError:
        raise GroupNotClosedError(group, perm) from None


def compose_indices(
    elements: Sequence[np.ndarray],
    index: Mapping[tuple[int, ...], int],
    left: int,
    right: int,
    group: str,
) -> int:
    """Compose two elements by index and return the resulting index.

    Args:
        elements: Group elements in canonical order.
        index: Reverse lookup from :func:`build_index`.
        left: Index of the first element in the sequence.
        right: Index of the second element in the sequence.
        group: Group name, used only for the error message.

    Returns:
        Index of ``elements[left] . elements[right]``, composed so that the
        right operand acts on the point first.

    Raises:
        IndexError: If either index is outside ``range(len(elements))``.
            Checked explicitly because Python's negative indexing would
            otherwise wrap a bad index into a plausible wrong answer.
        GroupNotClosedError: If the product is outside the element set.
    """
    size = len(elements)
    for label, value in (("left", left), ("right", right)):
        if not 0 <= value < size:
            raise IndexError(
                f"{label} index {value} out of range for group {group!r} "
                f"with {size} elements"
            )
    degree = len(elements[0])
    product = compose_sequence([elements[left], elements[right]], degree)
    key = tuple(int(x) for x in product)
    try:
        return index[key]
    except KeyError:
        raise GroupNotClosedError(
            group, product, left_index=left, right_index=right
        ) from None
```

- [ ] **Step 6: Convert the ten generators to the Protocol**

For each file in `gdg/generators/`, apply exactly these mechanical changes. **Do not alter any enumeration logic** — the sequence and ordering of permutations produced must be byte-identical, because published dataset targets are indices into these lists.

1. Delete `from ..base_generator import BaseGroupGenerator` (and any `from gdg.base_generator import ...`).
2. Change `class Foo(BaseGroupGenerator):` to `class Foo:`.
3. Move the parameters from `generate_group` into a new `__init__`, storing them on `self`, and make `generate_group` nullary. Keep any validation (e.g. `if n < 1: raise ValueError(...)`) — move it into `__init__`.
4. Delete `get_valid_parameters`. The registry supersedes it, and it was measured to diverge from what was published.
5. Delete `main()` and any `if __name__ == "__main__":` block. They call the removed `generate_dataset`.
6. Replace `from typing import List, Dict` with builtin generics: `list[np.ndarray]`, `dict[str, int]`.
7. Add `__all__` and Google-style docstrings.

Parameter mapping per family — use exactly these names, they must match what `gdg/bench/groups.py` passes in Task 4:

| File | Class | `__init__` parameters |
|---|---|---|
| `symmetric.py` | `SymmetricGroupGenerator` | `n: int` |
| `alternating.py` | `AlternatingGroupGenerator` | `n: int` |
| `cyclic.py` | `CyclicGroupGenerator` | `n: int` |
| `dihedral.py` | `DihedralGroupGenerator` | `n: int` |
| `klein.py` | `KleinFourGroupGenerator` | none |
| `quaternion.py` | `QuaternionGroupGenerator` | `k: int` |
| `elementary_abelian.py` | `ElementaryAbelianGroupGenerator` | `p: int, k: int` |
| `frobenius.py` | `FrobeniusGroupGenerator` | `n: int` |
| `psl.py` | `PSLGroupGenerator` | `dim: int, p: int, n: int` |
| `mathieu.py` | `MathieuGroupGenerator` | `n: int` |

Worked example — `gdg/generators/symmetric.py` becomes exactly:

```python
"""Generator for symmetric groups S_n."""

from itertools import permutations

import numpy as np

__all__ = ["SymmetricGroupGenerator"]


class SymmetricGroupGenerator:
    """Enumerates the symmetric group S_n."""

    def __init__(self, n: int) -> None:
        """Initialise for degree ``n``.

        Args:
            n: Number of points the group acts on.

        Raises:
            ValueError: If ``n`` is not positive.
        """
        if n < 1:
            raise ValueError(f"n must be positive, got {n}")
        self.n = n

    def get_group_name(self) -> str:
        """Return the family name."""
        return "symmetric"

    def generate_group(self) -> list[np.ndarray]:
        """Enumerate all permutations of ``n`` points.

        Element ordering is `itertools.permutations` order and is part of the
        public contract: published targets are indices into this list.

        Returns:
            All ``n!`` permutations in one-line notation.
        """
        return [np.asarray(perm, dtype=np.int64) for perm in permutations(range(self.n))]
```

Note `psl.py` also defines module-level helpers (`is_prime`, `get_prime_power`, `Polynomial`). Leave those exactly as they are; only the generator class changes.

- [ ] **Step 7: Delete the ABC and update the package export**

```bash
git rm gdg/base_generator.py
```

Rewrite `gdg/__init__.py`:

```python
"""Group Dataset Generator: permutation-group composition datasets and benchmark."""

from gdg.bench.protocols import GroupGenerator

__all__ = ["GroupGenerator"]

__version__ = "0.2.0"
```

- [ ] **Step 8: Repair generator construction in `tests/generators/`**

Those tests construct generators and call `generate_group`. Update each call site to the new convention: `SymmetricGroupGenerator(n=5).generate_group()` in place of `SymmetricGroupGenerator(seed).generate_group(n=5)` or `SymmetricGroupGenerator().generate_group(n=5)`.

Run `.venv/bin/python -m pytest tests/generators/ -x -q` and fix each failure in turn. Do not change any assertion about the *contents* or *ordering* of the enumerated elements — if such an assertion fails, stop and report it, because that means enumeration changed, which is forbidden.

`tests/generators/test_mathieu.py` additionally uses removed APIs at these lines: 206 and 255 pass `seed=42` to a constructor; 287 calls `_compute_composition`; 291 calls `_find_permutation_index`. Replace the last two with `gdg.bench.compose.compose_sequence` and `gdg.bench.table.find_index` respectively.

- [ ] **Step 9: Verify**

Run: `.venv/bin/python -m pytest tests/bench/ tests/generators/ -q`
Expected: PASS.

Run: `.venv/bin/python -m mypy`
Expected: `Success: no issues found`. Do **not** add `follow_imports`, `ignore_errors`, or any other suppression to reach this — the Protocol design exists precisely so suppression is unnecessary. If errors remain, report BLOCKED with the specific messages.

Run: `ty check gdg/bench gdg/generators tests/bench`
Expected: `All checks passed!`

Run: `.venv/bin/python -m ruff check gdg tests && .venv/bin/python -m ruff format --check gdg tests`
Expected: clean.

- [ ] **Step 10: Commit**

```bash
git add -A
git commit -m "refactor!: replace generator ABC with a typed Protocol

The ABC forced one generate_group signature onto ten families that take
different parameters. Declaring it **params: int made every concrete
override a Liskov violation - confirmed by both mypy --strict and ty on
all ten families - and the only escapes were an Any signature or blanket
suppression.

A structural Protocol removes the problem: each generator declares a
strongly typed constructor, nothing inherits, and both checkers pass with
zero Any. Element-table operations move to gdg/bench/table.py as free
functions, since they act on an element list rather than on a generator.

Also replaces the unreachable linear-scan fallback in the old
_find_permutation_index with a hard failure. That scan could never
succeed where the dict lookup failed: both were measured to agree on
every input including dtype variation and length mismatch, so it only
ever fell through to raise. A miss means the element set is not closed,
which is now reported with both operand indices."
```

---

### Task 3: Registry types and the 94-group table

**Files:**
- Create: `gdg/bench/registry.py`
- Test: `tests/bench/test_registry.py`

**Interfaces:**
- Consumes: `UnknownGroupError` from Task 2
- Produces: `GroupSpec(name, family, params, solvable)` with properties `.order`, `.degree`, `.complexity_class`; `Cohort(degree, solvable, non_solvable)`; `REGISTRY: dict[str, GroupSpec]`; `get(name) -> GroupSpec`; `select(*, complexity_class=None, degree=None, family=None) -> list[GroupSpec]`; `cohorts() -> dict[int, Cohort]`; `resolve(selector: str) -> list[GroupSpec]`; `selectors(names: Sequence[str]) -> list[GroupSpec]` (used by the CLI)

**Context:** `order` and `degree` are **not** hand-typed. They are loaded from `gdg/bench/group_table.json`, generated in Task 4 by constructing every group. Until Task 4 runs, `.order` and `.degree` raise. That is deliberate: it makes it impossible to ship a guessed constant.

- [ ] **Step 1: Write the failing test**

Create `tests/bench/test_registry.py`:

```python
"""Tests for the group registry."""

import pytest

from gdg.bench import registry
from gdg.bench.errors import UnknownGroupError


def test_registry_has_94_groups():
    assert len(registry.REGISTRY) == 94


def test_complexity_split_is_72_22():
    """The docs claim 58/36; the correct split is 72/22. See spec 2.9."""
    tc0 = [s for s in registry.REGISTRY.values() if s.solvable]
    nc1 = [s for s in registry.REGISTRY.values() if not s.solvable]
    assert len(tc0) == 72
    assert len(nc1) == 22


def test_names_match_the_published_group_directories():
    expected = {
        *(f"s{n}" for n in range(3, 10)),
        *(f"a{n}" for n in range(3, 10)),
        *(f"c{n}" for n in range(2, 31)),
        *(f"d{n}" for n in range(3, 21)),
        "v4", "q8", "q16", "q32",
        *(f"z2_{k}" for k in range(1, 6)),
        *(f"z3_{k}" for k in range(1, 5)),
        *(f"z5_{k}" for k in range(1, 5)),
        "f20", "f21",
        "psl2_2", "psl2_3", "psl2_4", "psl2_5", "psl2_7", "psl2_8",
        "psl2_9", "psl2_11",
        "psl3_2", "psl3_3", "psl3_4", "psl3_5",
        "m11", "m12",
    }
    assert set(registry.REGISTRY) == expected


def test_known_solvability_assignments():
    assert registry.get("s4").solvable is True
    assert registry.get("s5").solvable is False
    assert registry.get("a4").solvable is True
    assert registry.get("a5").solvable is False
    assert registry.get("psl2_3").solvable is True   # isomorphic to A4
    assert registry.get("psl2_4").solvable is False  # isomorphic to A5
    assert registry.get("m11").solvable is False
    assert registry.get("c30").solvable is True


def test_complexity_class_strings():
    assert registry.get("c5").complexity_class == "tc0"
    assert registry.get("s5").complexity_class == "nc1"


def test_get_unknown_group_suggests_near_matches():
    with pytest.raises(UnknownGroupError) as exc:
        registry.get("s55")
    assert "s5" in str(exc.value)


def test_select_by_class():
    assert len(registry.select(complexity_class="nc1")) == 22


def test_resolve_selectors():
    assert [s.name for s in registry.resolve("s5")] == ["s5"]
    assert len(registry.resolve("all")) == 94
    assert len(registry.resolve("tc0")) == 72
    assert len(registry.resolve("nc1")) == 22


def test_resolve_rejects_garbage():
    with pytest.raises(UnknownGroupError):
        registry.resolve("nonsense")
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m pytest tests/bench/test_registry.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'gdg.bench.registry'`

- [ ] **Step 3: Write `gdg/bench/registry.py`**

```python
"""Declarative registry of the 94 published permutation groups.

Group names and solvability are authored here. Order and degree are **not**:
they are loaded from ``group_table.json``, which is generated by constructing
every group (see ``scripts/build_group_table.py``). This keeps exact values out
of hand-written source, where a transcription error would be silent.
"""

from __future__ import annotations

import difflib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from gdg.bench.errors import UnknownGroupError

__all__ = [
    "REGISTRY",
    "Cohort",
    "GroupSpec",
    "cohorts",
    "get",
    "resolve",
    "select",
    "selectors",
]

_TABLE_PATH = Path(__file__).parent / "group_table.json"


@lru_cache(maxsize=1)
def _table() -> Mapping[str, Mapping[str, int]]:
    """Load the generated order/degree table."""
    if not _TABLE_PATH.exists():
        raise RuntimeError(
            f"{_TABLE_PATH} is missing. Regenerate it with "
            "`python scripts/build_group_table.py`."
        )
    with _TABLE_PATH.open() as handle:
        loaded: Mapping[str, Mapping[str, int]] = json.load(handle)
    return loaded


@dataclass(frozen=True)
class GroupSpec:
    """A single group in the benchmark."""

    name: str
    family: str
    # hash=False keeps params out of __hash__ while leaving it in __eq__.
    # Without it the frozen dataclass auto-generates a __hash__ that hashes a
    # dict, so hash(spec) and set(specs) both raise TypeError - surprising for
    # something that reads as an immutable value type.
    params: Mapping[str, int] = field(default_factory=dict, hash=False)
    solvable: bool = True

    @property
    def order(self) -> int:
        """Number of elements in the group."""
        return _table()[self.name]["order"]

    @property
    def degree(self) -> int:
        """Number of points the group acts on."""
        return _table()[self.name]["degree"]

    @property
    def complexity_class(self) -> str:
        """``"tc0"`` if solvable, otherwise ``"nc1"``."""
        return "tc0" if self.solvable else "nc1"


@dataclass(frozen=True)
class Cohort:
    """Groups of equal degree spanning both complexity classes.

    A cohort lets the TC0-vs-NC1 comparison hold prompt width fixed, since
    rendered element width depends on degree.
    """

    degree: int
    solvable: tuple[GroupSpec, ...]
    non_solvable: tuple[GroupSpec, ...]


def _build_registry() -> dict[str, GroupSpec]:
    specs: list[GroupSpec] = []

    # Symmetric: S3, S4 are solvable; S5 and above are not.
    specs += [
        GroupSpec(f"s{n}", "symmetric", {"n": n}, solvable=n <= 4) for n in range(3, 10)
    ]
    # Alternating: A3, A4 are solvable; A5 and above are not.
    specs += [
        GroupSpec(f"a{n}", "alternating", {"n": n}, solvable=n <= 4)
        for n in range(3, 10)
    ]
    # Cyclic and dihedral groups are always solvable.
    specs += [GroupSpec(f"c{n}", "cyclic", {"n": n}) for n in range(2, 31)]
    specs += [GroupSpec(f"d{n}", "dihedral", {"n": n}) for n in range(3, 21)]
    # Klein four-group; quaternion groups are 2-groups, hence nilpotent.
    specs.append(GroupSpec("v4", "klein", {}))
    specs += [GroupSpec(f"q{2**k}", "quaternion", {"k": k}) for k in (3, 4, 5)]
    # Elementary abelian groups are abelian.
    specs += [GroupSpec(f"z2_{k}", "elementary_abelian", {"p": 2, "k": k}) for k in range(1, 6)]
    specs += [GroupSpec(f"z3_{k}", "elementary_abelian", {"p": 3, "k": k}) for k in range(1, 5)]
    specs += [GroupSpec(f"z5_{k}", "elementary_abelian", {"p": 5, "k": k}) for k in range(1, 5)]
    # Frobenius groups F20 and F21 are solvable.
    specs += [GroupSpec(f"f{n}", "frobenius", {"n": n}) for n in (20, 21)]
    # PSL(2,2) = S3 and PSL(2,3) = A4 are solvable; the rest are simple.
    for q in (2, 3, 4, 5, 7, 8, 9, 11):
        specs.append(GroupSpec(f"psl2_{q}", "psl", {"dim": 2, "q": q}, solvable=q in (2, 3)))
    for q in (2, 3, 4, 5):
        specs.append(GroupSpec(f"psl3_{q}", "psl", {"dim": 3, "q": q}, solvable=False))
    # Mathieu groups are sporadic simple groups.
    specs += [GroupSpec(f"m{n}", "mathieu", {"n": n}, solvable=False) for n in (11, 12)]

    return {spec.name: spec for spec in specs}


REGISTRY: dict[str, GroupSpec] = _build_registry()


def get(name: str) -> GroupSpec:
    """Look up a group by name.

    Args:
        name: Group name, e.g. ``"s5"``.

    Returns:
        The matching spec.

    Raises:
        UnknownGroupError: If no group has that name.
    """
    try:
        return REGISTRY[name]
    except KeyError:
        matches = difflib.get_close_matches(name, REGISTRY, n=3, cutoff=0.6)
        raise UnknownGroupError(name, matches) from None


def select(
    *,
    complexity_class: str | None = None,
    degree: int | None = None,
    family: str | None = None,
) -> list[GroupSpec]:
    """Filter the registry.

    Args:
        complexity_class: ``"tc0"`` or ``"nc1"``.
        degree: Exact number of points acted on.
        family: Family name, e.g. ``"symmetric"``.

    Returns:
        Matching specs, ordered by name.
    """
    chosen = list(REGISTRY.values())
    if complexity_class is not None:
        chosen = [s for s in chosen if s.complexity_class == complexity_class]
    if family is not None:
        chosen = [s for s in chosen if s.family == family]
    if degree is not None:
        chosen = [s for s in chosen if s.degree == degree]
    return sorted(chosen, key=lambda s: s.name)


def cohorts() -> dict[int, Cohort]:
    """Group the registry into degree-matched cohorts.

    Returns:
        A mapping from degree to :class:`Cohort`, containing only degrees where
        both a solvable and a non-solvable group exist.
    """
    by_degree: dict[int, list[GroupSpec]] = {}
    for spec in REGISTRY.values():
        by_degree.setdefault(spec.degree, []).append(spec)

    result: dict[int, Cohort] = {}
    for degree, specs in by_degree.items():
        solvable = tuple(sorted((s for s in specs if s.solvable), key=lambda s: s.name))
        non_solvable = tuple(
            sorted((s for s in specs if not s.solvable), key=lambda s: s.name)
        )
        if solvable and non_solvable:
            result[degree] = Cohort(degree, solvable, non_solvable)
    return dict(sorted(result.items()))


def resolve(selector: str) -> list[GroupSpec]:
    """Expand a CLI group selector.

    Matching is case-insensitive, so ``"S5"`` and ``"TC0"`` work. The legacy
    ``generate_all.parse_group_spec`` lowercased its input, and silently losing
    that would be a regression for anyone typing group names by hand.

    Args:
        selector: A group name, ``"all"``, ``"tc0"``, ``"nc1"``, or
            ``"degree<N>"`` for a degree-matched cohort.

    Returns:
        Matching specs, ordered by name.

    Raises:
        UnknownGroupError: If the selector matches nothing. For an unmatched
            ``degree<N>``, the available cohort degrees are offered as
            suggestions, since "unknown group 'degree20'" reads as "no such
            degree" when the real reason is that degree 20 has no non-solvable
            member to contrast against.
    """
    normalised = selector.strip().lower()
    if normalised == "all":
        return sorted(REGISTRY.values(), key=lambda s: s.name)
    if normalised in ("tc0", "nc1"):
        return select(complexity_class=normalised)
    if normalised.startswith("degree"):
        suffix = normalised[len("degree") :]
        if suffix.isdigit():
            available = cohorts()
            cohort = available.get(int(suffix))
            if cohort is None:
                raise UnknownGroupError(
                    selector, [f"degree{d}" for d in sorted(available)]
                )
            return sorted(
                [*cohort.solvable, *cohort.non_solvable], key=lambda s: s.name
            )
    return [get(normalised)]


def selectors(names: Sequence[str]) -> list[GroupSpec]:
    """Expand several selectors, de-duplicating by name.

    Args:
        names: Selectors as accepted by :func:`resolve`.

    Returns:
        Matching specs, ordered by name, each appearing once.
    """
    seen: dict[str, GroupSpec] = {}
    for name in names:
        for spec in resolve(name):
            seen[spec.name] = spec
    return sorted(seen.values(), key=lambda s: s.name)
```

- [ ] **Step 4: Run tests**

Run: `.venv/bin/python -m pytest tests/bench/test_registry.py -v`
Expected: Most PASS. `test_select_by_class` passes. Any test touching `.degree` (none in this file) would fail until Task 4. If `_table()` is reached, you will see the "regenerate it" RuntimeError — that is expected and is resolved next task.

- [ ] **Step 5: Run mypy and ruff**

Run: `.venv/bin/python -m mypy gdg/bench && .venv/bin/python -m ruff check gdg/bench tests/bench`
Expected: clean.

- [ ] **Step 6: Commit**

```bash
git add gdg/bench/registry.py tests/bench/test_registry.py
git commit -m "feat(bench): add declarative registry for the 94 published groups

Names and solvability are authored here; order and degree load from a
generated table so no exact value is hand-typed. Encodes the correct
72/22 complexity split rather than the 58/36 the docs claim."
```

---

### Task 4: Element construction, the generated group table, and the table hash

**Files:**
- Create: `gdg/bench/groups.py`, `scripts/build_group_table.py`, `gdg/bench/group_table.json`
- Test: `tests/bench/test_groups.py`

**Interfaces:**
- Consumes: `GroupSpec` (Task 3), `GroupGenerator` Protocol (Task 2)
- Produces: `build_elements(spec) -> list[np.ndarray]`; `element_index_map(elements) -> dict[tuple[int, ...], int]`; `table_sha256(elements) -> str`

- [ ] **Step 1: Write the failing test**

Create `tests/bench/test_groups.py`:

```python
"""Tests for element construction and the generated group table."""

import numpy as np
import pytest

from gdg.bench import registry
from gdg.bench.compose import compose_sequence
from gdg.bench.groups import build_elements, element_index_map, table_sha256


def test_small_group_orders_and_degrees():
    for name, order, degree in [
        ("s5", 120, 5),
        ("a5", 60, 5),
        ("c5", 5, 5),
        ("m11", 7920, 11),
    ]:
        elements = build_elements(registry.get(name))
        assert len(elements) == order
        assert len(elements[0]) == degree


def test_registry_properties_match_constructed_groups():
    """The generated table must agree with what the generators actually build."""
    for name in ["s5", "a5", "c5", "d6", "v4", "q8", "z3_2", "f20", "psl2_7", "m11"]:
        spec = registry.get(name)
        elements = build_elements(spec)
        assert spec.order == len(elements), name
        assert spec.degree == len(elements[0]), name


def test_elements_are_closed_under_composition():
    """Sample products and confirm each lands back in the element set."""
    spec = registry.get("s5")
    elements = build_elements(spec)
    index = element_index_map(elements)
    rng = np.random.default_rng(0)
    for _ in range(200):
        i, j = rng.integers(0, len(elements), size=2)
        product = compose_sequence([elements[i], elements[j]], spec.degree)
        assert tuple(int(x) for x in product) in index


def test_element_index_map_round_trips():
    elements = build_elements(registry.get("c5"))
    index = element_index_map(elements)
    for i, perm in enumerate(elements):
        assert index[tuple(int(x) for x in perm)] == i


def test_build_elements_is_cached():
    spec = registry.get("s5")
    assert build_elements(spec) is build_elements(spec)


def test_table_sha256_is_stable_and_order_sensitive():
    elements = build_elements(registry.get("c5"))
    assert table_sha256(elements) == table_sha256(elements)
    assert len(table_sha256(elements)) == 64
    shuffled = [elements[i] for i in [1, 0, 2, 3, 4]]
    assert table_sha256(shuffled) != table_sha256(elements)


@pytest.mark.slow
def test_every_registry_entry_constructs_with_matching_order_and_degree():
    """Full sweep across all 94 groups. Slow: psl3_5 has 372000 elements."""
    for spec in registry.REGISTRY.values():
        elements = build_elements(spec)
        assert spec.order == len(elements), spec.name
        assert spec.degree == len(elements[0]), spec.name
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m pytest tests/bench/test_groups.py -v -m "not slow"`
Expected: FAIL with `ModuleNotFoundError: No module named 'gdg.bench.groups'`

- [ ] **Step 3: Write `gdg/bench/groups.py`**

```python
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
    return {tuple(int(x) for x in perm): i for i, perm in enumerate(elements)}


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
```

- [ ] **Step 4: Write `scripts/build_group_table.py`**

```python
#!/usr/bin/env python3
"""Regenerate gdg/bench/group_table.json by constructing every group.

Order and degree are never hand-typed. Run this whenever the registry gains a
group or a generator's enumeration changes:

    python scripts/build_group_table.py
"""

from __future__ import annotations

import json
from pathlib import Path

from gdg.bench import registry
from gdg.bench.groups import build_elements

OUTPUT = Path(__file__).resolve().parents[1] / "gdg" / "bench" / "group_table.json"


def main() -> None:
    """Construct all registered groups and write their order and degree."""
    table: dict[str, dict[str, int]] = {}
    for name in sorted(registry.REGISTRY):
        spec = registry.REGISTRY[name]
        elements = build_elements(spec)
        table[name] = {"order": len(elements), "degree": len(elements[0])}
        print(f"{name:10} order={table[name]['order']:>7} degree={table[name]['degree']:>3}")

    OUTPUT.write_text(json.dumps(table, indent=2, sort_keys=True) + "\n")
    print(f"\nwrote {len(table)} entries to {OUTPUT}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 5: Confirm the generators type-check without suppression**

`gdg/bench/groups.py` imports `gdg.generators.*`. Task 2 converted those modules to the `GroupGenerator` Protocol with typed constructors, so no suppression should be needed. Do **not** add an `ignore_errors` override — if errors appear, they are real.

Be precise about which checker covers what, because it is easy to believe a green run means more than it does:

- **`ty` is the checker that covers `gdg/generators/`.** It analyses whatever paths you pass it.
- **`mypy` does not cover them, by design.** Its `files` list is `["gdg/bench"]` (plus `gdg/cli.py` from Task 12). It reaches `gdg/bench` and whatever that imports for *inference*, but does not report errors in the generator modules themselves. Adding them to `files` would surface roughly 66 pre-existing errors in `psl.py`'s legacy field-arithmetic block — code the Global Constraints forbid restructuring — and the only way to green that is the suppression this step exists to avoid. So the split is deliberate: `mypy --strict` owns `gdg/bench` and `gdg/cli.py`; `ty` owns the legacy generator modules.

Run: `.venv/bin/python -m mypy`
Expected: `Success: no issues found`. Note this statement covers `gdg/bench` only — do not read it as clearing the generators.

Run: `ty check gdg/bench gdg/generators`
Expected: `All checks passed!` This is the run that actually clears the generators.

Separately, add `requires-python = ">=3.11"` to the `[project]` table. It is currently absent, so `uv` infers the floor from whatever venv exists (3.14 on this machine) while ruff and mypy are both configured for `py311`.

- [ ] **Step 6: Generate the table**

This constructs all 94 groups including `psl3_5` (372 000 elements) and `m12` (95 040), so it needs real memory and time. Run it under the scheduler:

Run: `lease run --cpus 8 --mem 32G --time 2h -- .venv/bin/python scripts/build_group_table.py`
Expected: 94 lines of output, then `wrote 94 entries`. Confirm `s5` shows `order=120 degree=5` and `m11` shows `order=7920 degree=11`.

If any group fails to construct, stop and report which — that is a real defect in enumeration, not something to work around.

**Then un-ignore the generated table.** `.gitignore` line 46 is a blanket `*.json`, which matches `gdg/bench/group_table.json`. Left alone, `git add` skips it silently, the commit looks correct, and every fresh clone fails at import with the `_table()` hard error. Add a negation alongside the ones already there:

```gitignore
!gdg/bench/group_table.json
```

Verify before committing:

Run: `git check-ignore -v gdg/bench/group_table.json || echo "not ignored - good"`
Expected: `not ignored - good`.

- [ ] **Step 7: Run tests**

Run: `.venv/bin/python -m pytest tests/bench/test_groups.py tests/bench/test_registry.py -v -m "not slow"`
Expected: PASS

Then the full sweep: `lease run --cpus 8 --mem 32G --time 2h -- .venv/bin/python -m pytest tests/bench/test_groups.py -v -m slow`
Expected: PASS

- [ ] **Step 8: Commit**

```bash
git add gdg/bench/groups.py gdg/bench/group_table.json pyproject.toml scripts/build_group_table.py tests/bench/test_groups.py
git commit -m "feat(bench): add element construction and the generated group table

Order and degree are derived by constructing each group rather than
transcribed, so a wrong constant cannot ship. table_sha256 pins element
ordering, which published targets depend on."
```

---

### Task 5: Fix PSL field arithmetic for proper prime powers

**Files:**
- Modify: `gdg/generators/psl.py`, `gdg/bench/group_table.json`, `gdg/bench/registry.py`
- Test: `tests/generators/test_psl_orders.py`, `tests/bench/test_registry.py`

**Interfaces:**
- Consumes: `build_elements` (Task 4), `REGISTRY` (Task 3)
- Produces: no new public API; `psl2_4`, `psl2_8`, `psl2_9`, `psl3_4` now build their real groups, and `psl2_4`/`psl2_8` become `solvable=True`

**The defect.** Four PSL generators enumerate a proper subgroup of the group their name claims. Measured against the closed forms `|PSL(2,q)| = q(q²−1)/gcd(2,q−1)` and `|PSL(3,q)| = q³(q³−1)(q²−1)/gcd(3,q−1)`:

| group | true order | builds | degree | labelled | actually solvable |
|---|---|---|---|---|---|
| `psl2_4` | 60 | **10** | 5 | nc1 | **yes** |
| `psl2_8` | 504 | **18** | 9 | nc1 | **yes** |
| `psl2_9` | 360 | **60** | 10 | nc1 | no (is A₅) |
| `psl3_4` | 20160 | **168** | 21 | nc1 | no (is PSL(2,7)) |

Every affected group has `q` a proper prime power (4 = 2², 8 = 2³, 9 = 3²). All eight PSL groups with prime `q` are correct. The published HuggingFace dataset has the identical defect — this is not a regression.

Why it matters beyond naming: `psl2_4` is **solvable, labelled NC¹, and sits at degree 5**, which is the flagship degree-matched cohort against `s5` and `a5`. Any TC⁰-vs-NC¹ result computed over the current NC¹ set is contaminated. `psl2_9` and `psl3_4` are silent duplicates of `a5` and `psl2_7`.

**Root cause.** `generate_psl3_matrices` (`psl.py:266`) returns only the elementary matrices E₁₂(1), E₂₁(1), E₂₃(1), E₃₂(1) — coefficient always the field's `one`. Over 𝔽_{p^n} with n > 1, elementary matrices with prime-field coefficients generate only the SL(3,p) subgroup, which is why `psl3_4` yields exactly |PSL(3,2)| = 168. `generate_psl2_matrices` (`psl.py:238`) has the same shape: one shift and one translation by a single primitive element, which does not generate SL(2,q) when n > 1.

`FiniteField`, `FieldElement`, `Polynomial` and `find_irreducible_poly` are already correct and already carry irreducible polynomials for (2,2), (3,2) and (2,3). The field arithmetic is not the problem; the generating sets are.

**The blast-radius constraint, which governs this task.** Changing a generating set changes the breadth-first expansion order, and element ordering is what published targets are indices into. So:

> **The corrected generating sets must apply only when `n > 1`. The `n == 1` path must be left byte-identical.**

All eight prime-`q` PSL groups (`psl2_2`, `psl2_3`, `psl2_5`, `psl2_7`, `psl2_11`, `psl3_2`, `psl3_3`, `psl3_5`) already build correctly and their published targets are valid. Touching their code path would invalidate them for no benefit, and would break the golden hashes for `psl2_7` and `psl2_11` in `tests/generators/test_element_ordering.py`. Those hashes must not change.

Only `psl2_4`, `psl2_8`, `psl2_9` and `psl3_4` may change, and their v1 published targets are knowingly void — the user authorised exactly this.

- [ ] **Step 1: Write the failing test**

Create `tests/generators/test_psl_orders.py`:

```python
"""Every PSL group must build the group its name claims.

Four of these (psl2_4, psl2_8, psl2_9, psl3_4) built a proper subgroup before
this task, in both the code and the published v1 dataset. Every affected case
has q a proper prime power, so the guard is: does the constructed order match
the closed form for all q, prime or not?
"""

from math import gcd

import pytest

from gdg.bench import registry
from gdg.bench.groups import build_elements
from gdg.bench.table import build_index


def psl_order(dim: int, q: int) -> int:
    """Closed-form order of PSL(dim, q)."""
    if dim == 2:
        return q * (q * q - 1) // gcd(2, q - 1)
    if dim == 3:
        return q**3 * (q**3 - 1) * (q**2 - 1) // gcd(3, q - 1)
    raise ValueError(f"no closed form wired up for dim={dim}")


PSL_GROUPS = [
    ("psl2_2", 2, 2), ("psl2_3", 2, 3), ("psl2_4", 2, 4), ("psl2_5", 2, 5),
    ("psl2_7", 2, 7), ("psl2_8", 2, 8), ("psl2_9", 2, 9), ("psl2_11", 2, 11),
    ("psl3_2", 3, 2), ("psl3_3", 3, 3), ("psl3_4", 3, 4), ("psl3_5", 3, 5),
]


@pytest.mark.parametrize("name,dim,q", PSL_GROUPS)
def test_psl_builds_the_group_its_name_claims(name: str, dim: int, q: int) -> None:
    spec = registry.get(name)
    assert len(build_elements(spec)) == psl_order(dim, q), (
        f"{name} enumerates a proper subgroup; it is not PSL({dim},{q})"
    )


@pytest.mark.parametrize("name,dim,q", PSL_GROUPS)
def test_psl_registry_order_matches_the_closed_form(name: str, dim: int, q: int) -> None:
    assert registry.get(name).order == psl_order(dim, q)


@pytest.mark.slow
@pytest.mark.parametrize("name", ["psl2_4", "psl2_8", "psl2_9"])
def test_repaired_psl_groups_are_closed(name: str) -> None:
    """Closure is the property a wrong generating set silently preserves."""
    import numpy as np

    from gdg.bench.compose import compose_sequence

    spec = registry.get(name)
    elements = build_elements(spec)
    index = build_index(elements)
    rng = np.random.default_rng(0)
    for _ in range(300):
        i, j = rng.integers(0, len(elements), size=2)
        product = compose_sequence([elements[i], elements[j]], spec.degree)
        assert tuple(int(x) for x in product) in index


def test_solvability_labels_match_the_repaired_groups() -> None:
    """psl2_4 and psl2_8 were labelled nc1 while building solvable groups."""
    assert registry.get("psl2_4").solvable is False   # PSL(2,4) = A5
    assert registry.get("psl2_8").solvable is False   # PSL(2,8) is simple
    assert registry.get("psl2_9").solvable is False   # PSL(2,9) = A6
    assert registry.get("psl3_4").solvable is False   # PSL(3,4) is simple
```

- [ ] **Step 2: Run to verify it fails**

Run: `.venv/bin/python -m pytest tests/generators/test_psl_orders.py -v -m "not slow"`
Expected: FAIL for `psl2_4`, `psl2_8`, `psl2_9`, `psl3_4` in both order tests; the other eight PASS.

- [ ] **Step 3: Fix the generating sets, `n > 1` only**

In `gdg/generators/psl.py`, change `generate_psl2_matrices` and `generate_psl3_matrices` so that the existing generating set is used unchanged when `n == 1`, and a corrected set is used when `n > 1`.

For `n > 1`, use elementary matrices with coefficients ranging over the whole field. SL(m, q) is generated by its transvections E_ij(λ) for all i ≠ j and all λ in 𝔽_q*, so this is sufficient for both dimensions:

- **PSL(2,q):** for every nonzero λ in 𝔽_q, emit `[[one, λ], [zero, one]]` and `[[one, zero], [λ, one]]`. Keep the existing `shift` matrix as well.
- **PSL(3,q):** for every nonzero λ in 𝔽_q and every ordered pair `(i, j)` with `i != j` in `range(3)`, emit the identity with `λ` placed at position `(i, j)`.

Enumerate the field's nonzero elements with `FieldElement.from_integer(i, field) for i in range(1, field.q)`, which is already how `generate_psl2_matrices` scans for a primitive element.

Guard the branch explicitly and comment why, so nobody later "simplifies" the two paths back together. Structure each function as: build the field, then `if n == 1:` return today's generating set with **every line below that branch unchanged**, else build and return the corrected set. The comment on the `n == 1` branch must say that its BFS ordering is what published v1 targets for `psl2_{2,3,5,7,11}` and `psl3_{2,3,5}` are indices into, and that it must not be touched.

The `n > 1` branch for PSL(2,q) looks like this — adapt the three-dimensional case the same way:

```python
    nonzero = [FieldElement.from_integer(i, field) for i in range(1, field.q)]
    nonzero = [e for e in nonzero if not (e == field.zero)]
    one, zero = field.one, field.zero
    generators = [np.array([[zero, zero - one], [one, zero]], dtype=object)]
    for lam in nonzero:
        generators.append(np.array([[one, lam], [zero, one]], dtype=object))
        generators.append(np.array([[one, zero], [lam, one]], dtype=object))
    return generators, field
```

Do not modify `FiniteField`, `FieldElement`, `Polynomial`, `find_irreducible_poly`, `_get_projective_space_points`, `_convert_matrices_to_permutations`, or `_expand_generators_to_full_group`. The defect is confined to the two generating-set functions.

- [ ] **Step 4: Verify the fix and the blast radius**

Run: `.venv/bin/python -m pytest tests/generators/test_psl_orders.py -v -m "not slow"`
Expected: all 24 PASS.

Run: `.venv/bin/python -m pytest tests/generators/test_element_ordering.py -v`
Expected: PASS **with the recorded hashes unchanged**. `psl2_7` and `psl2_11` have prime `q`, so they take the `n == 1` path and their ordering must be untouched. If either hash fails, your change leaked into the prime-field path — fix that rather than updating the hash.

Then confirm the eight prime-`q` groups still reproduce the published `permutation_map` exactly:

```bash
lease run --cpus 4 --mem 8G --time 30m -- .venv/bin/python - <<'EOF'
import json, sys
from huggingface_hub import hf_hub_download
from gdg.bench import registry
from gdg.bench.groups import build_elements

for name in ["psl2_2", "psl2_3", "psl2_5", "psl2_7", "psl2_11",
             "psl3_2", "psl3_3", "psl3_5"]:
    p = hf_hub_download("BeeGass/Group-Theory-Collection",
                        f"data/{name}/metadata.json", repo_type="dataset")
    pm = json.load(open(p))["permutation_map"]
    published = [[int(x) for x in pm[str(i)]] for i in range(len(pm))]
    ours = [[int(x) for x in e] for e in build_elements(registry.get(name))]
    print(f"{name:9} identical={ours == published}")
EOF
```

Expected: `identical=True` for all eight. Any `False` means the prime-field path changed and published data has been invalidated — stop and report.

- [ ] **Step 5: Update solvability labels**

`psl2_4` and `psl2_8` are currently `solvable=True` in nothing — they are already `solvable=False` in `registry.py` because solvability was authored from the *name*. Now that the groups match their names, those labels are correct for the first time. Confirm `gdg/bench/registry.py` still marks all of `psl2_4`, `psl2_8`, `psl2_9`, `psl3_4` as `solvable=False`, and that the 72/22 split is unchanged.

Update the explicit `SOLVABLE_NAMES` / `NON_SOLVABLE_NAMES` sets in `tests/bench/test_registry.py` only if they disagree. They should not — the names were always right; the enumeration was wrong.

- [ ] **Step 6: Regenerate the group table**

Run: `lease run --cpus 8 --mem 16G --time 1h -- .venv/bin/python scripts/build_group_table.py`

`psl3_4` grows from 168 to 20 160 elements, so this is heavier than before but still modest. Confirm the four changed rows:

```
psl2_4   order=60      degree=5
psl2_8   order=504     degree=9
psl2_9   order=360     degree=10
psl3_4   order=20160   degree=21
```

Degrees may also change — the projective space is computed over the correct field now. Record whatever the script produces; do not hand-edit the file.

- [ ] **Step 7: Full verification**

Run: `lease run --cpus 8 --mem 16G --time 1h -- .venv/bin/python -m pytest tests/ -q -m "not network"`
Expected: PASS.

Run: `.venv/bin/python -m mypy && ty check gdg/bench gdg/generators tests/bench && .venv/bin/python -m ruff check gdg tests scripts && .venv/bin/python -m ruff format --check gdg tests scripts`
Expected: clean.

- [ ] **Step 8: Commit**

```bash
git add -A
git commit -m "fix(generators): build real PSL groups over prime-power fields

generate_psl2_matrices and generate_psl3_matrices used elementary
matrices with prime-field coefficients only, which generate a proper
subgroup when q = p^n with n > 1. Measured against the closed forms:
psl2_4 built order 10 instead of 60, psl2_8 built 18 instead of 504,
psl2_9 built 60 instead of 360, and psl3_4 built 168 instead of 20160.

Two of those, psl2_4 and psl2_8, are solvable groups that sat in the
NC1 class, and psl2_4 is at degree 5 inside the degree-matched cohort
against s5 and a5 - so the headline TC0-vs-NC1 comparison was
contaminated. psl2_9 and psl3_4 were silent duplicates of a5 and
psl2_7.

The corrected generating sets apply only when n > 1. The prime-field
path is untouched, so the eight PSL groups with prime q keep the
element ordering their published targets are indices into, verified
against the published permutation_map.

The published v1 data for these four groups is void and needs
regeneration."
```

---

### Task 6: Deterministic per-item sampling

**Files:**
- Create: `gdg/bench/sampling.py`
- Test: `tests/bench/test_sampling.py`

**Interfaces:**
- Consumes: `TASK_SCHEMA` (Task 1)
- Produces: `item_seed(schema, group, length, index, seed) -> int`; `item_rng(schema, group, length, index, seed) -> np.random.Generator`

**Context:** The old scheme called global `np.random.seed` in `__init__`, so output depended on what else was generated earlier in the same process — `generate_all.py s5` and `generate_all.py all` produced different data. Per-item derivation removes that coupling entirely.

- [ ] **Step 1: Write the failing test**

Create `tests/bench/test_sampling.py`:

```python
"""Tests for deterministic per-item RNG derivation."""

import numpy as np

from gdg.bench import TASK_SCHEMA
from gdg.bench.sampling import item_rng, item_seed


def test_seed_is_reproducible():
    a = item_seed(TASK_SCHEMA, "s5", 16, 3, 0)
    b = item_seed(TASK_SCHEMA, "s5", 16, 3, 0)
    assert a == b


def test_seed_varies_with_every_component():
    base = item_seed(TASK_SCHEMA, "s5", 16, 3, 0)
    assert item_seed(TASK_SCHEMA, "a5", 16, 3, 0) != base
    assert item_seed(TASK_SCHEMA, "s5", 32, 3, 0) != base
    assert item_seed(TASK_SCHEMA, "s5", 16, 4, 0) != base
    assert item_seed(TASK_SCHEMA, "s5", 16, 3, 1) != base
    assert item_seed("gdg.tasks/2", "s5", 16, 3, 0) != base


def test_delimiters_prevent_field_collisions():
    """('s5', 16) and ('s', 516) must not hash to the same stream."""
    assert item_seed(TASK_SCHEMA, "s5", 16, 0, 0) != item_seed(TASK_SCHEMA, "s", 516, 0, 0)


def test_rng_draws_are_reproducible():
    a = item_rng(TASK_SCHEMA, "s5", 16, 3, 0).integers(0, 120, size=16)
    b = item_rng(TASK_SCHEMA, "s5", 16, 3, 0).integers(0, 120, size=16)
    assert a.tolist() == b.tolist()


def test_draws_are_independent_of_global_numpy_state():
    """The defect this replaces: unrelated global RNG use shifted the stream."""
    np.random.seed(1234)
    a = item_rng(TASK_SCHEMA, "s5", 16, 3, 0).integers(0, 120, size=16)
    np.random.rand(100)
    b = item_rng(TASK_SCHEMA, "s5", 16, 3, 0).integers(0, 120, size=16)
    assert a.tolist() == b.tolist()


def test_neighbouring_items_differ():
    a = item_rng(TASK_SCHEMA, "s5", 16, 0, 0).integers(0, 120, size=16)
    b = item_rng(TASK_SCHEMA, "s5", 16, 1, 0).integers(0, 120, size=16)
    assert a.tolist() != b.tolist()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m pytest tests/bench/test_sampling.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'gdg.bench.sampling'`

- [ ] **Step 3: Write `gdg/bench/sampling.py`**

```python
"""Deterministic RNG derivation, seeded per task item.

Each task's randomness is derived from ``(schema, group, length, index, seed)``
alone. Nothing depends on generation order, on how many groups preceded this
one, or on the global numpy random state. That makes sweeps shardable and
resumable, and makes a single item regenerable in isolation.
"""

from __future__ import annotations

import hashlib

import numpy as np

__all__ = ["item_rng", "item_seed"]


def item_seed(schema: str, group: str, length: int, index: int, seed: int) -> int:
    """Derive a 64-bit seed for one task item.

    The components are joined with a delimiter that cannot appear in a group
    name, so ``("s5", 16)`` and ``("s", 516)`` cannot collide.

    Args:
        schema: Task-file schema string, so a format change can move the stream
            deliberately rather than colliding with earlier output.
        group: Group name, e.g. ``"s5"``.
        length: Sequence length for this task.
        index: Task index within its (group, length) cell.
        seed: The master seed from the CLI.

    Returns:
        A 64-bit unsigned integer.
    """
    key = f"{schema}|{group}|{length}|{index}|{seed}".encode()
    return int.from_bytes(hashlib.blake2b(key, digest_size=8).digest(), "big")


def item_rng(
    schema: str, group: str, length: int, index: int, seed: int
) -> np.random.Generator:
    """Construct an independent PCG64 generator for one task item.

    Args:
        schema: Task-file schema string.
        group: Group name.
        length: Sequence length for this task.
        index: Task index within its (group, length) cell.
        seed: The master seed from the CLI.

    Returns:
        A generator whose stream depends only on the arguments.
    """
    return np.random.default_rng(item_seed(schema, group, length, index, seed))
```

- [ ] **Step 4: Run tests**

Run: `.venv/bin/python -m pytest tests/bench/test_sampling.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add gdg/bench/sampling.py tests/bench/test_sampling.py
git commit -m "feat(bench): add per-item deterministic RNG derivation

Replaces global np.random.seed, under which output depended on what else
was generated first in the same process. Seeds derive from
(schema, group, length, index, seed) only, making sweeps shardable,
resumable and immune to unrelated global RNG use."
```

---

### Task 7: Task file format

**Files:**
- Create: `gdg/bench/task.py`
- Test: `tests/bench/test_task.py`

**Interfaces:**
- Consumes: `TaskFileError` (Task 2), `TASK_SCHEMA` (Task 1)
- Produces: `Task(id, length, input, target, prompt, answer)`; `Manifest(...)`; `write_tasks(path, manifest, tasks) -> None`; `read_tasks(path) -> tuple[Manifest, Iterator[Task]]`

- [ ] **Step 1: Write the failing test**

Create `tests/bench/test_task.py`:

```python
"""Tests for the JSONL task file format."""

import json

import pytest

from gdg.bench import TASK_SCHEMA
from gdg.bench.errors import TaskFileError
from gdg.bench.task import Manifest, Task, read_tasks, write_tasks


def _manifest() -> Manifest:
    return Manifest(
        schema=TASK_SCHEMA,
        group="s3",
        family="symmetric",
        params={"n": 3},
        degree=3,
        order=6,
        solvable=True,
        complexity_class="tc0",
        seed=0,
        gdg_version="0.2.0",
        renderer="cycle",
        lengths=(3,),
        n=1,
        table_sha256="0" * 64,
        elements={0: (0, 1, 2), 1: (1, 2, 0)},
    )


# (0 1 2) has order 3, so composing it three times gives the identity.
# Keep this fixture mathematically correct: it is the first worked example a
# reader of these tests will copy.
_PROMPT = "Compute (0 1 2) . (0 1 2) . (0 1 2) in S3."


def _task() -> Task:
    return Task(
        id="s3/len3/0000",
        length=3,
        input=(1, 1, 1),
        target=0,
        prompt=_PROMPT,
        answer="()",
        prompt_chars=len(_PROMPT),
    )


def test_round_trip(tmp_path):
    path = tmp_path / "tasks.jsonl"
    write_tasks(path, _manifest(), [_task()])
    manifest, tasks = read_tasks(path)
    listed = list(tasks)
    assert manifest == _manifest()
    assert listed == [_task()]


def test_manifest_is_the_first_line(tmp_path):
    path = tmp_path / "tasks.jsonl"
    write_tasks(path, _manifest(), [_task()])
    first = json.loads(path.read_text().splitlines()[0])
    assert first["schema"] == TASK_SCHEMA
    assert first["group"] == "s3"


def test_element_keys_survive_as_integers(tmp_path):
    """JSON object keys are strings; they must come back as ints."""
    path = tmp_path / "tasks.jsonl"
    write_tasks(path, _manifest(), [_task()])
    manifest, _ = read_tasks(path)
    assert set(manifest.elements) == {0, 1}
    assert manifest.elements[1] == (1, 2, 0)


def test_unknown_schema_is_rejected(tmp_path):
    path = tmp_path / "tasks.jsonl"
    path.write_text(json.dumps({"schema": "gdg.tasks/99", "group": "s3"}) + "\n")
    with pytest.raises(TaskFileError, match="schema"):
        read_tasks(path)


def test_empty_file_is_rejected(tmp_path):
    path = tmp_path / "tasks.jsonl"
    path.write_text("")
    with pytest.raises(TaskFileError):
        read_tasks(path)


def test_malformed_json_is_rejected(tmp_path):
    path = tmp_path / "tasks.jsonl"
    path.write_text("{not json\n")
    with pytest.raises(TaskFileError):
        read_tasks(path)


def test_reading_is_streaming(tmp_path):
    """read_tasks must not materialise every task before yielding the first."""
    import collections.abc

    path = tmp_path / "tasks.jsonl"
    write_tasks(path, _manifest(), [_task()] * 3)
    _, tasks = read_tasks(path)
    assert isinstance(tasks, collections.abc.Iterator)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m pytest tests/bench/test_task.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'gdg.bench.task'`

- [ ] **Step 3: Write `gdg/bench/task.py`**

```python
"""JSONL task file format.

Line 1 is the manifest; every subsequent line is one task. ``Manifest`` and
``Task`` mirror those JSON objects field for field, so the on-disk format is the
interface and there is no separate in-memory schema to drift from it.

The manifest carries exactly the element indices referenced anywhere in the
file, so a task is checkable without any out-of-band lookup table.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from gdg.bench import TASK_SCHEMA
from gdg.bench.errors import TaskFileError

__all__ = ["Manifest", "Task", "read_tasks", "write_tasks"]


@dataclass(frozen=True)
class Task:
    """One composition problem."""

    id: str
    length: int
    input: tuple[int, ...]
    target: int
    prompt: str
    answer: str
    prompt_chars: int


@dataclass(frozen=True)
class Manifest:
    """File-level header describing how the tasks were produced."""

    schema: str
    group: str
    family: str
    params: Mapping[str, int]
    degree: int
    order: int
    solvable: bool
    complexity_class: str
    seed: int
    gdg_version: str
    renderer: str
    lengths: tuple[int, ...]
    n: int
    table_sha256: str
    elements: Mapping[int, tuple[int, ...]]


def write_tasks(path: Path, manifest: Manifest, tasks: Iterable[Task]) -> None:
    """Write a manifest and its tasks as JSONL.

    Args:
        path: Destination file. Parent directories are created.
        manifest: File-level header, written as line 1.
        tasks: Tasks to write, consumed lazily.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    header = asdict(manifest)
    header["lengths"] = list(manifest.lengths)
    header["elements"] = {
        str(index): list(perm) for index, perm in sorted(manifest.elements.items())
    }
    with path.open("w", encoding="utf-8") as handle:
        handle.write(json.dumps(header, separators=(",", ":")) + "\n")
        for task in tasks:
            record = asdict(task)
            record["input"] = list(task.input)
            handle.write(json.dumps(record, separators=(",", ":")) + "\n")


def _parse_manifest(raw: str, path: Path) -> Manifest:
    try:
        data: dict[str, Any] = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise TaskFileError(f"{path}: manifest line is not valid JSON: {exc}") from exc
    schema = data.get("schema")
    if schema != TASK_SCHEMA:
        raise TaskFileError(
            f"{path}: unsupported schema {schema!r}, expected {TASK_SCHEMA!r}"
        )
    try:
        return Manifest(
            schema=data["schema"],
            group=data["group"],
            family=data["family"],
            params=data["params"],
            degree=data["degree"],
            order=data["order"],
            solvable=data["solvable"],
            complexity_class=data["complexity_class"],
            seed=data["seed"],
            gdg_version=data["gdg_version"],
            renderer=data["renderer"],
            lengths=tuple(data["lengths"]),
            n=data["n"],
            table_sha256=data["table_sha256"],
            elements={
                int(key): tuple(value) for key, value in data["elements"].items()
            },
        )
    except KeyError as exc:
        raise TaskFileError(f"{path}: manifest is missing field {exc}") from exc


def _iter_tasks(path: Path) -> Iterator[Task]:
    with path.open(encoding="utf-8") as handle:
        handle.readline()  # manifest, already parsed
        for number, line in enumerate(handle, start=2):
            if not line.strip():
                continue
            try:
                data = json.loads(line)
                yield Task(
                    id=data["id"],
                    length=data["length"],
                    input=tuple(data["input"]),
                    target=data["target"],
                    prompt=data["prompt"],
                    answer=data["answer"],
                    prompt_chars=data["prompt_chars"],
                )
            except (json.JSONDecodeError, KeyError) as exc:
                raise TaskFileError(f"{path}: line {number} is malformed: {exc}") from exc


def read_tasks(path: Path) -> tuple[Manifest, Iterator[Task]]:
    """Read a task file, streaming the tasks.

    Args:
        path: Task file to read.

    Returns:
        The manifest and a lazy iterator over tasks.

    Raises:
        TaskFileError: If the file is empty, malformed, or uses an unsupported
            schema.
    """
    try:
        with path.open(encoding="utf-8") as handle:
            first = handle.readline()
    except OSError as exc:
        raise TaskFileError(f"{path}: cannot read: {exc}") from exc
    if not first.strip():
        raise TaskFileError(f"{path}: file is empty")
    return _parse_manifest(first, path), _iter_tasks(path)
```

- [ ] **Step 4: Run tests**

Run: `.venv/bin/python -m pytest tests/bench/test_task.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add gdg/bench/task.py tests/bench/test_task.py
git commit -m "feat(bench): add self-describing JSONL task file format

Manifest carries the referenced element table so a task is checkable
with no out-of-band file, which is the failure that led a downstream
user to drop every non-abelian group."
```

---

### Task 8: Renderer protocol and the index renderer

**Files:**
- Create: `gdg/bench/render/__init__.py`, `gdg/bench/render/index.py`
- Test: `tests/bench/test_render_registry.py`

**Interfaces:**
- Consumes: `RendererError` (Task 2), `GroupSpec` (Task 3)
- Produces: `Renderer` Protocol with `name`, `render_prompt(input, spec, elements)`, `render_answer(target, spec, elements)`, `parse_answer(text, spec, elements) -> int | None`; `register_renderer(name)`; `get_renderer(name) -> Renderer`; `available_renderers() -> list[str]`

**Note on the Protocol signature:** `render_prompt` takes the raw input tuple rather than a `Task`, because a `Task` cannot be built until its prompt exists. This avoids a circular construction order.

- [ ] **Step 1: Write the failing test**

Create `tests/bench/test_render_registry.py`:

```python
"""Tests for the renderer registry and the index renderer."""

import pytest

from gdg.bench import registry
from gdg.bench.errors import RendererError
from gdg.bench.groups import build_elements
from gdg.bench.render import available_renderers, get_renderer


def _elements(name: str) -> dict[int, tuple[int, ...]]:
    return {
        i: tuple(int(x) for x in perm)
        for i, perm in enumerate(build_elements(registry.get(name)))
    }


def test_index_renderer_is_registered():
    assert "index" in available_renderers()


def test_unknown_renderer_lists_alternatives():
    with pytest.raises(RendererError) as exc:
        get_renderer("nope")
    assert "index" in str(exc.value)


def test_index_renderer_emits_space_separated_ids():
    spec = registry.get("s3")
    renderer = get_renderer("index")
    prompt = renderer.render_prompt((3, 1, 4), spec, _elements("s3"))
    assert prompt == "3 1 4"


def test_index_renderer_answer_round_trips():
    spec = registry.get("s3")
    renderer = get_renderer("index")
    elements = _elements("s3")
    for target in range(spec.order):
        text = renderer.render_answer(target, spec, elements)
        assert renderer.parse_answer(text, spec, elements) == target


def test_index_renderer_rejects_out_of_range():
    spec = registry.get("s3")
    renderer = get_renderer("index")
    elements = _elements("s3")
    assert renderer.parse_answer("999", spec, elements) is None
    assert renderer.parse_answer("not a number", spec, elements) is None
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m pytest tests/bench/test_render_registry.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'gdg.bench.render'`

- [ ] **Step 3: Write `gdg/bench/render/__init__.py`**

```python
"""Prompt renderers.

The same underlying task can be rendered for very different consumers: a model
trained from scratch wants raw index tokens, while a pretrained LLM needs the
permutations written out, because the index labels are arbitrary to it.

``parse_answer`` returns an element **index**, which is what makes cycle
notation scorable: parse the string to a permutation, then look it up. ``(0 1 2)``
and ``(1 2 0)`` resolve to the same index, so canonicalisation falls out of the
interface rather than needing extra machinery.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Protocol, runtime_checkable

from gdg.bench.errors import RendererError
from gdg.bench.registry import GroupSpec

__all__ = [
    "Renderer",
    "available_renderers",
    "get_renderer",
    "register_renderer",
]

Elements = Mapping[int, tuple[int, ...]]


@runtime_checkable
class Renderer(Protocol):
    """Renders composition tasks to text and parses answers back."""

    name: str

    def render_prompt(
        self, input_ids: Sequence[int], spec: GroupSpec, elements: Elements
    ) -> str:
        """Render the question shown to a model."""
        ...

    def render_answer(self, target: int, spec: GroupSpec, elements: Elements) -> str:
        """Render the reference answer."""
        ...

    def parse_answer(self, text: str, spec: GroupSpec, elements: Elements) -> int | None:
        """Parse model output into an element index, or None if unparseable."""
        ...


_REGISTRY: dict[str, Renderer] = {}


RendererT = TypeVar("RendererT", bound=Renderer)


def register_renderer(name: str) -> Callable[[type[RendererT]], type[RendererT]]:
    """Register a renderer class under ``name``.

    A TypeVar bound to the Protocol rather than a bare ``type`` with
    ``# type: ignore``: this way a class missing ``name`` is rejected at check
    time instead of being silently patched by the decorator.

    Args:
        name: Public renderer name used by ``--renderer``.

    Returns:
        A class decorator that registers the class and returns it unchanged.

    Raises:
        RendererError: If the class's own ``name`` disagrees with ``name``. A
            sweep manifest records ``renderer.name``, so a disagreement would
            mislabel every task file produced - the likely shape being a
            copy-pasted renderer whose decorator argument was updated but whose
            class attribute was not.
    """

    def decorate(cls: type[RendererT]) -> type[RendererT]:
        instance = cls()
        if instance.name != name:
            raise RendererError(
                f"renderer {cls.__name__} is registered as {name!r} but names "
                f"itself {instance.name!r}"
            )
        _REGISTRY[name] = instance
        return cls

    return decorate


def get_renderer(name: str) -> Renderer:
    """Look up a registered renderer.

    Args:
        name: Renderer name.

    Returns:
        The renderer instance.

    Raises:
        RendererError: If no renderer is registered under that name.
    """
    _load_builtin_renderers()
    try:
        return _REGISTRY[name]
    except KeyError:
        raise RendererError(
            f"unknown renderer {name!r}; available: {', '.join(sorted(_REGISTRY))}"
        ) from None


def available_renderers() -> list[str]:
    """List registered renderer names, sorted."""
    _load_builtin_renderers()
    return sorted(_REGISTRY)


def _load_builtin_renderers() -> None:
    """Import the built-in renderer modules so they self-register."""
    from gdg.bench.render import cycle, index, inline  # noqa: F401
```

- [ ] **Step 4: Write `gdg/bench/render/index.py`**

```python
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

    def render_prompt(
        self, input_ids: Sequence[int], spec: GroupSpec, elements: Elements
    ) -> str:
        """Render the input as space-separated indices."""
        return " ".join(str(i) for i in input_ids)

    def render_answer(self, target: int, spec: GroupSpec, elements: Elements) -> str:
        """Render the answer as a bare index."""
        return str(target)

    def parse_answer(self, text: str, spec: GroupSpec, elements: Elements) -> int | None:
        """Parse a bare index, returning None if absent or out of range."""
        stripped = text.strip()
        if not stripped.isdigit():
            return None
        value = int(stripped)
        return value if 0 <= value < spec.order else None
```

- [ ] **Step 5: Write `_load_builtin_renderers` to import only what exists**

`cycle.py` and `inline.py` do not exist yet; Tasks 8 and 9 create them and each extends this import list by one name. Write it importing only `index` for now:

```python
def _load_builtin_renderers() -> None:
    """Import the built-in renderer modules so they self-register."""
    from gdg.bench.render import index  # noqa: F401
```

No stub files are needed — the import list grows as renderers land.

- [ ] **Step 6: Run tests**

Run: `.venv/bin/python -m pytest tests/bench/test_render_registry.py -v`
Expected: PASS

- [ ] **Step 7: Commit**

```bash
git add gdg/bench/render/ tests/bench/test_render_registry.py
git commit -m "feat(bench): add renderer protocol and raw-index renderer

parse_answer returns an element index rather than a string, so answer
canonicalisation is a property of the interface rather than per-renderer
machinery."
```

---

### Task 9: Cycle-notation renderer

**Files:**
- Create: `gdg/bench/render/cycle.py` (replacing the placeholder)
- Modify: `gdg/bench/render/__init__.py` (restore the `cycle` import)
- Test: `tests/bench/test_render_cycle.py`

**Interfaces:**
- Consumes: `register_renderer`, `Elements`, `GroupSpec`
- Produces: renderer registered as `"cycle"`; helpers `perm_to_cycles(perm) -> str`, `cycles_to_perm(text, degree) -> np.ndarray | None`

**Context:** This is the default LLM-facing renderer. Cycle notation is not unique, so `parse_answer` must resolve any valid spelling to the same index. Products of non-disjoint cycles are parsed under the section 3 convention (rightmost cycle acts on the point first); for the disjoint cycles this renderer emits, the order is immaterial.

**Note:** `gdg/bench/render/cycle.py` does not exist yet — Task 7 deliberately left it out rather than stubbing it. Create it fresh here.

**Do not add a module-scope renderer import to `tests/bench/test_render_registry.py`.** Importing a renderer class at module scope registers it as an import side effect, which makes the lazy-registration tests pass even if `_load_builtin_renderers` is gutted. Task 8 hit exactly that and fixed it; the module docstring records the constraint.

- [ ] **Step 1: Write the failing test**

Create `tests/bench/test_render_cycle.py`:

```python
"""Tests for the cycle-notation renderer."""

import numpy as np
import pytest

from gdg.bench import registry
from gdg.bench.groups import build_elements
from gdg.bench.render import get_renderer
from gdg.bench.render.cycle import cycles_to_perm, perm_to_cycles


def _elements(name: str) -> dict[int, tuple[int, ...]]:
    return {
        i: tuple(int(x) for x in perm)
        for i, perm in enumerate(build_elements(registry.get(name)))
    }


def test_identity_renders_as_empty_cycle():
    assert perm_to_cycles(np.array([0, 1, 2])) == "()"


def test_known_cycle_renderings():
    assert perm_to_cycles(np.array([1, 2, 0])) == "(0 1 2)"
    assert perm_to_cycles(np.array([1, 0, 2])) == "(0 1)"
    assert perm_to_cycles(np.array([1, 0, 3, 2])) == "(0 1)(2 3)"


def test_parse_identity():
    assert cycles_to_perm("()", 3).tolist() == [0, 1, 2]


def test_parse_is_insensitive_to_cycle_spelling():
    """(0 1 2), (1 2 0) and (2 0 1) denote the same permutation."""
    expected = [1, 2, 0]
    for text in ["(0 1 2)", "(1 2 0)", "(2 0 1)"]:
        assert cycles_to_perm(text, 3).tolist() == expected


def test_parse_is_insensitive_to_disjoint_cycle_order():
    a = cycles_to_perm("(0 1)(2 3)", 4)
    b = cycles_to_perm("(2 3)(0 1)", 4)
    assert a.tolist() == b.tolist()


def test_parse_tolerates_whitespace_and_commas():
    assert cycles_to_perm(" ( 0 , 1 , 2 ) ", 3).tolist() == [1, 2, 0]


def test_parse_rejects_malformed_input():
    assert cycles_to_perm("(0 1", 3) is None
    assert cycles_to_perm("(0 9)", 3) is None       # point outside the degree
    assert cycles_to_perm("(0 0)", 3) is None       # repeated point
    assert cycles_to_perm("garbage", 3) is None


def test_render_parse_round_trip_across_groups():
    for name in ["s3", "s5", "a5", "c5", "d6", "q8"]:
        spec = registry.get(name)
        elements = _elements(name)
        renderer = get_renderer("cycle")
        for target in range(min(spec.order, 60)):
            text = renderer.render_answer(target, spec, elements)
            assert renderer.parse_answer(text, spec, elements) == target, (name, target)


def test_prompt_mentions_every_input_element():
    spec = registry.get("s5")
    elements = _elements("s5")
    renderer = get_renderer("cycle")
    prompt = renderer.render_prompt((3, 17, 42), spec, elements)
    for index in (3, 17, 42):
        assert perm_to_cycles(np.array(elements[index])) in prompt


def test_parse_returns_none_for_permutation_outside_the_group():
    """A valid S5 permutation that is not in A5 must not resolve."""
    spec = registry.get("a5")
    elements = _elements("a5")
    renderer = get_renderer("cycle")
    assert renderer.parse_answer("(0 1)", spec, elements) is None
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m pytest tests/bench/test_render_cycle.py -v`
Expected: FAIL with `ImportError: cannot import name 'cycles_to_perm'`

- [ ] **Step 3: Write `gdg/bench/render/cycle.py`**

```python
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


def perm_to_cycles(perm: Sequence[int]) -> str:
    """Render a permutation as disjoint cycles.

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
        if not all(tok.isdigit() for tok in tokens):
            return None
        points = [int(tok) for tok in tokens]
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

    def render_prompt(
        self, input_ids: Sequence[int], spec: GroupSpec, elements: Elements
    ) -> str:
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
        """Parse cycle notation and resolve it to an element index."""
        perm = cycles_to_perm(text, spec.degree)
        if perm is None:
            return None
        key = tuple(int(x) for x in perm)
        for index, candidate in elements.items():
            if candidate == key:
                return index
        return None
```

- [ ] **Step 4: Add `cycle` to the import list**

In `gdg/bench/render/__init__.py`, change `_load_builtin_renderers` to:

```python
def _load_builtin_renderers() -> None:
    """Import the built-in renderer modules so they self-register."""
    from gdg.bench.render import cycle, index  # noqa: F401
```

- [ ] **Step 5: Run tests**

Run: `.venv/bin/python -m pytest tests/bench/test_render_cycle.py tests/bench/test_render_registry.py -v`
Expected: PASS

Note: `parse_answer` scans `elements` linearly. That is acceptable because `elements` holds only the indices referenced by one file, not the whole group. If a caller passes a full 372 000-element mapping it will be slow but correct.

- [ ] **Step 6: Commit**

```bash
git add gdg/bench/render/cycle.py gdg/bench/render/__init__.py tests/bench/test_render_cycle.py
git commit -m "feat(bench): add cycle-notation renderer as the LLM-facing default

Parsing resolves any spelling of a cycle to the same element index, so
non-uniqueness of cycle notation does not affect scoring."
```

---

### Task 10: Inline one-line-array renderer

**Files:**
- Create: `gdg/bench/render/inline.py` (replacing the placeholder)
- Modify: `gdg/bench/render/__init__.py` (restore the `inline` import)
- Test: `tests/bench/test_render_inline.py`

**Interfaces:**
- Consumes: `register_renderer`, `Elements`, `GroupSpec`
- Produces: renderer registered as `"inline"`

**Context:** Fixed-width alternative to cycle notation: every element renders as exactly `degree` integers, so token count is a clean linear function of sequence length. Useful as a control when the cycle renderer's variable width confounds a length sweep.

**Do not add a module-scope renderer import to `tests/bench/test_render_registry.py`.** Importing a renderer class at module scope registers it as an import side effect, which makes the lazy-registration tests pass even if `_load_builtin_renderers` is gutted. Task 8 hit exactly that and fixed it; the module docstring records the constraint.

- [ ] **Step 1: Write the failing test**

Create `tests/bench/test_render_inline.py`:

```python
"""Tests for the inline one-line-array renderer."""

from gdg.bench import registry
from gdg.bench.groups import build_elements
from gdg.bench.render import available_renderers, get_renderer


def _elements(name: str) -> dict[int, tuple[int, ...]]:
    return {
        i: tuple(int(x) for x in perm)
        for i, perm in enumerate(build_elements(registry.get(name)))
    }


def test_inline_renderer_is_registered():
    assert "inline" in available_renderers()


def test_answer_is_a_bracketed_array():
    spec = registry.get("s3")
    elements = _elements("s3")
    renderer = get_renderer("inline")
    text = renderer.render_answer(0, spec, elements)
    assert text == "[0, 1, 2]"


def test_render_parse_round_trip():
    for name in ["s3", "s5", "a5", "d6"]:
        spec = registry.get(name)
        elements = _elements(name)
        renderer = get_renderer("inline")
        for target in range(min(spec.order, 60)):
            text = renderer.render_answer(target, spec, elements)
            assert renderer.parse_answer(text, spec, elements) == target


def test_element_width_is_constant():
    """Every element renders to the same number of integers."""
    spec = registry.get("s5")
    elements = _elements("s5")
    renderer = get_renderer("inline")
    widths = {
        renderer.render_answer(t, spec, elements).count(",") for t in range(spec.order)
    }
    assert widths == {spec.degree - 1}


def test_parse_tolerates_missing_brackets_and_extra_prose():
    spec = registry.get("s3")
    elements = _elements("s3")
    renderer = get_renderer("inline")
    assert renderer.parse_answer("0, 1, 2", spec, elements) == 0
    assert renderer.parse_answer("The answer is [0, 1, 2].", spec, elements) == 0


def test_parse_rejects_wrong_length_and_non_permutations():
    spec = registry.get("s3")
    elements = _elements("s3")
    renderer = get_renderer("inline")
    assert renderer.parse_answer("[0, 1]", spec, elements) is None
    assert renderer.parse_answer("[0, 0, 0]", spec, elements) is None
    assert renderer.parse_answer("nothing here", spec, elements) is None
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m pytest tests/bench/test_render_inline.py -v`
Expected: FAIL — `"inline" not in available_renderers()`

- [ ] **Step 3: Write `gdg/bench/render/inline.py`**

```python
"""One-line-array renderer.

Each element renders as exactly ``degree`` integers, so prompt width is a clean
linear function of sequence length. That makes it the better control condition
when sweeping length, since the cycle renderer's width varies per element.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

from gdg.bench.registry import GroupSpec
from gdg.bench.render import Elements, register_renderer

__all__ = ["InlineRenderer"]

_INT_PATTERN = re.compile(r"\d+")


def _format(perm: Sequence[int]) -> str:
    return "[" + ", ".join(str(int(x)) for x in perm) + "]"


@register_renderer("inline")
class InlineRenderer:
    """Renders permutations as explicit one-line arrays."""

    name = "inline"

    def render_prompt(
        self, input_ids: Sequence[int], spec: GroupSpec, elements: Elements
    ) -> str:
        """Render the composition question as a list of arrays."""
        factors = ", then ".join(_format(elements[i]) for i in input_ids)
        return (
            f"Each array below maps point i to the value at position i, over "
            f"{spec.degree} points labelled 0 to {spec.degree - 1}. Starting from "
            f"a point, apply {factors}. Give the resulting permutation as a "
            f"single array of {spec.degree} integers."
        )

    def render_answer(self, target: int, spec: GroupSpec, elements: Elements) -> str:
        """Render the reference answer as a one-line array."""
        return _format(elements[target])

    def parse_answer(self, text: str, spec: GroupSpec, elements: Elements) -> int | None:
        """Parse the last ``degree`` integers in the text into an element index."""
        found = _INT_PATTERN.findall(text)
        if len(found) < spec.degree:
            return None
        candidate = tuple(int(tok) for tok in found[-spec.degree :])
        if sorted(candidate) != list(range(spec.degree)):
            return None
        for index, perm in elements.items():
            if perm == candidate:
                return index
        return None
```

- [ ] **Step 4: Add `inline` to the import list**

In `gdg/bench/render/__init__.py`, complete the three-module import:

```python
def _load_builtin_renderers() -> None:
    """Import the built-in renderer modules so they self-register."""
    from gdg.bench.render import cycle, index, inline  # noqa: F401
```

- [ ] **Step 5: Run tests**

Run: `.venv/bin/python -m pytest tests/bench/ -v -m "not slow"`
Expected: PASS

- [ ] **Step 6: Commit**

```bash
git add gdg/bench/render/inline.py gdg/bench/render/__init__.py tests/bench/test_render_inline.py
git commit -m "feat(bench): add inline one-line-array renderer

Fixed-width alternative to cycle notation, so prompt width scales
linearly with sequence length rather than varying per element."
```

---

### Task 11: Sweep generation

**Files:**
- Create: `gdg/bench/generate.py`
- Test: `tests/bench/test_generate.py`

**Interfaces:**
- Consumes: everything from Tasks 1-9
- Produces: `generate_tasks(spec, lengths, n, seed, renderer_name) -> tuple[Manifest, list[Task]]`

- [ ] **Step 1: Write the failing test**

Create `tests/bench/test_generate.py`:

```python
"""Tests for deterministic sweep generation."""

import numpy as np

from gdg.bench import registry
from gdg.bench.compose import compose_sequence
from gdg.bench.generate import generate_tasks
from gdg.bench.groups import build_elements


def test_task_count_and_shape():
    spec = registry.get("s5")
    manifest, tasks = generate_tasks(spec, lengths=(4, 8), n=10, seed=0)
    assert len(tasks) == 20
    assert manifest.group == "s5"
    assert manifest.lengths == (4, 8)
    assert manifest.n == 10
    assert all(len(t.input) == t.length for t in tasks)
    assert sorted({t.length for t in tasks}) == [4, 8]


def test_targets_are_correct_compositions():
    spec = registry.get("s5")
    elements = build_elements(spec)
    _, tasks = generate_tasks(spec, lengths=(6,), n=50, seed=0)
    for task in tasks:
        expected = compose_sequence([elements[i] for i in task.input], spec.degree)
        assert np.array_equal(expected, elements[task.target])


def test_generation_is_reproducible():
    spec = registry.get("s5")
    a = generate_tasks(spec, lengths=(4,), n=20, seed=0)[1]
    b = generate_tasks(spec, lengths=(4,), n=20, seed=0)[1]
    assert a == b


def test_generation_is_independent_of_order():
    """The defect this replaces: output depended on what was generated first."""
    s5 = registry.get("s5")
    alone = generate_tasks(s5, lengths=(4,), n=20, seed=0)[1]
    generate_tasks(registry.get("s3"), lengths=(9,), n=33, seed=0)
    generate_tasks(registry.get("a5"), lengths=(7,), n=11, seed=0)
    after = generate_tasks(s5, lengths=(4,), n=20, seed=0)[1]
    assert alone == after


def test_generation_is_independent_of_global_numpy_state():
    spec = registry.get("s5")
    np.random.seed(99)
    a = generate_tasks(spec, lengths=(4,), n=20, seed=0)[1]
    np.random.rand(1000)
    b = generate_tasks(spec, lengths=(4,), n=20, seed=0)[1]
    assert a == b


def test_different_seeds_give_different_tasks():
    spec = registry.get("s5")
    a = generate_tasks(spec, lengths=(4,), n=20, seed=0)[1]
    b = generate_tasks(spec, lengths=(4,), n=20, seed=1)[1]
    assert a != b


def test_manifest_elements_cover_every_referenced_index():
    spec = registry.get("s5")
    manifest, tasks = generate_tasks(spec, lengths=(4, 8), n=25, seed=0)
    referenced = {i for t in tasks for i in t.input} | {t.target for t in tasks}
    assert set(manifest.elements) == referenced


def test_manifest_records_the_table_hash_and_renderer():
    spec = registry.get("s5")
    manifest, _ = generate_tasks(spec, lengths=(4,), n=5, seed=0, renderer_name="inline")
    assert manifest.renderer == "inline"
    assert len(manifest.table_sha256) == 64


def test_task_ids_are_stable_and_unique():
    spec = registry.get("s5")
    _, tasks = generate_tasks(spec, lengths=(4, 8), n=10, seed=0)
    ids = [t.id for t in tasks]
    assert len(set(ids)) == len(ids)
    assert tasks[0].id == "s5/len4/0000"


def test_prompt_chars_matches_the_prompt():
    spec = registry.get("s5")
    _, tasks = generate_tasks(spec, lengths=(4,), n=5, seed=0)
    assert all(t.prompt_chars == len(t.prompt) for t in tasks)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m pytest tests/bench/test_generate.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'gdg.bench.generate'`

- [ ] **Step 3: Write `gdg/bench/generate.py`**

```python
"""Deterministic sweep generation.

Every task is derived from ``(group, length, index, seed)`` alone, so a sweep is
reproducible regardless of what else was generated in the same process, can be
sharded across machines, and can be resumed from any point.
"""

from __future__ import annotations

from collections.abc import Sequence

from gdg.bench import TASK_SCHEMA
from gdg.bench.compose import compose_sequence
from gdg.bench.groups import build_elements, element_index_map, table_sha256
from gdg.bench.registry import GroupSpec
from gdg.bench.render import get_renderer
from gdg.bench.sampling import item_rng
from gdg.bench.task import Manifest, Task

__all__ = ["generate_tasks"]


def _version() -> str:
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version("Group-Dataset-Generator")
    except PackageNotFoundError:
        return "0.0.0+unknown"


def generate_tasks(
    spec: GroupSpec,
    lengths: Sequence[int],
    n: int,
    seed: int,
    renderer_name: str = "cycle",
) -> tuple[Manifest, list[Task]]:
    """Generate one group's sweep.

    Args:
        spec: The group to generate for.
        lengths: Sequence lengths to sweep, one cell per length.
        n: Tasks per cell.
        seed: Master seed.
        renderer_name: Registered renderer name.

    Returns:
        The file manifest and the generated tasks.

    Raises:
        RendererError: If ``renderer_name`` is not registered.
        GroupNotClosedError: If a composition escapes the element set.
    """
    renderer = get_renderer(renderer_name)
    elements = build_elements(spec)
    index_of = element_index_map(elements)
    lookup = {i: tuple(int(x) for x in perm) for i, perm in enumerate(elements)}

    tasks: list[Task] = []
    referenced: set[int] = set()

    for length in lengths:
        for position in range(n):
            rng = item_rng(TASK_SCHEMA, spec.name, length, position, seed)
            input_ids = tuple(
                int(x) for x in rng.integers(0, spec.order, size=length, dtype="int64")
            )
            product = compose_sequence([elements[i] for i in input_ids], spec.degree)
            target = index_of[tuple(int(x) for x in product)]

            prompt = renderer.render_prompt(input_ids, spec, lookup)
            answer = renderer.render_answer(target, spec, lookup)

            tasks.append(
                Task(
                    id=f"{spec.name}/len{length}/{position:04d}",
                    length=length,
                    input=input_ids,
                    target=target,
                    prompt=prompt,
                    answer=answer,
                    prompt_chars=len(prompt),
                )
            )
            referenced.update(input_ids)
            referenced.add(target)

    manifest = Manifest(
        schema=TASK_SCHEMA,
        group=spec.name,
        family=spec.family,
        params=dict(spec.params),
        degree=spec.degree,
        order=spec.order,
        solvable=spec.solvable,
        complexity_class=spec.complexity_class,
        seed=seed,
        gdg_version=_version(),
        renderer=renderer_name,
        lengths=tuple(lengths),
        n=n,
        table_sha256=table_sha256(elements),
        elements={i: lookup[i] for i in sorted(referenced)},
    )
    return manifest, tasks
```

- [ ] **Step 4: Run tests**

Run: `.venv/bin/python -m pytest tests/bench/test_generate.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add gdg/bench/generate.py tests/bench/test_generate.py
git commit -m "feat(bench): add deterministic sweep generation

Tasks derive from (group, length, index, seed) only. Tested to be
identical regardless of generation order or global numpy state, which
the previous scheme was not."
```

---

### Task 12: Verifier

**Files:**
- Create: `gdg/bench/verify.py`
- Test: `tests/bench/test_verify.py`

**Interfaces:**
- Consumes: `read_tasks` (Task 7), `compose_sequence` (Task 1), `build_elements`/`table_sha256` (Task 4)
- Produces: `VerifyReport(checked, passed, failed, failures)`; `verify_file(path) -> VerifyReport`; `verify_against_registry(path) -> VerifyReport`

**Two consistency checks this task owns, handed forward from Task 7.** `gdg/bench/task.py` deliberately validates only *shape* — it converts JSON syntax and type confusion into `TaskFileError`, and stops there. Nothing currently validates that a task file's contents make sense together, and Task 7's review flagged that `verify` is the natural owner. Both belong in `verify_file`, reported as failures rather than raised:

1. **Manifest-versus-records consistency.** `n` and `lengths` in the manifest must describe the records actually present: every record's `length` must appear in `manifest.lengths`, `len(record.input)` must equal `record.length`, and each declared length must have exactly `n` records. Task 7's own fixtures violate this — `_manifest()` declares `n=1, lengths=(3,)` while `_distinct_tasks()` writes four records of lengths 3, 2, 4, 2 — so **fix those fixtures in `tests/bench/test_task.py` as part of this task**. They are example files a reader may copy.

2. **Semantic field validation.** `order` and `degree` must be positive integers; every value in `elements` must be a permutation of exactly `range(degree)` — right length, no repeats, no out-of-range points; and every index in any `input` or `target` must be present in `elements`. Today these surface only when they happen to break composition, which means a malformed file can report "passed" for tasks it never really checked.

Add a test for each, and confirm by mutation that a file violating one is reported as failed rather than silently passing.

- [ ] **Step 1: Write the failing test**

Create `tests/bench/test_verify.py`:

```python
"""Tests for the shipped verifier."""

import json

import pytest

from gdg.bench import registry
from gdg.bench.errors import TaskFileError
from gdg.bench.generate import generate_tasks
from gdg.bench.task import write_tasks
from gdg.bench.verify import verify_against_registry, verify_file


def _write(tmp_path, name="s5", lengths=(4, 8), n=10, seed=0):
    path = tmp_path / "tasks.jsonl"
    manifest, tasks = generate_tasks(registry.get(name), lengths, n, seed)
    write_tasks(path, manifest, tasks)
    return path


def test_generated_file_verifies(tmp_path):
    report = verify_file(_write(tmp_path))
    assert report.checked == 20
    assert report.passed == 20
    assert report.failed == 0
    assert report.ok is True


def test_verify_uses_only_the_file(tmp_path, monkeypatch):
    """verify_file must not reconstruct the group or touch the network."""
    path = _write(tmp_path)

    def explode(*args, **kwargs):
        raise AssertionError("verify_file must not construct the group")

    monkeypatch.setattr("gdg.bench.verify.build_elements", explode)
    assert verify_file(path).ok is True


def test_corrupted_target_is_detected(tmp_path):
    path = _write(tmp_path)
    lines = path.read_text().splitlines()
    record = json.loads(lines[1])
    record["target"] = (record["target"] + 1) % 120
    lines[1] = json.dumps(record)
    path.write_text("\n".join(lines) + "\n")

    report = verify_file(path)
    assert report.failed == 1
    assert report.ok is False
    assert report.failures[0].startswith("s5/len4/0000")


def test_missing_element_in_manifest_is_reported(tmp_path):
    path = _write(tmp_path)
    lines = path.read_text().splitlines()
    manifest = json.loads(lines[0])
    manifest["elements"].pop(next(iter(manifest["elements"])))
    lines[0] = json.dumps(manifest)
    path.write_text("\n".join(lines) + "\n")

    report = verify_file(path)
    assert report.failed > 0


def test_verify_against_registry_checks_the_table_hash(tmp_path):
    assert verify_against_registry(_write(tmp_path)).ok is True


def test_verify_against_registry_rejects_a_wrong_hash(tmp_path):
    path = _write(tmp_path)
    lines = path.read_text().splitlines()
    manifest = json.loads(lines[0])
    manifest["table_sha256"] = "f" * 64
    lines[0] = json.dumps(manifest)
    path.write_text("\n".join(lines) + "\n")

    with pytest.raises(TaskFileError, match="table_sha256"):
        verify_against_registry(path)


def test_all_renderers_produce_verifiable_files(tmp_path):
    for renderer in ["cycle", "inline", "index"]:
        path = tmp_path / f"{renderer}.jsonl"
        manifest, tasks = generate_tasks(
            registry.get("a5"), (4,), 10, 0, renderer_name=renderer
        )
        write_tasks(path, manifest, tasks)
        assert verify_file(path).ok is True, renderer
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m pytest tests/bench/test_verify.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'gdg.bench.verify'`

- [ ] **Step 3: Write `gdg/bench/verify.py`**

```python
"""Verification shipped with the benchmark.

Scoring is defined here rather than reimplemented, and subtly varied, by each
consumer. :func:`verify_file` uses only the task file's own manifest, so it
proves the self-describing guarantee rather than assuming it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from gdg.bench.compose import compose_sequence
from gdg.bench.errors import TaskFileError
from gdg.bench.groups import build_elements, table_sha256
from gdg.bench.registry import get as get_spec
from gdg.bench.task import read_tasks

__all__ = ["VerifyReport", "verify_against_registry", "verify_file"]

_MAX_REPORTED_FAILURES = 10


@dataclass(frozen=True)
class VerifyReport:
    """Outcome of verifying a task file."""

    checked: int
    passed: int
    failed: int
    failures: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        """True when every checked task recomputed correctly."""
        return self.failed == 0 and self.checked > 0


def verify_file(path: Path) -> VerifyReport:
    """Recompute every target using only the file's embedded elements.

    Args:
        path: Task file to verify.

    Returns:
        A report of how many tasks checked out.

    Raises:
        TaskFileError: If the file is malformed or uses an unsupported schema.
    """
    manifest, tasks = read_tasks(path)
    elements = manifest.elements

    checked = passed = failed = 0
    failures: list[str] = []

    for task in tasks:
        checked += 1
        missing = [i for i in (*task.input, task.target) if i not in elements]
        if missing:
            failed += 1
            if len(failures) < _MAX_REPORTED_FAILURES:
                failures.append(
                    f"{task.id}: manifest is missing element(s) {sorted(set(missing))}"
                )
            continue

        product = compose_sequence(
            [np.asarray(elements[i], dtype=np.int64) for i in task.input],
            manifest.degree,
        )
        if tuple(int(x) for x in product) == elements[task.target]:
            passed += 1
        else:
            failed += 1
            if len(failures) < _MAX_REPORTED_FAILURES:
                failures.append(
                    f"{task.id}: recomputed {[int(x) for x in product]}, "
                    f"file claims target {task.target} = {list(elements[task.target])}"
                )

    return VerifyReport(checked=checked, passed=passed, failed=failed, failures=failures)


def verify_against_registry(path: Path) -> VerifyReport:
    """Verify a file and confirm its table hash matches the current package.

    Catches a file generated by a different package version, or against a group
    whose element ordering has changed.

    Args:
        path: Task file to verify.

    Returns:
        The same report :func:`verify_file` produces.

    Raises:
        TaskFileError: If the manifest's ``table_sha256`` does not match.
    """
    manifest, _ = read_tasks(path)
    expected = table_sha256(build_elements(get_spec(manifest.group)))
    if expected != manifest.table_sha256:
        raise TaskFileError(
            f"{path}: table_sha256 mismatch for group {manifest.group!r}; "
            f"file has {manifest.table_sha256[:12]}..., package builds "
            f"{expected[:12]}... The file was generated against a different "
            f"element ordering."
        )
    return verify_file(path)
```

- [ ] **Step 4: Run tests**

Run: `.venv/bin/python -m pytest tests/bench/test_verify.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add gdg/bench/verify.py tests/bench/test_verify.py
git commit -m "feat(bench): add shipped verifier

verify_file uses only the task file's own manifest, so the
self-describing guarantee is executable rather than aspirational."
```

---

### Task 13: CLI

**Files:**
- Create: `gdg/cli.py`
- Modify: `gdg/__init__.py`
- Test: `tests/bench/test_cli.py`

**Interfaces:**
- Consumes: everything from Tasks 1-11
- Produces: `main(argv: Sequence[str] | None = None) -> int`, wired to the `gdg` console script

- [ ] **Step 1: Write the failing test**

Create `tests/bench/test_cli.py`:

```python
"""Tests for the command-line interface."""

from gdg.cli import main


def test_groups_lists_all_94(capsys):
    assert main(["groups"]) == 0
    assert "94 group(s)" in capsys.readouterr().out


def test_groups_filters_by_class(capsys):
    assert main(["groups", "--class", "nc1"]) == 0
    out = capsys.readouterr().out
    assert "s5" in out
    assert "c5" not in out


def test_groups_cohorts_shows_matched_degrees(capsys):
    assert main(["groups", "--cohorts"]) == 0
    out = capsys.readouterr().out
    assert "degree" in out.lower()


def test_generate_writes_a_verifiable_file(tmp_path, capsys):
    out = tmp_path / "tasks.jsonl"
    code = main(
        ["generate", "--group", "s5", "--lengths", "4,8", "--n", "5",
         "--seed", "0", "--out", str(out)]
    )
    assert code == 0
    assert out.exists()
    assert main(["verify", str(out)]) == 0


def test_generate_accepts_a_class_selector(tmp_path):
    out = tmp_path / "tasks.jsonl"
    assert main(["generate", "--group", "degree5", "--lengths", "4",
                 "--n", "2", "--out", str(out)]) == 0
    assert out.exists()


def test_unknown_group_exits_nonzero_with_a_suggestion(capsys):
    assert main(["generate", "--group", "s55", "--lengths", "4", "--n", "1",
                 "--out", "/dev/null"]) == 2
    assert "s5" in capsys.readouterr().err


def test_unknown_renderer_exits_nonzero(capsys, tmp_path):
    assert main(["generate", "--group", "s5", "--lengths", "4", "--n", "1",
                 "--renderer", "nope", "--out", str(tmp_path / "t.jsonl")]) == 2
    assert "renderer" in capsys.readouterr().err


def test_verify_reports_failure_with_nonzero_exit(tmp_path, capsys):
    import json
    out = tmp_path / "tasks.jsonl"
    main(["generate", "--group", "s5", "--lengths", "4", "--n", "3", "--out", str(out)])
    lines = out.read_text().splitlines()
    record = json.loads(lines[1])
    record["target"] = (record["target"] + 1) % 120
    lines[1] = json.dumps(record)
    out.write_text("\n".join(lines) + "\n")
    assert main(["verify", str(out)]) == 1


def test_generate_is_reproducible_across_invocations(tmp_path):
    a, b = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    for path in (a, b):
        main(["generate", "--group", "s5", "--lengths", "4,8", "--n", "5",
              "--seed", "7", "--out", str(path)])
    assert a.read_text() == b.read_text()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m pytest tests/bench/test_cli.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'gdg.cli'`

- [ ] **Step 3: Write `gdg/cli.py`**

```python
"""Command-line interface for the group-composition benchmark."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from gdg.bench import registry
from gdg.bench.errors import GdgError
from gdg.bench.generate import generate_tasks
from gdg.bench.render import available_renderers
from gdg.bench.task import write_tasks
from gdg.bench.verify import verify_against_registry, verify_file

__all__ = ["main"]


def _parse_lengths(raw: str) -> list[int]:
    try:
        values = [int(part) for part in raw.split(",") if part.strip()]
    except ValueError:
        raise SystemExit(f"error: --lengths must be comma-separated integers, got {raw!r}")
    if not values or any(v < 1 for v in values):
        raise SystemExit(f"error: --lengths must be positive integers, got {raw!r}")
    return values


def _cmd_groups(args: argparse.Namespace) -> int:
    if args.cohorts:
        for degree, cohort in registry.cohorts().items():
            solvable = ", ".join(s.name for s in cohort.solvable)
            non_solvable = ", ".join(s.name for s in cohort.non_solvable)
            print(f"degree{degree}:  tc0: {solvable}\n           nc1: {non_solvable}")
        return 0

    specs = registry.select(
        complexity_class=args.complexity_class, degree=args.degree, family=args.family
    )
    print(f"{'name':<10}{'family':<20}{'class':<7}{'order':>8}{'degree':>8}")
    for spec in specs:
        print(
            f"{spec.name:<10}{spec.family:<20}{spec.complexity_class:<7}"
            f"{spec.order:>8}{spec.degree:>8}"
        )
    print(f"\n{len(specs)} group(s)")
    return 0


def _cmd_generate(args: argparse.Namespace) -> int:
    lengths = _parse_lengths(args.lengths)
    specs = registry.selectors([args.group])
    out = Path(args.out)

    if len(specs) == 1:
        manifest, tasks = generate_tasks(
            specs[0], lengths, args.n, args.seed, args.renderer
        )
        write_tasks(out, manifest, tasks)
        print(f"wrote {len(tasks)} tasks for {specs[0].name} to {out}")
        return 0

    out.mkdir(parents=True, exist_ok=True)
    total = 0
    for spec in specs:
        manifest, tasks = generate_tasks(spec, lengths, args.n, args.seed, args.renderer)
        write_tasks(out / f"{spec.name}.jsonl", manifest, tasks)
        total += len(tasks)
    print(f"wrote {total} tasks across {len(specs)} groups to {out}/")
    return 0


def _cmd_verify(args: argparse.Namespace) -> int:
    path = Path(args.tasks)
    report = (
        verify_against_registry(path) if args.against_registry else verify_file(path)
    )
    print(f"checked {report.checked}, passed {report.passed}, failed {report.failed}")
    for failure in report.failures:
        print(f"  {failure}", file=sys.stderr)
    return 0 if report.ok else 1


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="gdg", description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    groups = subparsers.add_parser("groups", help="list registered groups")
    groups.add_argument("--class", dest="complexity_class", choices=["tc0", "nc1"])
    groups.add_argument("--degree", type=int)
    groups.add_argument("--family")
    groups.add_argument("--cohorts", action="store_true",
                        help="show degree-matched TC0/NC1 cohorts")
    groups.set_defaults(func=_cmd_groups)

    generate = subparsers.add_parser("generate", help="generate a task sweep")
    generate.add_argument("--group", required=True,
                          help="group name, 'all', 'tc0', 'nc1', or 'degree<N>'")
    generate.add_argument("--lengths", required=True,
                          help="comma-separated sequence lengths, e.g. 4,8,16,32,64")
    generate.add_argument("--n", type=int, default=200, help="tasks per length")
    generate.add_argument("--seed", type=int, default=0)
    generate.add_argument("--renderer", default="cycle",
                          help=f"one of: {', '.join(available_renderers())}")
    generate.add_argument("--out", required=True,
                          help="output file, or directory when the selector expands "
                               "to several groups")
    generate.set_defaults(func=_cmd_generate)

    verify = subparsers.add_parser("verify", help="recompute every target in a file")
    verify.add_argument("tasks")
    verify.add_argument("--against-registry", action="store_true",
                        help="also confirm the manifest's table hash")
    verify.set_defaults(func=_cmd_verify)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI.

    Args:
        argv: Argument vector, defaulting to ``sys.argv[1:]``.

    Returns:
        Process exit code: 0 success, 1 verification failure, 2 usage or
        domain error.
    """
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        result: int = args.func(args)
    except GdgError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return result


if __name__ == "__main__":
    raise SystemExit(main())
```

- [ ] **Step 4: Update `gdg/__init__.py` and register the console script**

Now that `gdg/cli.py` exists, add its entry point and bring it under mypy. In `pyproject.toml`, add:

```toml
[project.scripts]
gdg = "gdg.cli:main"
```

and extend the existing mypy `files` list to `files = ["gdg/bench", "gdg/cli.py"]`.

Then update `gdg/__init__.py`:

```python
"""Group Dataset Generator: permutation-group composition datasets and benchmark."""

from gdg.bench.protocols import GroupGenerator

__all__ = ["GroupGenerator"]

__version__ = "0.2.0"
```

- [ ] **Step 5: Run tests**

Run: `.venv/bin/python -m pytest tests/bench/ -v -m "not slow"`
Expected: PASS

- [ ] **Step 6: Smoke-test the console script**

Run:
```bash
.venv/bin/python -m pip install -e . --no-deps --quiet
.venv/bin/gdg groups --cohorts
.venv/bin/gdg generate --group s5 --lengths 4,8,16 --n 5 --seed 0 --out /tmp/gdg_smoke.jsonl
.venv/bin/gdg verify /tmp/gdg_smoke.jsonl
head -c 400 /tmp/gdg_smoke.jsonl
```
Expected: cohorts printed with at least one degree; generation reports 15 tasks; verify reports `checked 15, passed 15, failed 0`.

- [ ] **Step 7: Commit**

```bash
git add gdg/cli.py gdg/__init__.py tests/bench/test_cli.py
git commit -m "feat(cli): add groups, generate and verify subcommands

Errors surface as exit code 2 with a one-line message; verification
failure is exit code 1."
```

---

### Task 14: HuggingFace corpus export

**Files:**
- Create: `gdg/bench/export_hf.py`
- Modify: `gdg/cli.py` (add the `export-hf` subcommand)
- Test: `tests/bench/test_export_hf.py`

**Interfaces:**
- Consumes: `generate_tasks` primitives, `build_elements`, `registry`
- Produces: `export_group(spec, train, test, seed, out_dir) -> dict` writing a `DatasetDict` plus `metadata.json`

**Context:** This is the second serializer on the same core, not a parallel pipeline. It reproduces the published six-column layout so downstream consumers of the corpus format keep working. `metadata.json` uses compact separators: the published files use `indent=2`, which puts every integer on its own line and accounts for most of their 200 MB.

- [ ] **Step 1: Write the failing test**

Create `tests/bench/test_export_hf.py`:

```python
"""Tests for the HuggingFace corpus export."""

import json

import numpy as np

from gdg.bench import registry
from gdg.bench.compose import compose_sequence
from gdg.bench.export_hf import export_group
from gdg.bench.groups import build_elements


def test_export_writes_expected_layout(tmp_path):
    out = tmp_path / "s3"
    meta = export_group(registry.get("s3"), train=20, test=10, seed=0, out_dir=out)
    assert (out / "metadata.json").exists()
    assert (out / "dataset_dict.json").exists()
    assert meta["group_order"] == 6
    assert meta["group_degree"] == 3


def test_columns_match_the_published_schema(tmp_path):
    from datasets import load_from_disk

    out = tmp_path / "s3"
    export_group(registry.get("s3"), train=20, test=10, seed=0, out_dir=out)
    loaded = load_from_disk(str(out))
    assert set(loaded["train"].column_names) == {
        "input_sequence", "target", "sequence_length",
        "group_degree", "group_order", "group_type",
    }
    assert len(loaded["train"]) == 20
    assert len(loaded["test"]) == 10


def test_exported_targets_are_correct(tmp_path):
    from datasets import load_from_disk

    spec = registry.get("s5")
    out = tmp_path / "s5"
    export_group(spec, train=50, test=10, seed=0, out_dir=out)
    elements = build_elements(spec)
    for row in load_from_disk(str(out))["train"]:
        ids = [int(x) for x in row["input_sequence"].split()]
        product = compose_sequence([elements[i] for i in ids], spec.degree)
        assert np.array_equal(product, elements[int(row["target"])])
        assert row["sequence_length"] == len(ids)


def test_metadata_uses_compact_separators(tmp_path):
    out = tmp_path / "s3"
    export_group(registry.get("s3"), train=5, test=5, seed=0, out_dir=out)
    raw = (out / "metadata.json").read_text()
    assert ", " not in raw
    assert json.loads(raw)["permutation_map"]["0"] == [0, 1, 2]


def test_train_and_test_do_not_share_the_same_rows(tmp_path):
    from datasets import load_from_disk

    out = tmp_path / "s5"
    export_group(registry.get("s5"), train=100, test=100, seed=0, out_dir=out)
    loaded = load_from_disk(str(out))
    train = set(loaded["train"]["input_sequence"])
    test = set(loaded["test"]["input_sequence"])
    assert len(train & test) < 5


def test_export_is_reproducible(tmp_path):
    from datasets import load_from_disk

    rows = []
    for name in ("a", "b"):
        out = tmp_path / name
        export_group(registry.get("s5"), train=20, test=5, seed=3, out_dir=out)
        rows.append(load_from_disk(str(out))["train"]["input_sequence"])
    assert rows[0] == rows[1]
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m pytest tests/bench/test_export_hf.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'gdg.bench.export_hf'`

- [ ] **Step 3: Write `gdg/bench/export_hf.py`**

```python
"""HuggingFace corpus export.

The second serializer on the benchmark core. Emits the same six-column layout as
the published v1 corpus so existing consumers keep working, while sharing one
sampler and one composer with :mod:`gdg.bench.generate`.

Train and test rows come from separate RNG streams, distinguished by a split
term in the seed derivation, so the two splits do not coincide.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from datasets import Dataset, DatasetDict

from gdg.bench import TASK_SCHEMA
from gdg.bench.compose import compose_sequence
from gdg.bench.groups import build_elements, element_index_map
from gdg.bench.registry import GroupSpec
from gdg.bench.sampling import item_rng

__all__ = ["export_group"]

_MIN_LENGTH = 3
_MAX_LENGTH = 1024


def _build_split(
    spec: GroupSpec, split: str, count: int, seed: int
) -> dict[str, list[Any]]:
    elements = build_elements(spec)
    index_of = element_index_map(elements)

    rows: dict[str, list[Any]] = {
        "input_sequence": [],
        "target": [],
        "sequence_length": [],
        "group_degree": [],
        "group_order": [],
        "group_type": [],
    }

    for position in range(count):
        rng = item_rng(f"{TASK_SCHEMA}|hf|{split}", spec.name, 0, position, seed)
        length = int(rng.integers(_MIN_LENGTH, _MAX_LENGTH + 1))
        ids = [int(x) for x in rng.integers(0, spec.order, size=length, dtype="int64")]
        product = compose_sequence([elements[i] for i in ids], spec.degree)
        target = index_of[tuple(int(x) for x in product)]

        rows["input_sequence"].append(" ".join(str(i) for i in ids))
        rows["target"].append(str(target))
        rows["sequence_length"].append(length)
        rows["group_degree"].append(spec.degree)
        rows["group_order"].append(spec.order)
        rows["group_type"].append(spec.family)

    return rows


def export_group(
    spec: GroupSpec, train: int, test: int, seed: int, out_dir: Path
) -> dict[str, Any]:
    """Write one group's corpus dump to disk.

    Args:
        spec: The group to export.
        train: Number of training rows.
        test: Number of test rows.
        seed: Master seed.
        out_dir: Destination directory, created if absent.

    Returns:
        The metadata dictionary that was written alongside the dataset.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    bundle = DatasetDict(
        {
            "train": Dataset.from_dict(_build_split(spec, "train", train, seed)),
            "test": Dataset.from_dict(_build_split(spec, "test", test, seed)),
        }
    )
    bundle.save_to_disk(str(out_dir))

    elements = build_elements(spec)
    metadata: dict[str, Any] = {
        "group_type": spec.family,
        "group_name": spec.name,
        "group_parameters": dict(spec.params),
        "group_order": spec.order,
        "group_degree": spec.degree,
        "solvable": spec.solvable,
        "complexity_class": spec.complexity_class,
        "num_train_samples": train,
        "num_test_samples": test,
        "min_seq_length": _MIN_LENGTH,
        "max_seq_length": _MAX_LENGTH,
        "seed": seed,
        "composition": (
            "For input [p_1, ..., p_n] the target is p_1 . p_2 . ... . p_n, so "
            "result(x) = p_1(p_2(...p_n(x)...)). The LAST element listed acts on "
            "the point first."
        ),
        "permutation_map": {
            str(i): [int(x) for x in perm] for i, perm in enumerate(elements)
        },
    }
    (out_dir / "metadata.json").write_text(
        json.dumps(metadata, separators=(",", ":")) + "\n"
    )
    return metadata
```

- [ ] **Step 4: Add the `export-hf` subcommand to `gdg/cli.py`**

Add this handler next to the others:

```python
def _cmd_export_hf(args: argparse.Namespace) -> int:
    from gdg.bench.export_hf import export_group

    specs = registry.selectors([args.group])
    out = Path(args.out)
    for spec in specs:
        destination = out if len(specs) == 1 else out / spec.name
        export_group(spec, args.train, args.test, args.seed, destination)
        print(f"exported {spec.name} to {destination}")
    return 0
```

And register it inside `_build_parser`, before `return parser`:

```python
    export = subparsers.add_parser("export-hf", help="write the corpus dump layout")
    export.add_argument("--group", required=True,
                        help="group name, 'all', 'tc0', 'nc1', or 'degree<N>'")
    export.add_argument("--train", type=int, default=100000)
    export.add_argument("--test", type=int, default=20000)
    export.add_argument("--seed", type=int, default=0)
    export.add_argument("--out", required=True)
    export.set_defaults(func=_cmd_export_hf)
```

- [ ] **Step 5: Run tests**

Run: `.venv/bin/python -m pytest tests/bench/test_export_hf.py tests/bench/test_cli.py -v`
Expected: PASS

- [ ] **Step 6: Commit**

```bash
git add gdg/bench/export_hf.py gdg/cli.py tests/bench/test_export_hf.py
git commit -m "feat(bench): add HuggingFace corpus export as a serializer on the core

Same six-column layout as v1 so existing consumers keep working, but
sharing one sampler and one composer with task generation. metadata.json
uses compact separators; the published files use indent=2, which is most
of why they total 200 MB."
```

---

### Task 15: Published-split regression test

**Files:**
- Create: `tests/bench/test_published_split.py`
- Test: itself

**Interfaces:**
- Consumes: `compose_sequence` (Task 1), `registry` (Task 3), `build_elements`/`table_sha256` (Task 4)
- Produces: nothing importable

**Context:** This is the before-and-after check the task brief required. Before this rewrite, recomputing published targets from `permutation_map` matched 300/300 for `s5`, `a5` and `m11` under the code convention, and 3/300, 6/300 and 0/300 under the documented one. It must still be 300/300 after. `c5` is the control: being abelian, it matches both, which is how we know the test discriminates.

- [ ] **Step 1: Write the test**

Create `tests/bench/test_published_split.py`:

```python
"""Regression tests against the published v1 dataset.

Marked network + slow: these download from huggingface.co. Run with
    pytest tests/bench/test_published_split.py -m network
"""

import json

import numpy as np
import pytest

from gdg.bench import registry
from gdg.bench.compose import compose_sequence
from gdg.bench.groups import build_elements

REPO = "BeeGass/Group-Theory-Collection"
ROWS = 300

pytestmark = [pytest.mark.network, pytest.mark.slow]


def _published(group: str):
    import pyarrow as pa
    from huggingface_hub import hf_hub_download

    meta_path = hf_hub_download(REPO, f"data/{group}/metadata.json", repo_type="dataset")
    metadata = json.loads(open(meta_path).read())

    arrow_path = hf_hub_download(
        REPO, f"data/{group}/test/data-00000-of-00001.arrow", repo_type="dataset"
    )
    with pa.memory_map(arrow_path, "rb") as source:
        try:
            table = pa.ipc.open_stream(source).read_all()
        except pa.ArrowInvalid:
            source.seek(0)
            table = pa.ipc.open_file(source).read_all()
    return metadata, table


def _match_counts(group: str) -> tuple[int, int, int]:
    """Return (rows, matches under our convention, matches under the reversed one)."""
    metadata, table = _published(group)
    perms = {
        int(k): np.asarray(v, dtype=np.int64)
        for k, v in metadata["permutation_map"].items()
    }
    degree = metadata["group_degree"]

    sequences = table.column("input_sequence").to_pylist()[:ROWS]
    targets = table.column("target").to_pylist()[:ROWS]

    ours = reversed_ = 0
    for sequence, target in zip(sequences, targets):
        ids = [int(x) for x in sequence.split()]
        expected = perms[int(target)]

        ours += np.array_equal(compose_sequence([perms[i] for i in ids], degree), expected)

        backwards = np.arange(degree)
        for i in ids:
            backwards = perms[i][backwards]
        reversed_ += np.array_equal(backwards, expected)

    return len(sequences), ours, reversed_


@pytest.mark.parametrize("group", ["s5", "a5", "m11"])
def test_published_targets_match_our_convention(group):
    rows, ours, backwards = _match_counts(group)
    assert rows == ROWS
    assert ours == ROWS, f"{group}: only {ours}/{rows} matched"
    assert backwards < ROWS // 2, (
        f"{group}: the reversed convention matched {backwards}/{rows}; this test "
        f"is not discriminating"
    )


def test_abelian_control_matches_both_conventions():
    """c5 is abelian, so both orders agree. Confirms the test can tell them apart."""
    rows, ours, backwards = _match_counts("c5")
    assert ours == rows
    assert backwards == rows


# psl2_4, psl2_8, psl2_9 and psl3_4 are deliberately absent: Task 5 corrected
# their enumeration, so their v1 published targets are void by design.
#
# psl2_2 is here for a specific reason. It is the one set-materialised group
# whose golden hash cannot detect reordering: with 6 elements of degree 3 the
# CPython set occupies a 32-slot table with no collisions, so iteration order is
# hash(tuple) & 31 and is independent of insertion order (measured over 200
# insertion permutations, all yielding one order). Its hash therefore pins the
# element set but not its order. Comparing against the published permutation_map
# is a different mechanism and does pin the order, so this is where psl2_2's
# n == 1 ordering is actually guarded.
@pytest.mark.parametrize(
    "group", ["s5", "a5", "c5", "m11", "f20", "psl2_2", "psl2_7"]
)
def test_our_generators_reproduce_the_published_permutation_map(group):
    """Element ordering must be unchanged, or every published target breaks.

    `m11`, `f20` and `psl2_7` are the important cases: those families
    materialise their elements from a Python set, so their ordering is
    set-iteration order rather than an explicit sort. `tests/generators/
    test_element_ordering.py` pins that ordering against a golden hash, but only
    against current behaviour. This test is the only place the ordering is
    checked against the actually published artifact, which is what makes the
    "reproduces the published ordering" claim in those generators' docstrings
    falsifiable. `s5` (itertools order) and `c5` (constructed directly) are
    controls.
    """
    metadata, _ = _published(group)
    published = [
        [int(x) for x in metadata["permutation_map"][str(i)]]
        for i in range(len(metadata["permutation_map"]))
    ]
    ours = [[int(x) for x in perm] for perm in build_elements(registry.get(group))]
    assert ours == published


@pytest.mark.parametrize("group", ["s5", "a5", "c5", "m11"])
def test_registry_order_and_degree_match_published_metadata(group):
    metadata, _ = _published(group)
    spec = registry.get(group)
    assert spec.order == metadata["group_order"]
    assert spec.degree == metadata["group_degree"]
```

- [ ] **Step 2: Run the test**

Run: `lease run --cpus 8 --mem 16G --time 1h -- .venv/bin/python -m pytest tests/bench/test_published_split.py -v -m network`
Expected: PASS. `s5`, `a5`, `m11` at 300/300 under our convention; `c5` matching both.

If `test_our_generators_reproduce_the_published_permutation_map` fails, **stop**. It means element ordering changed, which invalidates every published target. Do not adjust the test — report it.

- [ ] **Step 3: Commit**

```bash
git add tests/bench/test_published_split.py
git commit -m "test(bench): add regression test against the published v1 split

Recomputes targets from permutation_map for s5, a5 and m11 and requires
300/300, with c5 as the abelian control that matches both conventions.
Also pins element ordering, which published targets are indices into."
```

---

### Task 16: Documentation corrections

**Files:**
- Modify: `README.md`, `docs/HF_README.md`, `docs/ARCHITECTURE.md`
- Test: `tests/bench/test_docs.py`

**Interfaces:**
- Consumes: nothing
- Produces: nothing importable

**Context:** Three separate documentation defects, all verified: the composition order is stated backwards in both its formula and its operational gloss; the TC0/NC1 counts say 58/36 while the enumerations say 72/22; and the project structure sections reference deleted files.

- [ ] **Step 1: Write the failing test**

Create `tests/bench/test_docs.py`:

```python
"""Guards against the documentation defects that motivated this work."""

from pathlib import Path

import pytest

DOCS = [Path("README.md"), Path("docs/HF_README.md")]


@pytest.mark.parametrize("path", DOCS, ids=lambda p: str(p))
def test_no_reversed_composition_claim(path):
    text = path.read_text()
    forbidden = [
        r"p_3 \circ p_2 \circ p_1",
        "p₃ ∘ p₂ ∘ p₁",
        "First apply p₁, then p₂, then p₃",
        "right-to-left convention",
    ]
    for phrase in forbidden:
        assert phrase not in text, f"{path} still contains the reversed claim: {phrase}"


@pytest.mark.parametrize("path", DOCS, ids=lambda p: str(p))
def test_states_the_correct_convention(path):
    text = path.read_text().lower()
    assert "last element listed acts on the point first" in text


@pytest.mark.parametrize("path", DOCS, ids=lambda p: str(p))
def test_complexity_counts_are_72_and_22(path):
    text = path.read_text()
    assert "72" in text, f"{path} does not state the solvable count"
    assert "22" in text, f"{path} does not state the non-solvable count"
    for wrong in ["TC⁰ (Solvable) - 58", "NC¹ (Non-Solvable) - 36",
                  "TC⁰ Groups (58 total)", "NC¹ Groups (36 total)"]:
        assert wrong not in text, f"{path} still claims {wrong}"


def test_readme_has_the_worked_example():
    text = Path("README.md").read_text()
    assert "(0 1 2)" in text and "(0 2)" in text


def test_readme_does_not_reference_deleted_files():
    text = Path("README.md").read_text()
    assert "generate_all.py" not in text


def test_readme_documents_dataset_versioning():
    text = Path("README.md").read_text().lower()
    assert "frozen" in text
    assert "v1" in text and "v2" in text
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m pytest tests/bench/test_docs.py -v`
Expected: FAIL on the reversed-claim and complexity-count assertions.

- [ ] **Step 3: Fix `README.md`**

Replace line 116 (`The composition follows the standard mathematical convention: ...`) with:

```markdown
## Composition Convention

For an input sequence $[p_1, p_2, \ldots, p_n]$ the target is

$$\text{result} = p_1 \circ p_2 \circ \cdots \circ p_n, \qquad \text{result}(x) = p_1(p_2(\ldots p_n(x)\ldots))$$

**The last element listed acts on the point first.** Permutations are stored in
one-line notation, so `p[i]` is the image of `i`, and the composition is

```python
result = np.arange(degree)
for p in perms:
    result = result[p]
```

### Worked example

In $S_3$, take $a = [1,2,0] = (0\,1\,2)$ and $b = [1,0,2] = (0\,1)$:

| sequence | result | cycle notation |
|---|---|---|
| `[a, b]` | `[2, 1, 0]` | $(0\,2)$ |
| `[b, a]` | `[0, 2, 1]` | $(1\,2)$ |

The two differ, so this example distinguishes the convention from its reverse.
Checking the first: $b(0) = 1$, then $a(1) = 2$, so $\text{result}(0) = 2$ —
matching `[2,1,0][0] = 2`. The element listed last, $b$, acted first.
```

Then replace `58` with `72` and `36` with `22` at lines 14, 25, 128 and 139 (the headings `**TC⁰ (Solvable) - 58 Groups:**`, `**NC¹ (Non-Solvable) - 36 Groups:**`, `**TC⁰ Groups (58 total):**`, `**NC¹ Groups (36 total):**`). Add this note under the first of them:

```markdown
> The split is 72 solvable / 22 non-solvable. Earlier revisions of this file
> said 58/36, which contradicted the enumerated lists below.
```

Finally, update the Quick Start and Project Structure sections to describe the
new CLI instead of `generate_all.py`:

````markdown
### Generate a benchmark sweep

```bash
gdg groups --cohorts                      # degree-matched TC0/NC1 cohorts
gdg generate --group s5 --lengths 4,8,16,32,64 --n 200 --seed 0 --out tasks.jsonl
gdg verify tasks.jsonl                    # recompute every target
gdg export-hf --group s5 --out data/s5    # corpus dump layout
```

Generation is deterministic given `--seed`, needs no network, and does not
depend on generation order.
````

- [ ] **Step 4: Fix `docs/HF_README.md`**

At line 712, replace `- Permutation composition follows right-to-left convention (standard in mathematics)` with:

```markdown
- Permutation composition is defined below; the last element listed acts on the point first
```

Replace the `### Composition Convention` section (lines 719-722) with:

```markdown
### Composition Convention
For an input sequence [p₁, p₂, p₃] the target is:
- Mathematical notation: p₁ ∘ p₂ ∘ p₃
- Operational reading: result(x) = p₁(p₂(p₃(x))), so **the last element listed acts on the point first**
- In one-line notation, accumulate left to right: `result = result[p]` for each p in order

Worked example in S₃ with a = [1,2,0] = (0 1 2) and b = [1,0,2] = (0 1):
- compose([a, b]) = [2,1,0] = (0 2)
- compose([b, a]) = [0,2,1] = (1 2)

These differ, so the example distinguishes this convention from its reverse.
```

Apply the same 58 to 72 and 36 to 22 corrections wherever the class counts appear.

- [ ] **Step 5: Fix `docs/ARCHITECTURE.md`**

Update the Project Structure tree and Key Components sections to match reality: `gdg/bench/` exists, `generate_all.py` and `base_generator.py` do not, and generators conform to the `GroupGenerator` Protocol structurally rather than by inheritance. Remove the references to `get_elements()`, `compose()` and `test_generate.py`, none of which exist.

- [ ] **Step 6: Document dataset versioning in `README.md`**

Spec section 11 requires that "which split" be answerable. Add this section after the Composition Convention:

```markdown
## Dataset versions

**v1 — frozen as published.** The 94 groups on the Hub, 100 000 train / 20 000
test rows each. Immutable and citable. It is *not* bit-reproducible from source:
generation used a global RNG seed, so output depended on which groups were
generated first in the same process. Cite it by Hub revision, not by rerunning
the generator.

**v2 — generated on demand.** Everything `gdg generate` and `gdg export-hf`
produce. Reproducible per item from `(group, length, index, seed)`, independent
of generation order and of global numpy state. The task-file `schema` field
versions the format separately from the dataset.

Targets are unchanged between v1 and v2 for 90 of the 94 groups; only the
sampling scheme differs.

### Known defect in v1: four PSL groups

`psl2_4`, `psl2_8`, `psl2_9` and `psl3_4` do **not** contain the group their name
claims. Their generator used elementary matrices with prime-field coefficients,
which over $\mathbb{F}_{p^n}$ with $n > 1$ generate only a proper subgroup:

| group | should be | v1 actually contains |
|---|---|---|
| `psl2_4` | PSL(2,4), order 60 | a solvable group of order 10 |
| `psl2_8` | PSL(2,8), order 504 | a solvable group of order 18 |
| `psl2_9` | PSL(2,9), order 360 | $A_5$, order 60 |
| `psl3_4` | PSL(3,4), order 20160 | PSL(2,7), order 168 |

Two of these are **solvable groups filed under NC¹**, and `psl2_4` acts on 5
points, so it lands in the degree-5 cohort alongside $S_5$ and $A_5$. Any
TC⁰-versus-NC¹ result computed over the v1 NC¹ set is contaminated. `psl2_9` and
`psl3_4` duplicate `a5` and `psl2_7`.

Groups with prime $q$ were never affected and remain valid. If you have used
these four, exclude them and re-run; v2 builds them correctly.
```

- [ ] **Step 7: Run tests**

Run: `.venv/bin/python -m pytest tests/bench/test_docs.py -v`
Expected: PASS

- [ ] **Step 8: Commit**

```bash
git add README.md docs/HF_README.md docs/ARCHITECTURE.md tests/bench/test_docs.py
git commit -m "docs: correct the composition convention and complexity counts

The stated order was backwards in both its formula and its operational
gloss. Verified against the published data: the code order matches
300/300 for s5, a5 and m11 while the documented order matches 3, 6 and 0.

Also corrects the TC0/NC1 split from 58/36 to 72/22, which is what the
enumerated lists and the code have always said.

Adds a test so neither claim can regress."
```

---

### Task 17: Retire the legacy entry point and repair the legacy tests

**Files:**
- Delete: `gdg/generate_all.py`
- Modify: `tests/test_base_individual.py`, `tests/test_data_correctness.py`
- Modify: `pyproject.toml`

**Interfaces:**
- Consumes: everything prior
- Produces: no new public API

**Context.** This task is smaller than originally planned. Task 2 already converted all ten generators to the `GroupGenerator` Protocol, which removed `get_valid_parameters` and `main()` from each of them and repaired `tests/generators/*`. What remains here is the legacy entry point and the two top-level test files.

`get_valid_parameters()` was measured to diverge from what was published — cyclic offered 13 degrees where 29 exist, and it listed `m22`/`m23`/`m24` and `f42`/`f55`/`f56`, which were never generated. The registry supersedes it.

Two measured facts that narrow the work:

- Deleting `generate_dataset` did **not** break test collection. Every reference sits inside a function body, so the suite still collects cleanly. Do not go looking for import errors.
- Inside `tests/`, the only file that touched removed API was `tests/generators/test_mathieu.py`, and Task 2 already fixed it. `tests/test_hf_streaming.py` references none of it and needs no change.

- [ ] **Step 1: Delete the legacy entry point**

`gdg/generate_all.py` is the last caller of the removed `generate_dataset`, and its `TC0_GROUPS`/`NC1_GROUPS` sets are superseded by `gdg/bench/registry.py`.

```bash
git rm gdg/generate_all.py
```

Confirm nothing still imports it:

Run: `grep -rn "generate_all" gdg/ tests/ scripts/ || echo "no references"`
Expected: `no references`.

- [ ] **Step 2: Delete the dead, incorrect helper in `tests/test_data_correctness.py`**

Remove `compose_permutations`, `permutation_to_id` and `verify_composition`. `verify_composition` was never called and implemented the reversed convention under a comment claiming the opposite. Do not port it — Task 14 already covers this ground correctly.

- [ ] **Step 3: Fix `tests/test_base_individual.py::test_composition_correctness`**

It currently calls `load_metadata()`, which returns `None` unless a local `./datasets` directory exists. That directory is gitignored and absent, so the test hits `continue` and passes without checking anything. Replace the whole method with:

```python
    @pytest.mark.network
    @pytest.mark.slow
    def test_composition_correctness(self):
        """Verify published targets recompute correctly.

        Previously this silently skipped whenever ./datasets was absent, which
        is always in a clean checkout, so it never checked anything.
        """
        import json

        import numpy as np
        from huggingface_hub import hf_hub_download

        from gdg.bench.compose import compose_sequence

        for degree in self.GROUP_CONFIG["degrees"][:2]:
            name = self.get_dataset_name(degree)
            meta_path = hf_hub_download(
                self.REPO_ID, f"data/{name}/metadata.json", repo_type="dataset"
            )
            with open(meta_path) as handle:
                metadata = json.load(handle)
            perms = {
                int(k): np.asarray(v, dtype=np.int64)
                for k, v in metadata["permutation_map"].items()
            }

            dataset = self.load_individual_dataset(degree)
            rng = random.Random(0)
            indices = rng.sample(range(len(dataset)), min(100, len(dataset)))

            errors = []
            for index in indices:
                sample = dataset[index]
                ids = [int(x) for x in sample["input_sequence"].split()]
                product = compose_sequence(
                    [perms[i] for i in ids], metadata["group_degree"]
                )
                if not np.array_equal(product, perms[int(sample["target"])]):
                    errors.append(f"row {index}")

            assert not errors, f"{name}: composition errors at {errors[:10]}"
```

Also replace the unseeded `random.sample(...)` at line 306 with `random.Random(0).sample(...)` so that test is reproducible too.

- [ ] **Step 4: Repair remaining imports**

Run `.venv/bin/python -m pytest tests/ --collect-only -q` and fix any collection error caused by this task's deletion.

Expect none. Task 2 already converted every generator and repaired `tests/generators/*`, and deleting `generate_all.py` removes a module nothing imports. This step exists to confirm that, not to do work. If a collection error does appear, fix it and note in your report which removal caused it.

- [ ] **Step 5: Clear the residual ruff debt in the files this task owns**

At the start of this plan the tree carried 64 ruff errors, all confined to four files: `gdg/generate_all.py` (13, deleted in Step 1), `tests/test_base_individual.py` (23), `tests/test_data_correctness.py` (25), and `tests/test_hf_streaming.py` (3). Steps 1-3 remove or rewrite the first three. Finish the job so Task 19's lint gate can pass:

Run: `.venv/bin/python -m ruff check gdg tests scripts`
Expected: clean. Fix whatever remains in `tests/test_hf_streaming.py` — the issues are legacy style (`typing.List`, unsorted imports, bare `except`), not logic. Do not change what any test asserts.

Run: `.venv/bin/python -m ruff format --check gdg tests scripts`
Expected: clean.

- [ ] **Step 6: Fix the two documentation files Task 16 could not reach**

Task 16 was scoped to `README.md`, `docs/HF_README.md` and `docs/ARCHITECTURE.md`. Two defects sit outside that allowlist and belong here, because this task is what makes them wrong.

**`docs/CONTRIBUTING.md` instructs contributors to write broken code.** It tells them to `from ..base_generator import BaseGroupGenerator` — deleted in Task 2 — and to register new groups in `gdg/generate_all.py`, which Step 1 of this task deletes. Following it today produces a generator that cannot import. Rewrite it for the current architecture: generators are plain classes conforming to the `GroupGenerator` Protocol in `gdg/bench/protocols.py`, take their parameters in a typed `__init__`, expose a nullary `generate_group()`, and are registered by adding a `GroupSpec` to `gdg/bench/registry.py` plus an entry in `gdg/bench/groups.py`'s `_GENERATORS` map. State that element ordering is a public contract and must never change for an already-published group.

**`docs/HF_README.md` still claims an "80/20 ratio".** Both numbers are wrong: every published `metadata.json` reports 100 000 train / 20 000 test. Task 16 left it because verifying needed network; it has since been confirmed from published metadata. Correct it.

Add both files to the doc list in `tests/bench/test_docs.py` so they are covered by the same checks.

- [ ] **Step 7: Remove the stale packaging exclusion**

In `pyproject.toml`, delete this block — those directories have not existed for several commits:

```toml
[tool.setuptools.packages.find]
exclude = ["a5_data", "s3_data", "s4_data", "s5_data"]
```

- [ ] **Step 8: Run the full suite**

Run: `lease run --cpus 8 --mem 16G --time 1h -- .venv/bin/python -m pytest tests/ -v -m "not network"`
Expected: PASS with no collection errors.

Then: `.venv/bin/python -m mypy gdg/bench gdg/cli.py && .venv/bin/python -m ruff check gdg tests && .venv/bin/python -m ruff format --check gdg tests`
Expected: clean.

- [ ] **Step 9: Commit**

```bash
git add -A
git commit -m "refactor!: retire the legacy generate_all entry point

Deletes generate_all.py, the last caller of the removed generate_dataset.
Its TC0_GROUPS/NC1_GROUPS sets are superseded by gdg/bench/registry.py,
and its get_valid_parameters-adjacent group lists diverged from what was
actually published.

Makes test_composition_correctness actually execute: it previously
skipped whenever ./datasets was absent, which is always in a clean
checkout, so it never verified anything. Removes the dead
verify_composition helper, which implemented the reversed composition
convention under a comment claiming otherwise."
```

---

### Task 18: HuggingFace handover pack

**Files:**
- Create: `scripts/hf_handover/README.md`, `scripts/hf_handover/dataset_card.md`, `scripts/hf_handover/dedupe_tc0_nc1.sh`, `scripts/hf_handover/delete_loading_script.sh`
- Test: `tests/bench/test_handover.py`

**Interfaces:**
- Consumes: nothing
- Produces: nothing importable

**Context:** Nothing in this task runs against the live repo. The user chose "prepare, don't push". Measured facts these artifacts encode: 1508 files, `data/` is the exact set-union of `TC0/` and `NC1/` with no overlap, and 16.99 GB of 33.99 GB is duplicated.

- [ ] **Step 1: Write the failing test**

Create `tests/bench/test_handover.py`:

```python
"""The handover pack must be present, documented, and never self-executing."""

import stat
from pathlib import Path

import pytest

PACK = Path("scripts/hf_handover")
SCRIPTS = ["dedupe_tc0_nc1.sh", "delete_loading_script.sh"]


def test_pack_exists_with_all_artifacts():
    for name in ["README.md", "dataset_card.md", *SCRIPTS]:
        assert (PACK / name).exists(), name


@pytest.mark.parametrize("name", SCRIPTS)
def test_scripts_require_explicit_confirmation(name):
    text = (PACK / name).read_text()
    assert "set -euo pipefail" in text
    assert "--confirm" in text, "must refuse to run without an explicit flag"
    assert "--dry-run" in text or "dry_run" in text


@pytest.mark.parametrize("name", SCRIPTS)
def test_scripts_are_executable(name):
    assert (PACK / name).stat().st_mode & stat.S_IXUSR


def test_card_states_the_correct_convention():
    text = (PACK / "dataset_card.md").read_text()
    assert "last element listed acts on the point first" in text.lower()
    assert "p₃ ∘ p₂ ∘ p₁" not in text
    assert "right-to-left convention" not in text


def test_card_documents_permutation_map_access():
    text = (PACK / "dataset_card.md").read_text()
    assert "hf_hub_download" in text
    assert "metadata.json" in text


def test_card_uses_the_correct_class_counts():
    text = (PACK / "dataset_card.md").read_text()
    assert "72" in text and "22" in text


def test_readme_warns_about_the_documented_data_dir_pattern():
    text = (PACK / "README.md").read_text()
    assert "TC0" in text
    assert "data_dir" in text
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m pytest tests/bench/test_handover.py -v`
Expected: FAIL — the directory does not exist.

- [ ] **Step 3: Write `scripts/hf_handover/README.md`**

```markdown
# HuggingFace handover pack

Prepared changes for `BeeGass/Group-Theory-Collection`. **Nothing here has been
run.** Each script refuses to act without `--confirm`.

Measured against the live repo on 2026-08-07:

| Fact | Value |
|---|---|
| Total files | 1508 |
| `data/` | 752 files, 16.99 GB |
| `TC0/` + `NC1/` | 576 + 176 files, 16.99 GB |
| Relationship | `data/` is the exact set-union; `TC0 ∩ NC1` is empty |
| Repo total | 33.99 GB |

## Order of operations

1. **`dataset_card.md`** — replace the repo's `README.md`. Fixes the composition
   order, which is currently stated backwards at lines 1928 and 1936-1939 of the
   live card, corrects the TC0/NC1 counts from 58/36 to 72/22, and adds a section
   showing how to reach `permutation_map`. Do this first: it is purely
   corrective and breaks nothing.

   ```bash
   hf upload BeeGass/Group-Theory-Collection \
       scripts/hf_handover/dataset_card.md README.md --repo-type dataset
   ```

2. **`delete_loading_script.sh`** — removes `permutation-groups.py`. It is dead:
   it points at a different repository (`BeeGass/permutation-groups`), never
   exposes `permutation_map`, and `datasets` 5.0.1 loads the dataset through the
   card's `configs:` block without it.

3. **`dedupe_tc0_nc1.sh`** — removes the `TC0/` and `NC1/` trees, reclaiming
   16.99 GB.

   **Breaking change.** `load_dataset(..., data_dir="TC0/c10")` is documented at
   `README.md:102` of the generator repo and in the dataset card. Anyone
   following that will break. Give notice before running this, and keep the
   `complexity_class` field now written into `metadata.json` as the replacement
   route for filtering by class.

## Undo

Card and loading script: re-upload from git history. The `TC0/`/`NC1/` deletion
is recoverable from the repo's commit history on the Hub, but only until it is
garbage-collected — treat it as one-way.
```

- [ ] **Step 4: Write `scripts/hf_handover/dedupe_tc0_nc1.sh`**

```bash
#!/usr/bin/env bash
# Delete the duplicated TC0/ and NC1/ trees from the published dataset.
#
# data/ was measured to be the exact set-union of TC0/ and NC1/ with no
# overlap, so this removes 16.99 GB of 33.99 GB without losing any data.
#
# BREAKING: load_dataset(..., data_dir="TC0/c10") stops working. Give notice.
set -euo pipefail

REPO="BeeGass/Group-Theory-Collection"
CONFIRM=0

for arg in "$@"; do
  case "$arg" in
    --confirm) CONFIRM=1 ;;
    --dry-run) CONFIRM=0 ;;
    *) echo "unknown argument: $arg" >&2; exit 2 ;;
  esac
done

if [[ "$CONFIRM" -ne 1 ]]; then
  cat <<'EOF'
DRY RUN. This would delete, from BeeGass/Group-Theory-Collection:

  TC0/   576 files
  NC1/   176 files
  -----------------
  752 files, 16.99 GB

data/ holds an identical copy of every one of those paths.

Re-run with --confirm to proceed.
EOF
  exit 0
fi

echo "Deleting TC0/ and NC1/ from ${REPO}..."
hf repo delete-files "$REPO" "TC0/*" --repo-type dataset
hf repo delete-files "$REPO" "NC1/*" --repo-type dataset
echo "Done. Verify with: hf repo files ${REPO} --repo-type dataset | wc -l"
echo "Expect 756 files remaining (752 under data/, plus 4 at the root)."
```

Then: `chmod +x scripts/hf_handover/dedupe_tc0_nc1.sh`

- [ ] **Step 5: Write `scripts/hf_handover/delete_loading_script.sh`**

```bash
#!/usr/bin/env bash
# Delete the dead loading script from the published dataset.
#
# permutation-groups.py points at a different repository
# (BeeGass/permutation-groups), never exposes permutation_map, and is ignored
# because the card defines configs:. Verified: datasets 5.0.1 loads the dataset
# without it.
set -euo pipefail

REPO="BeeGass/Group-Theory-Collection"
CONFIRM=0

for arg in "$@"; do
  case "$arg" in
    --confirm) CONFIRM=1 ;;
    --dry-run) CONFIRM=0 ;;
    *) echo "unknown argument: $arg" >&2; exit 2 ;;
  esac
done

if [[ "$CONFIRM" -ne 1 ]]; then
  echo "DRY RUN. Would delete permutation-groups.py from ${REPO}."
  echo "Re-run with --confirm to proceed."
  exit 0
fi

hf repo delete-files "$REPO" "permutation-groups.py" --repo-type dataset
echo "Deleted permutation-groups.py from ${REPO}."
```

Then: `chmod +x scripts/hf_handover/delete_loading_script.sh`

- [ ] **Step 6: Write `scripts/hf_handover/dataset_card.md`**

Start from the live card (`hf download BeeGass/Group-Theory-Collection README.md --repo-type dataset`), keep its YAML front matter and all 94 `config_name` entries unchanged, and make exactly these edits:

1. Replace the line `- Permutation composition follows right-to-left convention (standard in mathematics)` with `- Permutation composition is defined below; the last element listed acts on the point first`.

2. Replace the `### Composition Convention` section with:

````markdown
### Composition Convention

For an input sequence [p₁, p₂, p₃] the target is:

- **Mathematical notation:** p₁ ∘ p₂ ∘ p₃
- **Operational reading:** result(x) = p₁(p₂(p₃(x))) — **the last element listed acts on the point first**

Permutations are stored in one-line notation, so `p[i]` is the image of `i`:

```python
result = np.arange(degree)
for i in input_sequence.split():
    result = result[permutation_map[i]]
```

**Worked example** in S₃ with a = [1,2,0] = (0 1 2) and b = [1,0,2] = (0 1):

| sequence | result | cycle notation |
|---|---|---|
| `[a, b]` | `[2,1,0]` | (0 2) |
| `[b, a]` | `[0,2,1]` | (1 2) |

These differ, so the example distinguishes this convention from its reverse.
Checking the first: b(0) = 1, then a(1) = 2, giving result(0) = 2.

> **Correction.** Revisions of this card before 2026-08-07 stated the reverse
> ("p₃ ∘ p₂ ∘ p₁", "First apply p₁"). That was wrong in both its formula and its
> operational gloss. The data was always correct and is unchanged; only this
> description was wrong. Recomputing 300 test rows per group confirms the
> convention above matches 300/300 for s5, a5 and m11, while the old wording
> matched 3, 6 and 0 respectively.
````

3. Insert this section immediately after the dataset structure section:

````markdown
## Decoding element indices

`input_sequence` and `target` are indices into the group's permutation table.
`load_dataset` does not carry that table, so fetch it alongside the split:

```python
import json
from datasets import load_dataset
from huggingface_hub import hf_hub_download
import numpy as np

GROUP = "s5"
ds = load_dataset("BeeGass/Group-Theory-Collection", name=GROUP, split="test")

meta_path = hf_hub_download(
    "BeeGass/Group-Theory-Collection",
    f"data/{GROUP}/metadata.json",
    repo_type="dataset",
)
meta = json.load(open(meta_path))
perms = {int(k): np.array(v) for k, v in meta["permutation_map"].items()}

row = ds[0]
result = np.arange(meta["group_degree"])
for i in row["input_sequence"].split():
    result = result[perms[int(i)]]
assert np.array_equal(result, perms[int(row["target"])])
```

Every group directory has a `metadata.json` carrying `permutation_map`,
`group_order`, `group_degree`, and the group parameters.
````

4. Change the class counts from 58/36 to **72/22** everywhere they appear, and add:

```markdown
> **Correction.** Earlier revisions said 58 solvable / 36 non-solvable. The
> correct split is 72 / 22, which is what the enumerated lists below have always
> shown.
```

5. Add an erratum section for the four defective PSL groups. This is the most consequential correction on the card, because two of them are solvable groups filed under NC¹ and one sits in the degree-5 cohort:

````markdown
## Erratum: four PSL configs are defective in this revision

`psl2_4`, `psl2_8`, `psl2_9` and `psl3_4` do not contain the group their name
claims. The generator used elementary matrices with prime-field coefficients,
which over GF(p^n) with n > 1 generate only a proper subgroup.

| config | should be | actually contains |
|---|---|---|
| `psl2_4` | PSL(2,4), order 60 | a **solvable** group of order 10 |
| `psl2_8` | PSL(2,8), order 504 | a **solvable** group of order 18 |
| `psl2_9` | PSL(2,9), order 360 | A5, order 60 |
| `psl3_4` | PSL(3,4), order 20160 | PSL(2,7), order 168 |

**If you are using this dataset for a TC0-versus-NC1 comparison, exclude these
four.** Two are solvable groups labelled non-solvable, and `psl2_4` acts on 5
points, so it falls in the degree-matched cohort against S5 and A5. The other
two duplicate `a5` and `psl2_7` and add no new information.

All PSL configs with prime q — `psl2_2`, `psl2_3`, `psl2_5`, `psl2_7`,
`psl2_11`, `psl3_2`, `psl3_3`, `psl3_5` — were never affected and are correct.
The remaining 86 groups are unaffected.
````

- [ ] **Step 7: Run tests**

Run: `.venv/bin/python -m pytest tests/bench/test_handover.py -v`
Expected: PASS

Then confirm the scripts genuinely refuse to act:

```bash
./scripts/hf_handover/dedupe_tc0_nc1.sh
./scripts/hf_handover/delete_loading_script.sh
```
Expected: both print DRY RUN and exit 0 without touching the network.

- [ ] **Step 8: Commit**

```bash
git add scripts/hf_handover tests/bench/test_handover.py
git commit -m "chore(hf): add prepared HuggingFace handover pack

Corrected dataset card, dedupe script for the 16.99 GB TC0/NC1
duplication, and removal of the dead loading script. Nothing runs
without --confirm; nothing has been executed against the live repo.

The card gains a section showing how to reach permutation_map, which
load_dataset does not expose. That gap led a downstream user to conclude
the mapping was missing and drop every non-abelian group."
```

---

### Task 19: Final verification

**Files:** none

- [ ] **Step 1: Make the network marker honest, then run a genuine offline suite**

The selector that excludes network tests is **not** an offline run and never has
been. Measured: it retains **451 of 461** Hub-downloading tests, and
`tests/generators/test_klein.py::test_klein_abelian_property` fails offline with
`ConnectionError: Couldn't reach 'BeeGass/Group-Theory-Collection'`. That is why
the supposedly-offline suite takes eight minutes. The unmarked files are
`tests/test_data_correctness.py`, `tests/test_hf_streaming.py`,
`tests/bench/test_handover.py`, and every file under `tests/generators/`.

Fix it before relying on it. Add to each unmarked file that downloads from the
Hub, placed after the imports:

```python
pytestmark = pytest.mark.network
```

Where a file already sets `pytestmark`, extend it to a list rather than replacing
it. Do not add the marker to files that genuinely run offline - check by running
each file with `HF_HUB_OFFLINE=1` rather than assuming.

Then verify the gate actually gates, with the Hub unreachable:

Run: `HF_HUB_OFFLINE=1 .venv/bin/python -m pytest tests/ -q -k "not slow"` using
the marker expression that excludes both network and slow tests.
Expected: PASS, with no `ConnectionError` anywhere, and a runtime measured in
seconds rather than minutes.

Record in your report the before and after counts of tests selected by the
not-network expression, so the change is auditable.

- [ ] **Step 2: Close the remaining hole in the version single-source guard**

The version skew this step originally described is **already fixed**, and fixed
more strongly than planned: `gdg/__init__.py` now derives `__version__` from
`importlib.metadata` rather than carrying a literal, so `pyproject.toml` is the
only source. Three tests guard it, and the mutation table justifies each — a
reintroduced literal that happens to *match* the current release is caught only
by an AST check asserting no literal exists at all.

One hole remains, found in review. That AST check parses only `gdg/__init__.py`.
`gdg/bench/generate.py`'s `_version()` carries its own duplicated `try/except`
and `"0.0.0+unknown"` fallback, so a literal reintroduced **there** that matches
the release would go uncaught; only a drifted one is detected.

Extend the AST check to cover `gdg/bench/generate.py` as well, or better, remove
the duplication by having `_version()` import `__version__` from `gdg` rather
than re-deriving it. Prefer the second: it restores the single-source property
instead of adding a second guard over a second copy.

Verify by mutation that reintroducing a matching literal in **either** file now
fails, using `PYTHONDONTWRITEBYTECODE=1` with `__pycache__` purged.

- [ ] **Step 3: Close the structure-tree hole in both directions**

`tests/bench/test_docs.py` checks that every path *listed* in a project-structure
tree exists on disk. It does not check the reverse, so a module missing from a
tree is invisible. Measured today: `README.md`'s tree omits `gdg/cli.py`, and
**both** trees omit `gdg/bench/generate.py` and `gdg/bench/verify.py`.

Add the missing entries to both trees, then add the reverse assertion: every
`gdg/**/*.py` module that is not `__init__.py` or private must appear in each
tree. Confirm by mutation that deleting a line from a tree now fails.

- [ ] **Step 4: Run the network and slow suites**

Run: `lease run --cpus 8 --mem 32G --time 2h -- .venv/bin/python -m pytest tests/ -v -m "network or slow"`
Expected: PASS. Confirm `test_published_targets_match_our_convention` reports 300/300 for `s5`, `a5` and `m11`.

- [ ] **Step 5: Typecheck and lint**

Run: `.venv/bin/python -m mypy gdg/bench gdg/cli.py && .venv/bin/python -m ruff check gdg tests scripts && .venv/bin/python -m ruff format --check gdg tests scripts`
Expected: clean.

Task 17 is what makes this achievable: at the start of this plan the tree carried 64 ruff errors across four legacy files, and Task 17 deletes or rewrites all four. If errors remain here, name the files and counts in your report rather than reaching for `--fix` on code this plan did not otherwise touch.

Then run `ty`, which is the only checker covering `gdg/generators/` and `tests/` (see Global Constraints on the coverage split):

Run: `ty check gdg/bench gdg/generators tests/bench`
Expected: `All checks passed!`

This is the enforced contract, and it matters because several static guarantees rest on `ty` alone — notably the `list[GroupGenerator]` annotation in `tests/bench/test_protocols.py`, which is what actually pins Protocol conformance. There is no CI or pre-commit hook in this repo, so this step is the only gate that enforces them.

Then run the unscoped check for information, and **report the count rather than gating on it**:

Run: `ty check gdg tests`
Expected: a non-zero diagnostic count, concentrated in the legacy test files.

Do not attempt to drive this to zero — it is out of scope for this plan and the residual sits in files whose logic the Global Constraints protect. Record the count and the per-file breakdown in your report so the final whole-branch review can triage it. Be explicit in the report that "`ty` is clean" is only true of the scoped invocation above; the bare command is misleading and has already caused one false impression during this plan.

Also confirm a bare `mypy` works now that every path in `files` exists:

Run: `.venv/bin/python -m mypy`
Expected: clean.

And run the doctests, which the default `addopts` does not collect:

Run: `.venv/bin/python -m pytest --doctest-modules gdg/bench -q`
Expected: PASS. `gdg/bench/compose.py` carries the worked example as a doctest; this is the only run that exercises it.

- [ ] **Step 6: End-to-end smoke test**

```bash
.venv/bin/gdg groups --class nc1
.venv/bin/gdg groups --cohorts
.venv/bin/gdg generate --group degree5 --lengths 4,8,16,32 --n 20 --seed 0 --out /tmp/gdg_cohort
.venv/bin/gdg verify /tmp/gdg_cohort/s5.jsonl --against-registry
.venv/bin/gdg generate --group a5 --lengths 8 --n 5 --renderer inline --out /tmp/gdg_inline.jsonl
.venv/bin/gdg verify /tmp/gdg_inline.jsonl
```
Expected: the cohort selector produces one file per degree-5 group; both verifications report zero failures.

- [ ] **Step 7: Confirm determinism across processes**

```bash
.venv/bin/gdg generate --group s5 --lengths 4,8 --n 50 --seed 11 --out /tmp/a.jsonl
.venv/bin/gdg generate --group s5 --lengths 4,8 --n 50 --seed 11 --out /tmp/b.jsonl
diff /tmp/a.jsonl /tmp/b.jsonl && echo "IDENTICAL"
```
Expected: `IDENTICAL`. This is the property the old pipeline lacked.

- [ ] **Step 8: Commit any formatting fixes and open the PR**

```bash
git add -A && git commit -m "style: apply formatting and lint fixes" || echo "nothing to commit"
git push -u origin feat/generatable-benchmark
gh pr create --fill
```

---

## Deferred to later phases

Not in this plan; each needs its own spec:

- `gdg eval` for train-from-scratch consumers.
- `gdg eval` for prompted LLMs, including inference adapters and tokenizer-aware
  width instrumentation on top of the `prompt_chars` recorded here.
- `gdg report`: accuracy vs length split by complexity class, and an effective
  composition depth threshold analogous to RULER's effective context length.
- Generating and uploading a v2 corpus.
- Executing the handover pack.
