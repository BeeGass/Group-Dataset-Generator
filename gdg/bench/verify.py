"""Verification shipped with the benchmark.

Scoring is defined here rather than reimplemented, and subtly varied, by each
consumer. :func:`verify_file` uses only the task file's own manifest, so it
proves the self-describing guarantee rather than assuming it: it never
reconstructs the group, consults the registry, or touches the network.

:mod:`gdg.bench.task` validates only the *shape* of a file - it turns JSON
syntax errors and type confusion into :class:`~gdg.bench.errors.TaskFileError`
and stops there. Checking that a file's contents make sense *together* belongs
here, because a file whose manifest contradicts its records would otherwise be
reported as passing for tasks that were never really checked. Two families of
check cover that, and both are reported as failures rather than raised:

Manifest versus records
    Every record's ``length`` is declared in ``manifest.lengths``,
    ``len(record.input)`` equals ``record.length``, and each declared length is
    backed by exactly ``n`` records.

Semantic fields
    ``order`` and ``degree`` are positive integers, every value in ``elements``
    is a permutation of exactly ``range(degree)``, every key in ``elements``
    denotes an element of a group of that ``order``, and every index a record
    references is present in ``elements``.

Answer coherence
    Every record's ``answer``, parsed by the manifest's own renderer against
    the manifest's own elements, names exactly ``record.target``. The answer
    string is what a scored run compares model output against, so an answer
    naming the wrong element corrupts scores even when every target is right.
    This check was previously unowned; it lives here because scoring is
    defined here.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TypeGuard, cast

import numpy as np

from gdg.bench.compose import compose_sequence
from gdg.bench.errors import RendererError, TaskFileError
from gdg.bench.groups import build_elements, table_sha256
from gdg.bench.registry import GroupSpec
from gdg.bench.registry import get as get_spec
from gdg.bench.render import Renderer, get_renderer
from gdg.bench.task import Manifest, Task, read_tasks, read_tasks_text

__all__ = ["VerifyReport", "verify_against_registry", "verify_file"]

_MAX_REPORTED_FAILURES = 10


@dataclass(frozen=True)
class VerifyReport:
    """Outcome of verifying a task file.

    ``checked`` counts task records examined, and ``passed`` counts those that
    survived every check. ``failed`` counts *failures*, which includes file-level
    ones - a contradictory manifest is a failure that belongs to no single
    record - so ``passed + failed`` can exceed ``checked``. Only the first
    :data:`_MAX_REPORTED_FAILURES` messages are retained; ``failed`` is the
    complete count.
    """

    checked: int
    passed: int
    failed: int
    failures: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        """True when every checked task recomputed correctly.

        A file with no task records is not ``ok``: there is nothing to have
        verified, and reporting success would be indistinguishable from having
        verified real content.
        """
        return self.failed == 0 and self.checked > 0


class _FailureLog:
    """Counts every failure while retaining only the first few messages.

    A file corrupted in one place tends to fail thousands of records; printing
    all of them buries the diagnosis, and dropping the count hides the scale.
    """

    def __init__(self) -> None:
        self.count = 0
        self.messages: list[str] = []

    def add(self, message: str) -> None:
        """Record one failure.

        Args:
            message: Human-readable description, retained only while under the
                reporting cap.
        """
        self.count += 1
        if len(self.messages) < _MAX_REPORTED_FAILURES:
            self.messages.append(message)

    def extend(self, messages: Iterable[str]) -> None:
        """Record several failures.

        Args:
            messages: Descriptions, each counted as its own failure.
        """
        for message in messages:
            self.add(message)


def _is_int(value: object) -> TypeGuard[int]:
    """True for a plain integer.

    The manifest and task dataclasses annotate these fields as ``int``, but the
    values come straight out of JSON and need not be integers at all, so every
    check here takes ``object`` and narrows. JSON ``true`` decodes to a Python
    ``bool``, which is an ``int`` subclass and would otherwise pass as 1.

    Args:
        value: Value decoded from the task file.

    Returns:
        Whether the value is an integer and not a boolean.
    """
    return isinstance(value, int) and not isinstance(value, bool)


def _is_non_negative_int(value: object) -> TypeGuard[int]:
    """True for a plain integer that is zero or greater.

    Args:
        value: Value decoded from the task file.

    Returns:
        Whether the value is a non-negative integer.
    """
    return _is_int(value) and value >= 0


def _is_positive_int(value: object) -> TypeGuard[int]:
    """True for a plain integer greater than zero.

    Args:
        value: Value decoded from the task file.

    Returns:
        Whether the value is a positive integer.
    """
    return _is_int(value) and value > 0


def _check_elements(manifest: Manifest) -> list[str]:
    """Check that every manifest element denotes a permutation of the group.

    A value that is not a permutation of exactly ``range(degree)`` - wrong
    length, a repeated point, or a point outside the range - cannot be an
    element of a permutation group of that degree, and composing with it would
    produce a plausible-looking wrong answer rather than an error.

    Args:
        manifest: Manifest whose ``degree`` has already been validated.

    Returns:
        One message per malformed element, ordered by index.
    """
    problems: list[str] = []
    points = set(range(manifest.degree))
    for index, perm in sorted(manifest.elements.items()):
        # Guarded first: a non-integer point makes both len() comparisons below
        # meaningless, and an unhashable one would make set() raise.
        if not all(_is_int(point) for point in perm):
            problems.append(
                f"manifest: element {index} = {list(perm)} contains a non-integer point"
            )
        elif len(perm) != manifest.degree or set(perm) != points:
            problems.append(
                f"manifest: element {index} = {list(perm)} is not a permutation of "
                f"range({manifest.degree})"
            )
    return problems


def _check_manifest(manifest: Manifest) -> tuple[list[str], bool]:
    """Check the manifest's own fields for internal sense.

    Args:
        manifest: Manifest read from the file.

    Returns:
        The problems found, and whether ``elements`` can be trusted to recompute
        targets. Those are separate answers: a bad ``order`` makes the file
        wrong without making its permutations unusable.
    """
    problems: list[str] = []

    degree_ok = _is_positive_int(manifest.degree)
    if not degree_ok:
        problems.append(f"manifest: degree {manifest.degree!r} is not a positive integer")

    order_ok = _is_positive_int(manifest.order)
    if not order_ok:
        problems.append(f"manifest: order {manifest.order!r} is not a positive integer")

    if not _is_non_negative_int(manifest.n):
        problems.append(f"manifest: n {manifest.n!r} is not a non-negative integer")

    undeclarable = [length for length in manifest.lengths if not _is_non_negative_int(length)]
    if undeclarable:
        problems.append(
            f"manifest: lengths {list(manifest.lengths)} contains {undeclarable}, which "
            f"are not non-negative integers"
        )

    element_problems = _check_elements(manifest) if degree_ok else []
    problems += element_problems

    if order_ok:
        # An index outside range(order) cannot name an element of this group, so
        # the manifest is describing something the group does not contain.
        outside = [index for index in sorted(manifest.elements) if not 0 <= index < manifest.order]
        if outside:
            problems.append(
                f"manifest: element indices {outside} are outside range({manifest.order})"
            )

    return problems, degree_ok and not element_problems


def _referenced_indices(task: Task) -> tuple[object, ...]:
    """List every element index a record refers to.

    Args:
        task: Record read from the file.

    Returns:
        The input factors followed by the target. Typed as ``object`` because
        the values come from JSON and need not be integers at all.
    """
    return (*task.input, task.target)


def _missing_elements(task: Task, manifest: Manifest) -> list[object]:
    """Find the indices a record references that the manifest does not carry.

    Args:
        task: Record read from the file.
        manifest: Manifest read from the same file.

    Returns:
        The offending values in first-reference order, de-duplicated. Values
        that are not integers are included: they cannot name an element either.
    """
    missing: list[object] = []
    for value in _referenced_indices(task):
        # Short-circuits before the lookup, because `in` on a dict hashes its
        # argument and a JSON array would raise TypeError.
        if (not _is_int(value) or value not in manifest.elements) and value not in missing:
            missing.append(value)
    return missing


@dataclass(frozen=True)
class _ManifestSpec:
    """The slice of a GroupSpec that renderers read while parsing answers.

    Built from the manifest alone, so the answer check keeps verify_file's
    self-describing guarantee: parse_answer implementations consult only
    ``degree`` (cycle, inline), ``order`` (index) and ``name``, and every one
    of those is a validated manifest field. Passed to renderers through
    ``cast`` because the Protocol names the concrete GroupSpec; constructing a
    real GroupSpec here would route ``order``/``degree`` through the registry
    table, which this module must never consult.
    """

    name: str
    degree: int
    order: int


def _check_task(
    task: Task,
    manifest: Manifest,
    elements_usable: bool,
    renderer: Renderer | None,
) -> list[str]:
    """Check one record against the manifest and recompute its target.

    Args:
        task: Record read from the file.
        manifest: Manifest read from the same file.
        elements_usable: Whether the manifest's permutations passed validation.
            When they did not, nothing in the file can be recomputed, and saying
            so is the whole point: a record must not be reported as passing a
            check that never ran.
        renderer: The manifest's renderer, when it resolved and the manifest
            fields it reads are usable; ``None`` skips the answer check (the
            file-level failure for that is logged once by the caller).

    Returns:
        One message per problem. An empty list means the record verified.
    """
    problems: list[str] = []

    if task.length not in manifest.lengths:
        problems.append(
            f"{task.id}: length {task.length!r} is not declared in manifest lengths "
            f"{list(manifest.lengths)}"
        )
    if len(task.input) != task.length:
        problems.append(
            f"{task.id}: input has {len(task.input)} factor(s) but the record declares "
            f"length {task.length!r}"
        )

    missing = _missing_elements(task, manifest)
    if missing:
        problems.append(f"{task.id}: manifest is missing element(s) {missing}")
        return problems

    if not elements_usable:
        problems.append(f"{task.id}: not recomputed, the manifest's elements are malformed")
        return problems

    product = compose_sequence(
        [np.asarray(manifest.elements[i], dtype=np.int64) for i in task.input],
        manifest.degree,
    )
    if tuple(int(x) for x in product) != manifest.elements[task.target]:
        problems.append(
            f"{task.id}: recomputed {[int(x) for x in product]}, "
            f"file claims target {task.target} = {list(manifest.elements[task.target])}"
        )

    if renderer is not None:
        problems.extend(_check_answer(task, manifest, renderer))
    return problems


def _check_answer(task: Task, manifest: Manifest, renderer: Renderer) -> list[str]:
    """Check that the record's ``answer`` names its ``target``.

    The answer is what a scored run compares model output against, so an
    answer that parses to a different element - or to nothing - makes every
    score computed from the file wrong even when the targets are right. The
    round-trip uses the manifest's own renderer and elements only.

    Args:
        task: Record whose referenced elements are known present and valid.
        manifest: Manifest read from the same file.
        renderer: The manifest's renderer.

    Returns:
        One message per problem, empty when the answer names the target.
    """
    if not isinstance(task.answer, str):
        return [f"{task.id}: answer {task.answer!r} is not a string"]
    spec = cast("GroupSpec", _ManifestSpec(manifest.group, manifest.degree, manifest.order))
    parsed = renderer.parse_answer(task.answer, spec, manifest.elements)
    if parsed is None:
        return [f"{task.id}: answer {task.answer!r} does not parse to any element in the manifest"]
    if parsed != task.target:
        return [
            f"{task.id}: answer {task.answer!r} names element {parsed}, target is {task.target}"
        ]
    return []


def _check_record_counts(manifest: Manifest, seen: Sequence[object]) -> list[str]:
    """Check that each declared length is backed by exactly ``n`` records.

    ``n`` records are expected for each entry of ``lengths``, so a length
    declared twice calls for ``2 * n`` records. :func:`generate_tasks` no longer
    emits such a file - it rejects a repeated length outright, because the task
    ids would collide - but counting by multiplicity rather than by distinct
    value is still the right rule here: verification reads files it did not
    write, including ones from earlier versions of this package and from other
    producers, and a rule that only fits the current generator would reject them
    on a technicality rather than on their contents.

    Zero declared lengths is vacuously satisfied: an empty sweep is a readable
    file, and :attr:`VerifyReport.ok` already refuses to call it verified.

    Args:
        manifest: Manifest read from the file.
        seen: The ``length`` field of every record, in file order.

    Returns:
        One message per declared length whose record count is wrong.
    """
    if not _is_non_negative_int(manifest.n):
        return []  # already reported; the arithmetic below would be meaningless
    counted: Counter[int] = Counter(length for length in seen if _is_non_negative_int(length))
    declared: Counter[int] = Counter(
        length for length in manifest.lengths if _is_non_negative_int(length)
    )
    problems: list[str] = []
    for length, multiplicity in sorted(declared.items()):
        expected = manifest.n * multiplicity
        actual = counted[length]
        if actual != expected:
            problems.append(
                f"manifest: {expected} record(s) of length {length} expected "
                f"(n={manifest.n}, declared {multiplicity} time(s)), but the file has {actual}"
            )
    return problems


def _decoded(tasks: Iterator[Task], path: Path) -> Iterator[Task]:
    """Re-raise a decoding failure met while streaming as a task file error.

    Args:
        tasks: Task iterator from :func:`~gdg.bench.task.read_tasks`.
        path: Task file being read, used only for the message.

    Yields:
        Each task, unchanged.

    Raises:
        TaskFileError: If the file is not valid UTF-8.
    """
    try:
        yield from tasks
    except UnicodeDecodeError as exc:
        raise TaskFileError(f"{path}: is not valid UTF-8: {exc}") from exc


def _read_checked(path: Path) -> tuple[Manifest, Iterator[Task]]:
    """Read a task file, converting a decoding failure into a task file error.

    ``read_tasks`` documents :class:`~gdg.bench.errors.TaskFileError` for
    malformed files but lets a non-UTF-8 one escape as a raw
    ``UnicodeDecodeError``. Verification reads files it did not write, so that
    would surface as a crash rather than as the documented error.

    Args:
        path: Task file to read.

    Returns:
        The manifest and a lazy iterator over tasks.

    Raises:
        TaskFileError: If the file is empty, malformed, not valid UTF-8, or uses
            an unsupported schema.
    """
    try:
        manifest, tasks = read_tasks(path)
    except UnicodeDecodeError as exc:
        raise TaskFileError(f"{path}: is not valid UTF-8: {exc}") from exc
    return manifest, _decoded(tasks, path)


def verify_file(path: Path) -> VerifyReport:
    """Recompute every target using only the file's embedded elements.

    The group is never reconstructed and the registry is never consulted, so a
    passing report is evidence that the file describes itself. Contradictions
    between the manifest and the records, and semantically impossible field
    values, are reported as failures rather than raised - a report naming every
    problem is more useful than an exception naming the first.

    Args:
        path: Task file to verify.

    Returns:
        A report of how many tasks checked out.

    Raises:
        TaskFileError: If the file is malformed or uses an unsupported schema.
    """
    manifest, tasks = _read_checked(path)
    return _verify(manifest, tasks)


def _verify(manifest: Manifest, tasks: Iterable[Task]) -> VerifyReport:
    """Run every check against already-read file content.

    Args:
        manifest: Parsed manifest.
        tasks: Parsed task records.

    Returns:
        A report of how many tasks checked out.
    """
    manifest_problems, elements_usable = _check_manifest(manifest)

    log = _FailureLog()
    log.extend(manifest_problems)

    renderer = _resolve_renderer(manifest, elements_usable, log)

    checked = passed = 0
    seen_lengths: list[object] = []
    for task in tasks:
        checked += 1
        seen_lengths.append(task.length)
        problems = _check_task(task, manifest, elements_usable, renderer)
        if problems:
            log.extend(problems)
        else:
            passed += 1

    log.extend(_check_record_counts(manifest, seen_lengths))

    return VerifyReport(checked=checked, passed=passed, failed=log.count, failures=log.messages)


def _resolve_renderer(
    manifest: Manifest, elements_usable: bool, log: _FailureLog
) -> Renderer | None:
    """Resolve the manifest's renderer for the answer check, or explain why not.

    Args:
        manifest: Manifest read from the file.
        elements_usable: Whether the manifest's permutations passed validation.
        log: Failure log; an unresolvable renderer is one file-level failure.

    Returns:
        The renderer when answers can be checked, otherwise ``None``. Skipping
        silently is only correct when the reason is already reported: a
        malformed manifest has its own failures, while an unknown or malformed
        renderer name is logged here.
    """
    if not isinstance(manifest.renderer, str):
        log.add(f"manifest: renderer {manifest.renderer!r} is not a string; answers not checked")
        return None
    try:
        renderer = get_renderer(manifest.renderer)
    except RendererError as exc:
        log.add(f"manifest: {exc}; answers not checked")
        return None
    if not elements_usable or not _is_positive_int(manifest.order):
        # Already reported by _check_manifest; the answer check just cannot run.
        return None
    return renderer


def verify_against_registry(path: Path) -> VerifyReport:
    """Verify a file and confirm its elements match the current package.

    Catches a file generated by a different package version, or against a group
    whose element ordering has changed. This is the one entry point that does
    consult the registry, which is why it is separate from :func:`verify_file`.

    Two properties distinguish it from a plain :func:`verify_file`:

    The file is read exactly once.
        Hash check, element comparison and verification all run against one
        in-memory snapshot, so a concurrent writer cannot show one version to
        the hash check and another to the verifier (the TOCTOU the previous
        read-hash-then-reread structure allowed).

    Elements are compared, not just the claimed hash.
        ``manifest.table_sha256`` is the file's own claim about the table it
        was generated against; a relabelled file that kept the stale string
        would otherwise pass. Every element the manifest carries must equal
        the registry table's element at that index, which is what "matches the
        current package" actually means. The comparison is O(referenced
        elements), not O(group order): manifests carry only the indices their
        records mention.

    Args:
        path: Task file to verify.

    Returns:
        The same report :func:`verify_file` produces.

    Raises:
        TaskFileError: If the manifest's ``table_sha256`` or any carried
            element does not match the registry-built table, or the file is
            malformed.
        UnknownGroupError: If the manifest names a group this package does not
            define, so there is no table to compare against.
    """
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise TaskFileError(f"{path}: cannot read: {exc}") from exc
    except UnicodeDecodeError as exc:
        raise TaskFileError(f"{path}: is not valid UTF-8: {exc}") from exc
    manifest, tasks = read_tasks_text(text, path)

    table = build_elements(get_spec(manifest.group))
    expected = table_sha256(table)
    if expected != manifest.table_sha256:
        raise TaskFileError(
            f"{path}: table_sha256 mismatch for group {manifest.group!r}; "
            f"file has {str(manifest.table_sha256)[:12]}..., package builds "
            f"{expected[:12]}... The file was generated against a different "
            f"element ordering."
        )

    mismatched = [
        index
        for index, perm in manifest.elements.items()
        if not (
            _is_non_negative_int(index)
            and index < len(table)
            and tuple(perm) == tuple(int(x) for x in table[index])
        )
    ]
    if mismatched:
        shown = ", ".join(str(i) for i in sorted(mismatched, key=str)[:5])
        raise TaskFileError(
            f"{path}: element(s) {shown} do not match the registry table for "
            f"group {manifest.group!r}. The file's claimed table_sha256 is the "
            f"package's, but its element labels disagree with the package's "
            f"table, so its targets index a different labelling."
        )

    return _verify(manifest, tasks)
