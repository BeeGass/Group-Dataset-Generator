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

from gdg.bench import TASK_SCHEMA
from gdg.bench.errors import TaskFileError

__all__ = ["Manifest", "Task", "read_tasks", "read_tasks_text", "write_tasks"]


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
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise TaskFileError(f"{path}: manifest line is not valid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise TaskFileError(f"{path}: manifest is a JSON {type(data).__name__}, expected an object")
    schema = data.get("schema")
    if schema != TASK_SCHEMA:
        raise TaskFileError(f"{path}: unsupported schema {schema!r}, expected {TASK_SCHEMA!r}")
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
            elements={int(key): tuple(value) for key, value in data["elements"].items()},
        )
    except KeyError as exc:
        raise TaskFileError(f"{path}: manifest is missing field {exc}") from exc
    except (AttributeError, TypeError, ValueError) as exc:
        # Structurally valid JSON can still carry the wrong types: a scalar
        # where a list belongs, a non-numeric element key, a list where an
        # object belongs. Those are data errors from a file this process did
        # not write, so they become the documented TaskFileError. Deliberately
        # not `except Exception`, which would also swallow real defects.
        raise TaskFileError(f"{path}: manifest is malformed: {exc}") from exc


def _parse_task_line(line: str, number: int, source: Path) -> Task:
    """Parse one JSONL task record.

    Args:
        line: Raw line text, already known to be non-blank.
        number: 1-based line number, for error messages.
        source: File the line came from, for error messages.

    Returns:
        The parsed task.

    Raises:
        TaskFileError: If the line is not a well-formed task record.
    """
    try:
        data = json.loads(line)
        return Task(
            id=data["id"],
            length=data["length"],
            input=tuple(data["input"]),
            target=data["target"],
            prompt=data["prompt"],
            answer=data["answer"],
            prompt_chars=data["prompt_chars"],
        )
    # ValueError covers json.JSONDecodeError, which subclasses it. The
    # rest catch wrong types in structurally valid JSON, so a caller
    # that catches the documented TaskFileError needs nothing else.
    except (AttributeError, KeyError, TypeError, ValueError) as exc:
        raise TaskFileError(f"{source}: line {number} is malformed: {exc}") from exc


def _iter_tasks(path: Path) -> Iterator[Task]:
    with path.open(encoding="utf-8") as handle:
        handle.readline()  # manifest, already parsed
        for number, line in enumerate(handle, start=2):
            if not line.strip():
                continue
            yield _parse_task_line(line, number, path)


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


def read_tasks_text(text: str, source: Path) -> tuple[Manifest, list[Task]]:
    """Parse an already-read task file from one in-memory snapshot.

    :func:`read_tasks` streams from the path and therefore opens the file
    twice - once for the manifest and once, lazily, for the records. A caller
    that must reason about exactly one version of the file (the registry
    verifier, which hash-checks and then verifies) reads the bytes once and
    parses them here, so no concurrent writer can swap content between its
    checks.

    Args:
        text: Full decoded file contents.
        source: Where the text came from, for error messages.

    Returns:
        The manifest and the fully-materialised task list.

    Raises:
        TaskFileError: If the text is empty, malformed, or uses an unsupported
            schema.
    """
    lines = text.splitlines()
    if not lines or not lines[0].strip():
        raise TaskFileError(f"{source}: file is empty")
    manifest = _parse_manifest(lines[0], source)
    tasks = [
        _parse_task_line(line, number, source)
        for number, line in enumerate(lines[1:], start=2)
        if line.strip()
    ]
    return manifest, tasks
