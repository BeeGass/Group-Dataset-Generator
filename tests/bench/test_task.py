"""Tests for the JSONL task file format."""

import json

import pytest

from gdg.bench import TASK_SCHEMA
from gdg.bench.errors import TaskFileError
from gdg.bench.task import Manifest, Task, read_tasks, write_tasks


def _manifest(lengths: tuple[int, ...] = (3,)) -> Manifest:
    """Build a manifest describing exactly the records the caller writes.

    ``lengths`` is a parameter because a manifest that contradicts its own
    records is not a file anyone should copy: ``gdg.bench.verify`` requires every
    record's length to be declared here, and every declared length to be backed
    by exactly ``n`` records. Every caller writes one record per length, so ``n``
    stays 1 and the argument is just the lengths actually written.

    Args:
        lengths: Sequence lengths the file declares, one record each.

    Returns:
        A manifest for an S3 file whose element 0 is the identity and whose
        element 1 is the 3-cycle (0 1 2).
    """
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
        lengths=lengths,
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


def _make_task(
    task_id: str, factors: tuple[int, ...], target: int, prompt: str, answer: str
) -> Task:
    """Build a task, deriving the two fields that must agree with the others."""
    return Task(
        id=task_id,
        length=len(factors),
        input=factors,
        target=target,
        prompt=prompt,
        answer=answer,
        prompt_chars=len(prompt),
    )


def _distinct_tasks() -> list[Task]:
    """Four tasks differing in every field, so a misordered read cannot pass.

    Repeating one fixture would let a reader that drops, duplicates, or reorders
    records still compare equal. Each task here is also correct against
    ``_manifest()``, where element 0 is the identity and element 1 is the
    3-cycle (0 1 2), which has order 3 -- these are worked examples, not filler.

    The four lengths are distinct, so every prefix of this list is described by
    ``_manifest(lengths)`` with one record per length. Two records sharing a
    length would need ``n=2`` for that length and ``n=1`` for the others, which
    no single manifest can express.
    """
    return [
        _make_task("s3/len3/0000", (1, 1, 1), 0, _PROMPT, "()"),
        _make_task("s3/len2/0001", (0, 1), 1, "Compute () . (0 1 2) in S3.", "(0 1 2)"),
        _make_task(
            "s3/len4/0002",
            (1, 1, 1, 1),
            1,
            "Compute (0 1 2) . (0 1 2) . (0 1 2) . (0 1 2) in S3.",
            "(0 1 2)",
        ),
        _make_task(
            "s3/len5/0003",
            (0, 0, 1, 1, 1),
            0,
            "Compute () . () . (0 1 2) . (0 1 2) . (0 1 2) in S3.",
            "()",
        ),
    ]


# Lengths of _distinct_tasks() in order, so a caller writing a prefix of n
# records can declare exactly those lengths.
_DISTINCT_LENGTHS = (3, 2, 4, 5)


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


def _rewrite_line(path, index: int, field: str | None, value: object) -> None:
    """Replace one line of a written task file.

    Args:
        path: The task file to edit in place.
        index: Zero-based physical line to replace; 0 is the manifest.
        field: Field to overwrite within that record, or None to replace the
            whole record with ``value``.
        value: The replacement field value, or the replacement record.
    """
    lines = path.read_text().splitlines()
    if field is None:
        lines[index] = json.dumps(value)
    else:
        record = json.loads(lines[index])
        record[field] = value
        lines[index] = json.dumps(record)
    path.write_text("\n".join(lines) + "\n")


@pytest.mark.parametrize(
    ("index", "field", "value"),
    [
        pytest.param(0, "lengths", 3, id="manifest-lengths-not-a-list"),
        pytest.param(0, "elements", {"abc": [0, 1, 2]}, id="manifest-element-key-not-an-int"),
        pytest.param(0, "elements", [], id="manifest-elements-not-an-object"),
        pytest.param(0, None, [1, 2, 3], id="manifest-record-is-an-array"),
        pytest.param(1, "input", 7, id="task-input-not-a-list"),
        pytest.param(1, None, [1, 2, 3], id="task-record-is-an-array"),
    ],
)
def test_wrong_types_raise_task_file_error(tmp_path, index, field, value) -> None:
    """Structurally valid JSON carrying wrong types is still a malformed file.

    read_tasks documents TaskFileError for malformed files, so a caller that
    catches it -- exactly as the docstring instructs -- must not also have to
    catch TypeError, ValueError, and AttributeError leaking out of json-shaped
    data. This matters because verify reads files it did not write.
    """
    path = tmp_path / "tasks.jsonl"
    write_tasks(path, _manifest(), [_task()])
    _rewrite_line(path, index, field, value)

    with pytest.raises(TaskFileError) as caught:
        _, tasks = read_tasks(path)
        list(tasks)

    message = str(caught.value)
    assert str(path) in message
    if index > 0:
        assert f"line {index + 1}" in message


def test_missing_manifest_field_is_rejected(tmp_path) -> None:
    """The missing-field branch, which the schema check would otherwise mask.

    test_unknown_schema_is_rejected short-circuits at the schema comparison, so
    nothing reached this branch before.
    """
    path = tmp_path / "tasks.jsonl"
    write_tasks(path, _manifest(), [_task()])
    lines = path.read_text().splitlines()
    header = json.loads(lines[0])
    del header["family"]
    lines[0] = json.dumps(header)
    path.write_text("\n".join(lines) + "\n")

    with pytest.raises(TaskFileError, match="missing field 'family'"):
        read_tasks(path)


def test_read_tasks_is_lazy_not_merely_an_iterator(tmp_path) -> None:
    """Laziness, proven by observable behaviour rather than by isinstance.

    isinstance(tasks, Iterator) passes for iter([...]) over a fully
    materialised list, so it cannot distinguish a streaming reader from an
    eager one. Corrupting a later line does: an eager reader raises during
    read_tasks, a lazy one yields the earlier tasks first.
    """
    path = tmp_path / "tasks.jsonl"
    written = _distinct_tasks()[:3]
    write_tasks(path, _manifest(_DISTINCT_LENGTHS[:3]), written)

    lines = path.read_text().splitlines()
    lines[3] = "{not json"  # line 1 is the manifest, so line 4 is the third task
    path.write_text("\n".join(lines) + "\n")

    manifest, tasks = read_tasks(path)  # must not raise
    assert manifest.group == "s3"
    assert next(tasks) == written[0]  # first task arrives
    assert next(tasks) == written[1]  # second arrives
    with pytest.raises(TaskFileError, match="line 4"):
        next(tasks)  # error surfaces only on demand


def test_multiple_tasks_round_trip_in_order(tmp_path) -> None:
    """Reading past the first record.

    _iter_tasks consumes the manifest with readline() and then iterates the
    same handle. Mixing the two is a read-ahead hazard worth pinning, and no
    other test reads back more than one task.
    """
    path = tmp_path / "tasks.jsonl"
    written = _distinct_tasks()[:3]
    write_tasks(path, _manifest(_DISTINCT_LENGTHS[:3]), written)
    _, tasks = read_tasks(path)
    assert list(tasks) == written


def test_malformed_task_reports_its_own_file_line_number(tmp_path) -> None:
    """Line numbers must stay correct deep into the file, not just at the start.

    Line 1 is the manifest, so the fourth task record sits on file line 5. The
    number is the physical line, not the task's ordinal.
    """
    path = tmp_path / "tasks.jsonl"
    written = _distinct_tasks()  # four tasks, on file lines 2 through 5
    write_tasks(path, _manifest(_DISTINCT_LENGTHS), written)

    lines = path.read_text().splitlines()
    lines[4] = "{not json"
    path.write_text("\n".join(lines) + "\n")

    _, tasks = read_tasks(path)
    assert [next(tasks) for _ in range(3)] == written[:3]
    with pytest.raises(TaskFileError, match="line 5"):
        next(tasks)


def test_line_numbers_are_physical_not_record_ordinals(tmp_path) -> None:
    """A blank line must advance the reported line number, and be skipped.

    Everywhere else the physical line and the record ordinal coincide, so no
    other test would catch a reader that counted records instead of lines.
    Here a blank line sits between the two task records, putting the second
    record on physical line 4 while it is still only the second record.
    """
    path = tmp_path / "tasks.jsonl"
    written = _distinct_tasks()[:2]
    write_tasks(path, _manifest(_DISTINCT_LENGTHS[:2]), written)

    lines = path.read_text().splitlines()
    lines.insert(2, "")  # blank line 3, between the two task records
    lines[3] = "{not json"  # the second record, now on physical line 4
    path.write_text("\n".join(lines) + "\n")

    _, tasks = read_tasks(path)
    assert next(tasks) == written[0]  # the blank line is skipped, not yielded
    with pytest.raises(TaskFileError, match="line 4"):
        next(tasks)
