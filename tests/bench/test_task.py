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
