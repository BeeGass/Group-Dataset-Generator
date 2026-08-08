"""Tests for the shipped verifier.

The verifier's whole claim is that a task file describes itself: every target
can be recomputed from the file's own manifest, with no group construction, no
registry lookup, and no network. These tests try to break that claim rather than
to confirm it, so most of them corrupt a good file in one specific way and
assert the corruption is *reported* - a verifier that quietly passes a file it
could not really check is worse than no verifier at all.
"""

import json
from dataclasses import replace

import numpy as np
import pytest

from gdg.bench import TASK_SCHEMA, registry
from gdg.bench.errors import TaskFileError, UnknownGroupError
from gdg.bench.generate import generate_tasks
from gdg.bench.task import Manifest, Task, write_tasks
from gdg.bench.verify import verify_against_registry, verify_file
from tests.bench.test_task import _DISTINCT_LENGTHS, _distinct_tasks, _manifest, _task


def _write(tmp_path, name="s5", lengths=(4, 8), n=10, seed=0):
    """Generate a group's sweep and write it, returning the path."""
    path = tmp_path / "tasks.jsonl"
    manifest, tasks = generate_tasks(registry.get(name), lengths, n, seed)
    write_tasks(path, manifest, tasks)
    return path


def _lines(path):
    """Read a task file back as decoded JSON objects, manifest first."""
    return [json.loads(line) for line in path.read_text().splitlines()]


def _rewrite(path, records):
    """Write decoded JSON objects back out as a task file."""
    path.write_text("\n".join(json.dumps(record) for record in records) + "\n")


def _patch_manifest(path, **fields):
    """Overwrite manifest fields in place."""
    records = _lines(path)
    records[0].update(fields)
    _rewrite(path, records)


def _patch_record(path, ordinal, **fields):
    """Overwrite fields of one task record, counted from the first task."""
    records = _lines(path)
    records[ordinal + 1].update(fields)
    _rewrite(path, records)


# A hand-built S3 file, so at least one fixture does not inherit its correctness
# from generate_tasks. Element 1 is (0 1) and element 2 is (1 2); composed in the
# documented order - rightmost factor acts on a point first - they give
# (0 1 2) = element 3, while the other order gives (0 2 1) = element 4. Both
# worked examples below therefore distinguish the two conventions rather than
# being cases where the two coincide.
_S3_ELEMENTS = {
    0: (0, 1, 2),  # identity
    1: (1, 0, 2),  # (0 1)
    2: (0, 2, 1),  # (1 2)
    3: (1, 2, 0),  # (0 1 2)
    4: (2, 0, 1),  # (0 2 1)
    5: (2, 1, 0),  # (0 2)
}


def _s3_manifest(**overrides):
    """Build a manifest for the hand-built S3 file, overriding named fields."""
    fields = {
        "schema": TASK_SCHEMA,
        "group": "s3",
        "family": "symmetric",
        "params": {"n": 3},
        "degree": 3,
        "order": 6,
        "solvable": True,
        "complexity_class": "tc0",
        "seed": 0,
        "gdg_version": "0.1.0",
        "renderer": "cycle",
        "lengths": (2, 3),
        "n": 1,
        "table_sha256": "0" * 64,
        "elements": dict(_S3_ELEMENTS),
    }
    fields.update(overrides)
    return Manifest(**fields)


def _s3_tasks():
    """Two hand-composed S3 tasks, one per declared length."""
    return [
        # (0 1) . (1 2) = (0 1 2); the other order gives (0 2 1) = element 4.
        Task("s3/len2/0000", 2, (1, 2), 3, "prompt A", "(0 1 2)", 8),
        # (0 1) . (1 2) . (0 1 2) = (0 2 1); the other order gives the identity.
        Task("s3/len3/0000", 3, (1, 2, 3), 4, "prompt B", "(0 2 1)", 8),
    ]


def _write_s3(tmp_path):
    """Write the hand-built S3 file and return its path."""
    path = tmp_path / "s3.jsonl"
    write_tasks(path, _s3_manifest(), _s3_tasks())
    return path


# --------------------------------------------------------------------------
# A well-formed file verifies
# --------------------------------------------------------------------------


def test_generated_file_verifies(tmp_path):
    report = verify_file(_write(tmp_path))
    assert report.checked == 20
    assert report.passed == 20
    assert report.failed == 0
    assert report.failures == []
    assert report.ok is True


def test_a_hand_written_file_verifies(tmp_path):
    """A file this test composed by hand, so correctness is not inherited.

    Every other happy-path test checks generate_tasks and verify_file against
    each other. If both composed in the same wrong order they would agree, and
    all of those tests would still pass. Both records here were composed by hand
    and both distinguish the two orders.
    """
    report = verify_file(_write_s3(tmp_path))
    assert (report.checked, report.passed, report.failed) == (2, 2, 0)
    assert report.ok is True


@pytest.mark.parametrize("count", [1, 2, 3, 4])
def test_the_task_format_fixtures_are_files_a_reader_could_copy(tmp_path, count):
    """tests/bench/test_task.py's fixtures must satisfy the rules checked here.

    Those fixtures are the first worked example a reader of this package meets,
    and gdg.bench.task performs no cross-field validation, so nothing else would
    notice a manifest that contradicted its own records. Before this task they
    did contradict it: n=1 and lengths=(3,) against four records of lengths
    3, 2, 4, 2.
    """
    path = tmp_path / "fixture.jsonl"
    write_tasks(path, _manifest(_DISTINCT_LENGTHS[:count]), _distinct_tasks()[:count])
    report = verify_file(path)
    assert (report.checked, report.passed, report.failed) == (count, count, 0)
    assert report.ok is True


def test_the_single_task_format_fixture_verifies(tmp_path):
    """The default _manifest() must describe a file holding just _task()."""
    path = tmp_path / "fixture.jsonl"
    write_tasks(path, _manifest(), [_task()])
    assert verify_file(path).ok is True


@pytest.mark.parametrize("renderer", ["cycle", "inline", "index"])
def test_all_renderers_produce_verifiable_files(tmp_path, renderer):
    path = tmp_path / f"{renderer}.jsonl"
    manifest, tasks = generate_tasks(registry.get("a5"), (4,), 10, 0, renderer_name=renderer)
    write_tasks(path, manifest, tasks)
    report = verify_file(path)
    assert report.ok is True, renderer
    assert report.checked == 10


@pytest.mark.parametrize("group", ["s3", "a5", "c7", "d6", "v4", "q8", "z2_3", "f20", "psl2_5"])
def test_files_verify_across_families(tmp_path, group):
    """Composition and index lookup pinned across families, not only S5."""
    assert verify_file(_write(tmp_path, name=group, lengths=(3,), n=5)).ok is True


def test_a_repeated_length_still_verifies(tmp_path):
    """lengths=(4, 4) declares length 4 twice, so 2 * n records are expected.

    generate_tasks now refuses to produce such a file - the task ids would
    collide - so the fixture is assembled by hand, standing in for a file
    written by an earlier version of this package or by another producer.
    Verification reads files it did not write, and counting expected records per
    *distinct* declared length would reject this one on a technicality rather
    than on its contents. The duplicated ids are left duplicated on purpose: the
    verifier deliberately does not police ids, which are labels rather than
    content, and this test must not accidentally start asserting that it does.
    """
    path = tmp_path / "repeat.jsonl"
    manifest, tasks = generate_tasks(registry.get("s5"), (4,), 3, 0)
    doubled = replace(manifest, lengths=(4, 4))
    write_tasks(path, doubled, [*tasks, *tasks])
    report = verify_file(path)
    assert report.checked == 6
    assert report.ok is True


def test_generate_tasks_refuses_a_repeated_length():
    """The file above is unreachable through the generator, and must stay so."""
    with pytest.raises(ValueError, match="repeats"):
        generate_tasks(registry.get("s5"), (4, 4), 3, 0)


def test_an_empty_sweep_has_no_failures_but_is_not_ok(tmp_path):
    """Zero declared lengths vacuously satisfies the per-length count check.

    The file is readable and self-consistent, so nothing should be reported as
    failing; but nothing was verified either, so ok must not claim success.
    """
    path = tmp_path / "empty.jsonl"
    manifest, tasks = generate_tasks(registry.get("s5"), (), 10, 0)
    write_tasks(path, manifest, tasks)
    report = verify_file(path)
    assert (report.checked, report.passed, report.failed) == (0, 0, 0)
    assert report.ok is False


# --------------------------------------------------------------------------
# The self-describing guarantee
# --------------------------------------------------------------------------


def test_verify_uses_only_the_file(tmp_path, monkeypatch):
    """verify_file must not reconstruct the group or touch the network.

    Every route out of the file is blocked: both bindings of build_elements (the
    one verify imported and the one groups defines), the registry lookup through
    either name, the registry itself, and socket construction.
    """
    path = _write(tmp_path)

    def explode(*args, **kwargs):
        raise AssertionError("verify_file must use only the task file")

    monkeypatch.setattr("gdg.bench.verify.build_elements", explode)
    monkeypatch.setattr("gdg.bench.groups.build_elements", explode)
    monkeypatch.setattr("gdg.bench.verify.get_spec", explode)
    monkeypatch.setattr("gdg.bench.registry.get", explode)
    monkeypatch.setattr("gdg.bench.registry.REGISTRY", {})
    monkeypatch.setattr("socket.socket", explode)

    assert verify_file(path).ok is True


def test_verify_file_follows_the_manifest_not_the_real_group(tmp_path):
    """A relabelled file must verify, because the manifest is the authority.

    Shifting every element index by one leaves the file perfectly
    self-consistent - the same permutations, filed under different indices - but
    makes it disagree with the group the registry builds. An implementation that
    looked up elements[i] in the real S5 would compose the wrong permutations
    and report failures. Blocking the group construction, as the test above
    does, only proves it is not called; this proves the answer actually depends
    on the file's own mapping.
    """
    path = _write(tmp_path, lengths=(4,), n=5)
    records = _lines(path)
    order = records[0]["order"]

    def shift(index):
        return (int(index) + 1) % order

    records[0]["elements"] = {
        str(shift(index)): perm for index, perm in records[0]["elements"].items()
    }
    for record in records[1:]:
        record["input"] = [shift(i) for i in record["input"]]
        record["target"] = shift(record["target"])
    _rewrite(path, records)

    report = verify_file(path)
    assert report.checked == 5
    assert report.ok is True


# --------------------------------------------------------------------------
# Corrupted content is detected
# --------------------------------------------------------------------------


def test_corrupted_target_is_detected(tmp_path):
    """A tampered target now fails twice: recomputation and the answer check.

    The record's answer still renders the original target, so the two failures
    corroborate each other - the recomputed product disagrees with the claimed
    target, and the answer names an element other than the claimed target.
    """
    path = _write(tmp_path)
    records = _lines(path)
    records[1]["target"] = (records[1]["target"] + 1) % records[0]["order"]
    _rewrite(path, records)

    report = verify_file(path)
    assert report.checked == 20
    assert report.passed == 19
    assert report.failed == 2
    assert report.ok is False
    assert all(message.startswith("s5/len4/0000") for message in report.failures)
    assert any("recomputed" in message for message in report.failures)
    assert any("answer" in message for message in report.failures)


def test_a_swapped_element_permutation_is_detected(tmp_path):
    """Two manifest entries trading permutations, which key checks miss.

    The manifest still carries every referenced index, every value is still a
    valid permutation, and the file still parses. Only recomputation catches it,
    and this is the shape of the published-dataset defect this package exists to
    make impossible.
    """
    path = _write(tmp_path, lengths=(4,), n=10)
    records = _lines(path)
    first, second = sorted(records[0]["elements"], key=int)[:2]
    elements = records[0]["elements"]
    elements[first], elements[second] = elements[second], elements[first]
    _rewrite(path, records)

    report = verify_file(path)
    assert report.failed > 0
    assert report.passed < report.checked
    assert report.ok is False
    # Both swapped values are still valid permutations, so the only check that
    # can have caught this is recomputation. Naming it keeps the test honest.
    assert any("recomputed" in message for message in report.failures)


def test_missing_element_in_manifest_is_reported(tmp_path):
    """Exactly the records that referenced the dropped index must fail."""
    path = _write(tmp_path, lengths=(4,), n=10)
    records = _lines(path)
    dropped = str(sorted(records[0]["elements"], key=int)[0])
    del records[0]["elements"][dropped]
    _rewrite(path, records)

    affected = {
        record["id"]
        for record in records[1:]
        if int(dropped) in {*record["input"], record["target"]}
    }
    assert affected, "the dropped element must be referenced, or the test proves nothing"

    report = verify_file(path)
    assert report.checked == 10
    assert report.failed == len(affected)
    assert report.passed == 10 - len(affected)
    assert any(dropped in message for message in report.failures)


def test_a_target_missing_from_the_manifest_is_reported(tmp_path):
    """The target is checked for presence, not only the input factors."""
    path = _write(tmp_path, lengths=(4,), n=1)
    records = _lines(path)
    absent = max(int(key) for key in records[0]["elements"]) + 1
    assert absent < records[0]["order"]
    records[1]["target"] = absent
    _rewrite(path, records)

    report = verify_file(path)
    assert report.failed == 1
    assert str(absent) in report.failures[0]


# --------------------------------------------------------------------------
# Consistency check 1: manifest versus records
# --------------------------------------------------------------------------


def test_a_record_length_not_declared_in_the_manifest_is_reported(tmp_path):
    """A record of an undeclared length, whose target is still correct.

    The composition is untouched, so recomputation alone reports nothing. The
    surviving declared length still holds its one record, so the count check
    reports nothing either - only the membership check catches this.
    """
    path = _write_s3(tmp_path)
    _patch_manifest(path, lengths=[2])

    report = verify_file(path)
    assert report.checked == 2
    assert report.passed == 1
    assert report.failed == 1
    assert "not declared" in report.failures[0]


def test_a_record_whose_input_length_disagrees_with_its_length_is_reported(tmp_path):
    """Three factors under a length of 2, with the target still correct.

    The appended factor is the identity, so the product is unchanged and the
    record recomputes perfectly. Its length field is now a lie, and nothing but
    this check notices.
    """
    path = _write_s3(tmp_path)
    _patch_record(path, 0, input=[1, 2, 0])

    report = verify_file(path)
    assert report.checked == 2
    assert report.passed == 1
    assert report.failed == 1
    assert "declares length 2" in report.failures[0]


def test_a_missing_record_is_reported(tmp_path):
    """Every surviving record recomputes correctly, so only the count catches it.

    Silently dropping records is how a truncated download or an interrupted
    write presents, and it is invisible to per-record checking.
    """
    path = _write(tmp_path, lengths=(4,), n=10)
    _rewrite(path, _lines(path)[:-1])

    report = verify_file(path)
    assert report.checked == 9
    assert report.passed == 9
    assert report.failed == 1
    assert report.ok is False
    assert "10 record(s) of length 4" in report.failures[0]


def test_an_extra_record_is_reported(tmp_path):
    """A duplicated record verifies on its own but breaks the declared count."""
    path = _write(tmp_path, lengths=(4,), n=10)
    records = _lines(path)
    _rewrite(path, [*records, records[-1]])

    report = verify_file(path)
    assert report.checked == 11
    assert report.passed == 11
    assert report.failed == 1
    assert report.ok is False


def test_each_declared_length_is_counted_separately(tmp_path):
    """A record moved between two declared cells keeps the total right.

    A check on the total alone - n * len(lengths) records in the file - would
    pass this file, and it would also pass a sweep that generated one cell twice
    and skipped another entirely.
    """
    path = _write(tmp_path, lengths=(2, 4), n=5)
    records = _lines(path)
    len2 = [record for record in records[1:] if record["length"] == 2]
    len4 = [record for record in records[1:] if record["length"] == 4]
    assert (len(len2), len(len4)) == (5, 5)
    _rewrite(path, [records[0], *len2, *len2[:1], *len4[1:]])  # 6 and 4, still 10

    report = verify_file(path)
    assert report.checked == 10
    assert report.passed == 10
    assert report.failed == 2
    assert any("length 2" in message for message in report.failures)
    assert any("length 4" in message for message in report.failures)


def test_a_manifest_n_that_matches_nothing_is_reported(tmp_path):
    """n is load-bearing, not decorative."""
    path = _write(tmp_path, lengths=(4,), n=10)
    _patch_manifest(path, n=7)

    report = verify_file(path)
    assert report.checked == 10
    assert report.passed == 10
    assert report.failed == 1
    assert report.ok is False


# --------------------------------------------------------------------------
# Consistency check 2: semantic field validation
# --------------------------------------------------------------------------


@pytest.mark.parametrize("order", [0, -1, "6", True, None, 1.5])
def test_a_non_positive_integer_order_is_reported(tmp_path, order):
    path = _write_s3(tmp_path)
    _patch_manifest(path, order=order)

    report = verify_file(path)
    assert report.failed > 0
    assert report.ok is False
    assert any("order" in message for message in report.failures)


@pytest.mark.parametrize("degree", [0, -1, "3", True, None, 2.5])
def test_a_non_positive_integer_degree_is_reported(tmp_path, degree):
    """A bad degree also means no record may be reported as passing.

    Nothing can be recomputed without a degree, so a verifier that skipped the
    composition and counted the records as passed would be claiming success for
    tasks it never checked - the exact failure this check exists to close.
    """
    path = _write_s3(tmp_path)
    _patch_manifest(path, degree=degree)

    report = verify_file(path)
    assert report.checked == 2
    assert report.passed == 0
    assert report.failed > 0
    assert report.ok is False
    assert any("degree" in message for message in report.failures)


@pytest.mark.parametrize(
    ("broken", "reason"),
    [
        pytest.param([0, 1, 2, 3], "too long", id="wrong-length-long"),
        pytest.param([0, 1], "too short", id="wrong-length-short"),
        pytest.param([0, 0, 1], "repeated point", id="repeated-point"),
        pytest.param([0, 1, 9], "point outside range(degree)", id="out-of-range-point"),
        pytest.param([0, 1, -1], "negative point", id="negative-point"),
        pytest.param([0, 1, "2"], "non-integer point", id="non-integer-point"),
        pytest.param([0, 1, [2]], "nested array point", id="unhashable-point"),
        pytest.param([], "empty", id="empty"),
    ],
)
def test_an_element_that_is_not_a_permutation_is_reported(tmp_path, broken, reason):
    """Every value in elements must be a permutation of exactly range(degree).

    Nothing else in the pipeline checks this. A value with a repeated point
    still composes without complaint and yields a non-bijective result that the
    manifest may well match against some other entry.
    """
    path = _write_s3(tmp_path)
    records = _lines(path)
    records[0]["elements"]["1"] = broken
    _rewrite(path, records)

    report = verify_file(path)
    assert report.failed > 0, reason
    assert report.passed == 0, reason
    assert report.ok is False
    assert any("permutation" in message or "non-integer" in message for message in report.failures)


def test_an_element_index_outside_the_group_order_is_reported(tmp_path):
    """An index no group of this order can have."""
    path = _write_s3(tmp_path)
    records = _lines(path)
    records[0]["elements"]["99"] = [0, 1, 2]
    _rewrite(path, records)

    report = verify_file(path)
    assert report.checked == 2
    assert report.passed == 2
    assert report.failed == 1
    assert report.ok is False
    assert "outside range(6)" in report.failures[0]


@pytest.mark.parametrize("bad", [[[0, 1], 2], ["1", 2], [None, 2], [True, 2]])
def test_a_record_index_that_is_not_an_integer_is_reported(tmp_path, bad):
    """A non-integer index must be reported, not raised out of verify_file.

    `value in elements` hashes its argument, so a nested JSON array would
    otherwise surface as TypeError: unhashable type from a function documented
    to raise only TaskFileError.
    """
    path = _write_s3(tmp_path)
    _patch_record(path, 0, input=bad)

    report = verify_file(path)
    assert report.checked == 2
    assert report.passed == 1
    assert report.failed == 1
    assert report.ok is False


# --------------------------------------------------------------------------
# Reporting and robustness
# --------------------------------------------------------------------------


def test_failure_messages_are_capped_but_the_count_is_not(tmp_path):
    """A wholly corrupt file must report its scale without dumping every line."""
    path = _write(tmp_path, lengths=(4,), n=20)
    records = _lines(path)
    order = records[0]["order"]
    for record in records[1:]:
        record["target"] = (record["target"] + 1) % order
    _rewrite(path, records)

    report = verify_file(path)
    assert report.checked == 20
    assert report.passed == 0
    # At least one failure per corrupt record; tampered targets that remain
    # valid manifest indices also fail the answer check, so the count can
    # exceed the record count. The cap applies to messages, never the count.
    assert report.failed >= 19
    assert len(report.failures) == 10
    assert report.failed > len(report.failures)


def test_a_non_utf8_file_raises_task_file_error(tmp_path):
    """read_tasks lets a decoding failure escape raw; verify must not."""
    path = tmp_path / "bad.jsonl"
    path.write_bytes(b'{"schema":"gdg.tasks/1","group":"s5\xff"}\n')
    with pytest.raises(TaskFileError, match="UTF-8"):
        verify_file(path)


def test_a_malformed_file_raises_task_file_error(tmp_path):
    path = tmp_path / "bad.jsonl"
    path.write_text("{not json\n")
    with pytest.raises(TaskFileError):
        verify_file(path)


def test_a_malformed_task_record_raises_rather_than_being_counted(tmp_path):
    """A record that will not parse is a file error, not a failed task."""
    path = _write(tmp_path, lengths=(4,), n=3)
    lines = path.read_text().splitlines()
    lines[2] = "{not json"
    path.write_text("\n".join(lines) + "\n")

    with pytest.raises(TaskFileError, match="line 3"):
        verify_file(path)


# --------------------------------------------------------------------------
# verify_against_registry
# --------------------------------------------------------------------------


def test_verify_against_registry_checks_the_table_hash(tmp_path):
    report = verify_against_registry(_write(tmp_path))
    assert report.ok is True
    assert report.checked == 20


def test_verify_against_registry_rejects_a_wrong_hash(tmp_path):
    path = _write(tmp_path)
    _patch_manifest(path, table_sha256="f" * 64)
    with pytest.raises(TaskFileError, match="table_sha256"):
        verify_against_registry(path)


def test_verify_against_registry_rejects_a_hash_from_another_group(tmp_path):
    """A real, well-formed hash that belongs to a different group.

    "f" * 64 would also be rejected by a length check or a hex check; this
    fixture is rejected only by comparing against this group's own table.
    """
    path = _write(tmp_path, name="s5", lengths=(4,), n=3)
    a5_manifest, _ = generate_tasks(registry.get("a5"), (4,), 1, 0)
    _patch_manifest(path, table_sha256=a5_manifest.table_sha256)

    with pytest.raises(TaskFileError, match="table_sha256"):
        verify_against_registry(path)


def test_verify_against_registry_rejects_an_unknown_group(tmp_path):
    path = _write(tmp_path, lengths=(4,), n=1)
    _patch_manifest(path, group="not_a_group")
    with pytest.raises(UnknownGroupError):
        verify_against_registry(path)


def test_verify_against_registry_still_reports_content_failures(tmp_path):
    """A matching hash does not excuse a wrong target.

    The hash covers the element table, not the tasks, so this returns a failing
    report rather than raising.
    """
    path = _write(tmp_path, lengths=(4,), n=3)
    records = _lines(path)
    records[1]["target"] = (records[1]["target"] + 1) % records[0]["order"]
    _rewrite(path, records)

    report = verify_against_registry(path)
    # Two failures for the one tampered record: recomputation and the answer
    # check both catch it.
    assert report.failed == 2
    assert report.ok is False


def test_verify_against_registry_rejects_relabelled_elements(tmp_path):
    """The claimed hash alone is not the check; the carried elements are.

    Conjugate every manifest element by a fixed permutation g (p -> g p g^-1)
    and rewrite every record's target consistently. Products conjugate too, so
    the file stays internally valid - plain verify_file passes - and the
    manifest still carries the ORIGINAL table_sha256 string, which matches the
    registry hash. Before the element comparison existed this file passed
    --against-registry outright, even though its targets index a labelling the
    package never built. The 2026-08 audit shipped this exact bypass.
    """
    path = _write(tmp_path, name="s5", lengths=(4,), n=5)
    records = _lines(path)
    manifest = records[0]

    degree = manifest["degree"]
    g = np.array([1, 2, 3, 4, 0])
    g_inv = np.argsort(g)
    relabelled = {
        index: [int(g[perm[int(g_inv[point])]]) for point in range(degree)]
        for index, perm in manifest["elements"].items()
    }
    manifest["elements"] = relabelled
    # A complete forgery must also re-render every answer against the
    # relabelled elements: since the answer check landed, stale answers alone
    # already fail plain verify_file, so this test conjugates them too - which
    # makes the point sharper, because only --against-registry catches a file
    # this thoroughly self-consistent.
    from gdg.bench.render.cycle import perm_to_cycles

    for record in records[1:]:
        record["answer"] = perm_to_cycles(relabelled[str(record["target"])])
    _rewrite(path, records)

    assert verify_file(path).ok is True, (
        "a fully conjugated file (elements and answers) must stay self-consistent"
    )
    with pytest.raises(TaskFileError, match="do not match the registry table"):
        verify_against_registry(path)


def test_verify_against_registry_reads_the_file_exactly_once(tmp_path):
    """Hash check and verification must see one snapshot of the file.

    The previous structure read the file once for the hash check and again
    for verification, so a writer could swap content between the two and have
    the second read verified under the first read's hash approval. Reading
    exactly once makes that impossible by construction, which is what this
    pins: any regression to a second read fails here before an exploit needs
    demonstrating.
    """
    real = _write(tmp_path, name="s5", lengths=(4,), n=3)
    reads = []
    inside_read_text = False

    class CountingPath(type(real)):
        def read_text(self, *args, **kwargs):
            nonlocal inside_read_text
            reads.append("read_text")
            inside_read_text = True
            try:
                return super().read_text(*args, **kwargs)
            finally:
                inside_read_text = False

        def open(self, *args, **kwargs):
            # pathlib's own read_text opens the file internally; only an open
            # from verify code itself would be a second, independent access.
            if not inside_read_text:
                reads.append("open")
            return super().open(*args, **kwargs)

    report = verify_against_registry(CountingPath(real))
    assert report.ok is True
    assert reads == ["read_text"], (
        f"verify_against_registry touched the file more than once: {reads}"
    )


# --------------------------------------------------------------------------
# Answer coherence (the check that closes the "answer validation is unowned"
# follow-up: the verifier owns it)
# --------------------------------------------------------------------------


def test_a_garbled_answer_is_detected(tmp_path):
    """An answer that parses to nothing fails its record."""
    path = _write(tmp_path, lengths=(4,), n=3)
    records = _lines(path)
    records[2]["answer"] = "definitely not cycle notation"
    _rewrite(path, records)

    report = verify_file(path)
    assert report.checked == 3
    assert report.passed == 2
    assert report.failed == 1
    assert "does not parse" in report.failures[0]


def test_an_answer_naming_the_wrong_element_is_detected(tmp_path):
    """An answer that is valid notation for some OTHER element fails.

    This is the dangerous case: a scored run would compare model output
    against an answer string that contradicts the target index, so every
    score drawn from the record would be wrong while the file still looked
    internally plausible.
    """
    from gdg.bench.render.cycle import perm_to_cycles

    path = _write(tmp_path, lengths=(4,), n=3)
    records = _lines(path)
    manifest = records[0]
    target = records[1]["target"]
    other = next(index for index in manifest["elements"] if int(index) != target)
    records[1]["answer"] = perm_to_cycles(manifest["elements"][other])
    _rewrite(path, records)

    report = verify_file(path)
    assert report.passed == 2
    assert report.failed == 1
    assert "names element" in report.failures[0]
    assert f"target is {target}" in report.failures[0]


def test_an_unknown_renderer_fails_the_file_but_targets_are_still_checked(tmp_path):
    """Answers cannot be checked without the renderer; say so and carry on."""
    path = _write(tmp_path, lengths=(4,), n=3)
    _patch_manifest(path, renderer="not-a-renderer")

    report = verify_file(path)
    assert report.checked == 3
    assert report.passed == 3, "target recomputation is independent of the renderer"
    assert report.failed == 1
    assert report.ok is False
    assert "not-a-renderer" in report.failures[0]
    assert "answers not checked" in report.failures[0]
