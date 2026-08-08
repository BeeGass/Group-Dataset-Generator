"""Tests for the command-line interface.

The CLI owns three things nothing below it can own, and each is tested against
an independent source of truth rather than against the CLI's own output:

1. **Argument plumbing.** Every flag has to reach the function it names. A CLI
   that parsed ``--n``, ``--seed``, ``--lengths`` and ``--renderer`` and then
   generated with the defaults would still produce a file that verifies clean,
   so "it round-trips" proves nothing here. The tests below read the written
   manifest back and require it to record what was asked for, and they use
   non-default values throughout so a dropped argument cannot hide behind a
   default that happens to match.
2. **Selector expansion.** One group writes a file; several write a directory.
   Both shapes are checked against :func:`gdg.bench.registry.resolve`, so a CLI
   that generated only the first group of a cohort is visible.
3. **Exit codes.** 0 success, 1 verification failure, 2 usage or domain error.
   Each non-zero code is provoked by a distinct, real fault.

``--lengths`` de-duplication is tested here because the CLI is where it happens.
``generate_tasks`` *rejects* a repeated length outright - two records would
share one id - so the CLI's job is to normalise a user's ``4,4`` into a coherent
request rather than to forward an incoherent one and surface the error. The
rejection itself is tested in :mod:`tests.bench.test_generate`.
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from pathlib import Path

import pytest

from gdg.bench import registry
from gdg.bench.task import Manifest, Task, read_tasks
from gdg.cli import main

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _listed_names(out: str) -> list[str]:
    """Extract the group names from a ``gdg groups`` listing.

    Args:
        out: Captured stdout.

    Returns:
        The first column of every data row, in printed order.
    """
    lines = out.splitlines()
    assert lines, "no output"
    assert lines[0].split()[:2] == ["name", "family"], f"unexpected header {lines[0]!r}"
    return [
        line.split()[0]
        for line in lines[1:]
        if line.strip() and not line.strip().endswith("group(s)")
    ]


def _reported_count(out: str, noun: str) -> int:
    """Read the trailing ``N <noun>(s)`` summary line.

    Args:
        out: Captured stdout.
        noun: Either ``"group"`` or ``"cohort"``.

    Returns:
        The reported count.
    """
    match = re.search(rf"^(\d+) {noun}\(s\)$", out, re.M)
    assert match is not None, f"no {noun} count in output:\n{out}"
    return int(match.group(1))


def _parsed_cohorts(out: str) -> dict[int, dict[str, list[str]]]:
    """Parse ``gdg groups --cohorts`` output back into a structure.

    Deliberately strict: it recognises only ``degree <N>`` headings with
    ``tc0:``/``nc1:`` members beneath them. The plain listing contains the word
    "degree" in its column header, so a looser parse would accept a ``--cohorts``
    flag that was silently ignored.

    Args:
        out: Captured stdout.

    Returns:
        A mapping from degree to its ``tc0`` and ``nc1`` member names.
    """
    result: dict[int, dict[str, list[str]]] = {}
    current: int | None = None
    for line in out.splitlines():
        heading = re.fullmatch(r"degree (\d+)", line)
        if heading is not None:
            current = int(heading.group(1))
            result[current] = {}
            continue
        members = re.fullmatch(r"  (tc0|nc1): (.*)", line)
        if members is not None:
            assert current is not None, f"member line before any degree heading: {line!r}"
            result[current][members.group(1)] = members.group(2).split(", ")
    return result


def _read(path: Path) -> tuple[Manifest, list[Task]]:
    """Read a written task file eagerly.

    Args:
        path: Task file.

    Returns:
        Its manifest and every task record.
    """
    manifest, tasks = read_tasks(path)
    return manifest, list(tasks)


def _generate(out: Path, *extra: str) -> int:
    """Run ``gdg generate`` with s5 defaults, overridable by ``extra``.

    Args:
        out: Destination passed as ``--out``.
        extra: Additional arguments appended after the defaults, which argparse
            resolves in favour of the later occurrence.

    Returns:
        The exit code.
    """
    argv: Sequence[str] = [
        "generate",
        "--group",
        "s5",
        "--lengths",
        "4",
        "--n",
        "2",
        "--out",
        str(out),
        *extra,
    ]
    return main(argv)


# ---------------------------------------------------------------------------
# groups
# ---------------------------------------------------------------------------


def test_groups_lists_every_registered_group(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["groups"]) == 0
    out = capsys.readouterr().out
    assert set(_listed_names(out)) == set(registry.REGISTRY)
    assert _reported_count(out, "group") == len(registry.REGISTRY)
    assert "94 group(s)" in out


def test_groups_filters_by_complexity_class(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["groups", "--class", "nc1"]) == 0
    out = capsys.readouterr().out
    names = _listed_names(out)
    assert set(names) == {spec.name for spec in registry.select(complexity_class="nc1")}
    # Spot checks that do not go through select(), so a filter that silently
    # matched everything or nothing is caught even if select() were wrong.
    assert "s5" in names
    assert "c5" not in names
    assert _reported_count(out, "group") == len(names)


def test_groups_filters_by_degree(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["groups", "--degree", "5"]) == 0
    names = _listed_names(capsys.readouterr().out)
    assert set(names) == {spec.name for spec in registry.select(degree=5)}
    assert names, "degree 5 should match at least one group"
    assert "s6" not in names


def test_groups_filters_by_family(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["groups", "--family", "symmetric"]) == 0
    names = _listed_names(capsys.readouterr().out)
    assert set(names) == {spec.name for spec in registry.select(family="symmetric")}
    assert "c5" not in names


def test_groups_filters_combine(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["groups", "--class", "tc0", "--family", "symmetric"]) == 0
    names = _listed_names(capsys.readouterr().out)
    assert set(names) == {"s3", "s4"}


def test_groups_cohorts_pairs_each_degree_with_both_classes(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert main(["groups", "--cohorts"]) == 0
    out = capsys.readouterr().out
    parsed = _parsed_cohorts(out)
    expected = registry.cohorts()

    assert set(parsed) == set(expected)
    assert _reported_count(out, "cohort") == len(expected)
    for degree, cohort in expected.items():
        assert parsed[degree]["tc0"] == [spec.name for spec in cohort.solvable]
        assert parsed[degree]["nc1"] == [spec.name for spec in cohort.non_solvable]
        # The point of a cohort is the contrast; a side that printed empty would
        # look plausible in the output but be useless.
        assert parsed[degree]["tc0"] and parsed[degree]["nc1"]


def test_groups_cohorts_does_not_fall_through_to_the_plain_listing(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert main(["groups", "--cohorts"]) == 0
    out = capsys.readouterr().out
    assert "family" not in out, "--cohorts printed the plain listing header"


# ---------------------------------------------------------------------------
# generate
# ---------------------------------------------------------------------------


def test_generate_writes_a_verifiable_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "tasks.jsonl"
    assert _generate(out, "--lengths", "4,8", "--n", "5", "--seed", "0") == 0
    assert out.exists()
    capsys.readouterr()

    assert main(["verify", str(out)]) == 0
    assert "checked 10, passed 10, failed 0" in capsys.readouterr().out


def test_generate_passes_every_flag_through_to_the_manifest(tmp_path: Path) -> None:
    out = tmp_path / "tasks.jsonl"
    # Every value here differs from the CLI default, so a dropped argument
    # cannot be masked by a default that happens to agree.
    assert (
        _generate(
            out,
            "--group",
            "a5",
            "--lengths",
            "3,6",
            "--n",
            "4",
            "--seed",
            "11",
            "--renderer",
            "index",
        )
        == 0
    )

    manifest, tasks = _read(out)
    assert manifest.group == "a5"
    assert manifest.lengths == (3, 6)
    assert manifest.n == 4
    assert manifest.seed == 11
    assert manifest.renderer == "index"
    assert len(tasks) == 8
    assert sorted({task.length for task in tasks}) == [3, 6]
    assert len({task.id for task in tasks}) == 8


def test_generate_defaults_the_renderer_to_cycle(tmp_path: Path) -> None:
    out = tmp_path / "tasks.jsonl"
    assert _generate(out) == 0
    assert _read(out)[0].renderer == "cycle"


def test_generate_seed_changes_the_sampled_inputs(tmp_path: Path) -> None:
    first, second = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    assert _generate(first, "--n", "8", "--seed", "0") == 0
    assert _generate(second, "--n", "8", "--seed", "1") == 0

    manifest_a, tasks_a = _read(first)
    manifest_b, tasks_b = _read(second)
    assert (manifest_a.seed, manifest_b.seed) == (0, 1)
    assert [task.input for task in tasks_a] != [task.input for task in tasks_b]


def test_generate_is_reproducible_across_invocations(tmp_path: Path) -> None:
    first, second = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    for path in (first, second):
        assert _generate(path, "--lengths", "4,8", "--n", "5", "--seed", "7") == 0
    assert first.read_text() == second.read_text()


def test_generate_deduplicates_repeated_lengths(tmp_path: Path) -> None:
    """A length asked for twice is generated once.

    ``generate_tasks`` derives a task id from ``(group, length, position)`` and
    rejects a repeated length for that reason, so without this normalisation
    ``--lengths 4,4`` would be a usage error rather than the obvious request it
    reads as. The boundary matters doubly because ``main`` catches only
    ``GdgError`` and ``OSError``: the library's ``ValueError`` (pinned in
    test_generate.py) would reach the user as a traceback if the CLI ever
    stopped normalising. A twin of this test previously sat in
    test_export_hf.py; this is the canonical home.
    """
    repeated, once = tmp_path / "repeated.jsonl", tmp_path / "once.jsonl"
    assert _generate(repeated, "--lengths", "4,4,8,4") == 0
    assert _generate(once, "--lengths", "4,8") == 0

    manifest, tasks = _read(repeated)
    assert manifest.lengths == (4, 8)
    assert len({task.id for task in tasks}) == len(tasks)
    assert repeated.read_text() == once.read_text()


def test_generate_preserves_the_order_lengths_were_given_in(tmp_path: Path) -> None:
    """De-duplication must not sort: a sweep is reported in the order asked for."""
    out = tmp_path / "tasks.jsonl"
    assert _generate(out, "--lengths", "8,4,8") == 0

    manifest, tasks = _read(out)
    assert manifest.lengths == (8, 4)
    assert [task.length for task in tasks] == [8, 8, 4, 4]


def test_generate_expands_a_cohort_selector_into_one_file_per_group(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "sweep"
    assert _generate(out, "--group", "degree5") == 0
    capsys.readouterr()

    expected = {spec.name for spec in registry.resolve("degree5")}
    assert len(expected) > 1, "degree5 must expand to several groups for this test to bite"
    assert out.is_dir()
    assert {path.stem for path in out.glob("*.jsonl")} == expected

    for path in sorted(out.glob("*.jsonl")):
        assert main(["verify", str(path)]) == 0, f"{path.name} did not verify"
    capsys.readouterr()


@pytest.mark.slow
def test_generate_accepts_a_complexity_class_selector(tmp_path: Path) -> None:
    """Marked slow: ``nc1`` expands to 22 groups, one of which is S9 (9! elements).

    The multi-file path itself is covered quickly by the ``degree5`` test above;
    this one exists to exercise a class selector end to end.
    """
    out = tmp_path / "sweep"
    assert _generate(out, "--group", "nc1", "--lengths", "2", "--n", "1") == 0
    assert {path.stem for path in out.glob("*.jsonl")} == {
        spec.name for spec in registry.select(complexity_class="nc1")
    }


def test_generate_selector_is_case_insensitive(tmp_path: Path) -> None:
    out = tmp_path / "tasks.jsonl"
    assert _generate(out, "--group", "S5") == 0
    assert _read(out)[0].group == "s5"


def test_unknown_group_exits_2_with_a_suggestion(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "tasks.jsonl"
    assert _generate(out, "--group", "s55") == 2
    assert "s5" in capsys.readouterr().err
    assert not out.exists()


def test_unknown_renderer_exits_2_without_writing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "tasks.jsonl"
    assert _generate(out, "--renderer", "nope") == 2
    assert "renderer" in capsys.readouterr().err
    assert not out.exists()


def test_unknown_renderer_exits_2_before_creating_the_sweep_directory(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "sweep"
    assert _generate(out, "--group", "degree5", "--renderer", "nope") == 2
    assert "renderer" in capsys.readouterr().err
    assert not out.exists()


def test_unwritable_output_exits_2_rather_than_raising(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    blocker = tmp_path / "blocker"
    blocker.write_text("not a directory\n")
    assert _generate(blocker / "tasks.jsonl") == 2
    assert capsys.readouterr().err.strip(), "no message explaining the write failure"


@pytest.mark.parametrize("lengths", ["abc", "4,x", "", "0", "-3", "4,0"])
def test_malformed_lengths_is_a_usage_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], lengths: str
) -> None:
    with pytest.raises(SystemExit) as excinfo:
        _generate(tmp_path / "tasks.jsonl", "--lengths", lengths)
    assert excinfo.value.code == 2
    assert "lengths" in capsys.readouterr().err


@pytest.mark.parametrize("count", ["0", "-1", "two"])
def test_non_positive_n_is_a_usage_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], count: str
) -> None:
    """``--n 0`` would write a file this package's own verifier calls not ok."""
    out = tmp_path / "tasks.jsonl"
    with pytest.raises(SystemExit) as excinfo:
        _generate(out, "--n", count)
    assert excinfo.value.code == 2
    assert "--n" in capsys.readouterr().err
    assert not out.exists()


# ---------------------------------------------------------------------------
# verify
# ---------------------------------------------------------------------------


def test_verify_reports_failure_with_exit_1(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "tasks.jsonl"
    assert _generate(out, "--n", "3") == 0
    capsys.readouterr()

    lines = out.read_text().splitlines()
    record = json.loads(lines[1])
    # Re-point the record at a different element the manifest already carries,
    # so the failure is a genuine recomputation mismatch and not a lookup miss.
    others = [
        int(index) for index in json.loads(lines[0])["elements"] if int(index) != record["target"]
    ]
    record["target"] = others[0]
    lines[1] = json.dumps(record)
    out.write_text("\n".join(lines) + "\n")

    assert main(["verify", str(out)]) == 1
    captured = capsys.readouterr()
    # Two failures for the one re-pointed record: the recomputation mismatch
    # and the answer check, which still names the original target.
    assert "failed 2" in captured.out
    assert record["id"] in captured.err


def test_verify_of_a_missing_file_exits_2(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["verify", str(tmp_path / "absent.jsonl")]) == 2
    assert "error:" in capsys.readouterr().err


def test_verify_of_a_malformed_file_exits_2(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "tasks.jsonl"
    out.write_text("{not json\n")
    assert main(["verify", str(out)]) == 2
    assert "error:" in capsys.readouterr().err


def test_against_registry_flag_is_wired_to_the_table_hash(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Only ``--against-registry`` may notice a tampered ``table_sha256``.

    The pair matters: plain ``verify`` uses nothing but the file, so it must
    still pass, while the registry check must reject. A CLI that ignored the
    flag would pass one half and fail the other.
    """
    out = tmp_path / "tasks.jsonl"
    assert _generate(out) == 0
    capsys.readouterr()

    lines = out.read_text().splitlines()
    manifest = json.loads(lines[0])
    manifest["table_sha256"] = "0" * 64
    lines[0] = json.dumps(manifest)
    out.write_text("\n".join(lines) + "\n")

    assert main(["verify", str(out)]) == 0
    capsys.readouterr()
    assert main(["verify", str(out), "--against-registry"]) == 2
    assert "table_sha256" in capsys.readouterr().err


def test_against_registry_accepts_an_untampered_file(tmp_path: Path) -> None:
    out = tmp_path / "tasks.jsonl"
    assert _generate(out) == 0
    assert main(["verify", str(out), "--against-registry"]) == 0


# ---------------------------------------------------------------------------
# argv handling
# ---------------------------------------------------------------------------


def test_no_subcommand_is_a_usage_error() -> None:
    with pytest.raises(SystemExit) as excinfo:
        main([])
    assert excinfo.value.code == 2


def test_unknown_subcommand_is_a_usage_error() -> None:
    with pytest.raises(SystemExit) as excinfo:
        main(["frobnicate"])
    assert excinfo.value.code == 2
