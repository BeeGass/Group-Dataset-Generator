"""Tests for the HuggingFace corpus export.

The export is the second serializer on the benchmark core, so the properties
that matter are the ones a second writer can get wrong on its own:

1. **The published layout.** Six columns, with the published names *and* the
   published types - ``target`` is a decimal string, not an integer, because
   published targets index ``permutation_map`` whose keys are strings. A column
   set that matched by name while silently retyping a column would break every
   downstream consumer this export exists to keep working.
2. **The targets.** Checked twice: once against
   :func:`~gdg.bench.compose.compose_sequence`, and once using nothing but the
   exported artifact and a composition written from the English of the
   metadata's own ``composition`` sentence. The renderer shipped in Task 10
   asked the opposite question from its reference answer and every test stayed
   green because none read the prose; the second check is what reads it here.
3. **Per-row determinism.** Reproducibility alone is nearly worthless as a
   test: an implementation that seeds the global numpy RNG at the top of
   ``export_group`` reproduces perfectly when called twice from the same point.
   The tests below therefore vary everything *around* a row - the size of the
   other split, how many rows were asked for, what was exported before, the
   global numpy state - and require the row not to move, and separately require
   that the global stream is left exactly where the caller left it.
"""

from __future__ import annotations

import hashlib
import json
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pytest
from datasets import DatasetDict, Features, Value, load_from_disk

from gdg.bench import TASK_SCHEMA, registry
from gdg.bench.compose import compose_sequence
from gdg.bench.errors import GroupNotClosedError
from gdg.bench.export_hf import _build_split, export_group
from gdg.bench.generate import generate_tasks
from gdg.bench.groups import build_elements, element_index_map
from gdg.bench.registry import GroupSpec
from gdg.bench.sampling import item_rng
from gdg.cli import _build_parser, main

# The published six-column layout, with the published Arrow types.
_PUBLISHED_FEATURES = Features(
    {
        "input_sequence": Value("string"),
        "target": Value("string"),
        "sequence_length": Value("int64"),
        "group_degree": Value("int64"),
        "group_order": Value("int64"),
        "group_type": Value("string"),
    }
)

# Every field the published v1 ``metadata.json`` files carry. Anything the
# export adds on top is checked separately; anything it drops breaks a consumer.
_PUBLISHED_METADATA_FIELDS = {
    "group_degree",
    "group_order",
    "group_parameters",
    "group_type",
    "min_seq_length",
    "max_seq_length",
    "num_train_samples",
    "num_test_samples",
    "permutation_map",
}

# The claim the metadata's composition sentence has to make, and that
# _apply_rightmost_first below implements. Asserting the sentence alongside the
# independent composition ties the two together: flipping either one alone is
# visible, and flipping both fails the composition check, which hard-codes the
# order rather than delegating to gdg.bench.compose.
_CONVENTION = "LAST element listed acts on the point first"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _apply_rightmost_first(factors: list[list[int]], degree: int) -> list[int]:
    """Compose factors exactly as the metadata's own sentence instructs.

    Written from the English - "the LAST element listed acts on the point
    first" - by pushing each point backwards through the factor list. It shares
    no code with :mod:`gdg.bench.compose`, so a convention flip there cannot
    hide behind agreement with itself.

    Args:
        factors: Permutations in one-line notation, in the order written.
        degree: Number of points the permutations act on.

    Returns:
        The composed permutation in one-line notation.
    """
    images: list[int] = []
    for point in range(degree):
        current = point
        for factor in reversed(factors):
            current = factor[current]
        images.append(current)
    return images


def _export(tmp_path: Path, name: str, group: str, **kwargs: int) -> Path:
    """Export one group into a fresh subdirectory.

    Args:
        tmp_path: The test's temporary directory.
        name: Subdirectory name, so several exports can coexist in one test.
        group: Registry group name.
        kwargs: ``train``, ``test`` and ``seed`` overrides.

    Returns:
        The directory written to.
    """
    settings = {"train": 5, "test": 5, "seed": 0, **kwargs}
    out = tmp_path / name
    export_group(
        registry.get(group),
        train=settings["train"],
        test=settings["test"],
        seed=settings["seed"],
        out_dir=out,
    )
    return out


def _loaded(out: Path) -> DatasetDict:
    """Load an exported bundle, narrowed to a ``DatasetDict``.

    ``load_from_disk`` returns ``Dataset | DatasetDict``; the assertion is not
    only for the type checker, since an export that wrote a bare ``Dataset``
    would have no splits at all.

    Args:
        out: An exported directory.

    Returns:
        The two-split bundle.
    """
    bundle = load_from_disk(str(out))
    assert isinstance(bundle, DatasetDict)
    return bundle


def _column(out: Path, split: str, column: str) -> list[str]:
    """Read one column of one split back off disk.

    Args:
        out: An exported directory.
        split: ``"train"`` or ``"test"``.
        column: Column name.

    Returns:
        The column's values, in row order.
    """
    values: list[str] = _loaded(out)[split][column]
    return list(values)


def _metadata(out: Path) -> dict[str, object]:
    """Parse an exported ``metadata.json``.

    Args:
        out: An exported directory.

    Returns:
        The parsed metadata.
    """
    parsed: dict[str, object] = json.loads((out / "metadata.json").read_text())
    return parsed


def _permutation_map(out: Path) -> dict[int, list[int]]:
    """Read the exported permutation map, keyed by integer index.

    Args:
        out: An exported directory.

    Returns:
        Element index to one-line notation.
    """
    raw = _metadata(out)["permutation_map"]
    assert isinstance(raw, dict)
    return {int(index): [int(x) for x in perm] for index, perm in raw.items()}


# ---------------------------------------------------------------------------
# Layout
# ---------------------------------------------------------------------------


def test_export_writes_expected_layout(tmp_path: Path) -> None:
    out = tmp_path / "s3"
    meta = export_group(registry.get("s3"), train=20, test=10, seed=0, out_dir=out)
    assert (out / "metadata.json").exists()
    assert (out / "dataset_dict.json").exists()
    assert meta["group_order"] == 6
    assert meta["group_degree"] == 3


def test_export_creates_missing_parent_directories(tmp_path: Path) -> None:
    out = tmp_path / "nested" / "deeper" / "s3"
    export_group(registry.get("s3"), train=2, test=2, seed=0, out_dir=out)
    assert (out / "metadata.json").exists()


def test_columns_match_the_published_schema(tmp_path: Path) -> None:
    out = _export(tmp_path, "s3", "s3", train=20, test=10)
    loaded = _loaded(out)
    assert set(loaded) == {"train", "test"}
    assert set(loaded["train"].column_names) == {
        "input_sequence",
        "target",
        "sequence_length",
        "group_degree",
        "group_order",
        "group_type",
    }
    assert len(loaded["train"]) == 20
    assert len(loaded["test"]) == 10


def test_column_types_match_the_published_schema(tmp_path: Path) -> None:
    """Names alone are not the schema.

    ``target`` is a decimal string in the published corpus because it indexes
    ``permutation_map``, whose JSON keys are strings. An export that emitted it
    as an integer would satisfy every name-based check here and still break the
    consumers this layout exists for.
    """
    out = _export(tmp_path, "s3", "s3", train=4, test=4)
    loaded = _loaded(out)
    assert loaded["train"].features == _PUBLISHED_FEATURES
    assert loaded["test"].features == _PUBLISHED_FEATURES


# ---------------------------------------------------------------------------
# Targets
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("split", ["train", "test"])
def test_exported_targets_are_correct(tmp_path: Path, split: str) -> None:
    spec = registry.get("s5")
    out = tmp_path / "s5"
    export_group(spec, train=30, test=30, seed=0, out_dir=out)
    elements = build_elements(spec)
    for row in _loaded(out)[split]:
        ids = [int(x) for x in row["input_sequence"].split()]
        product = compose_sequence([elements[i] for i in ids], spec.degree)
        assert np.array_equal(product, elements[int(row["target"])])
        assert row["sequence_length"] == len(ids)


def test_targets_recompute_from_the_exported_artifact_alone(tmp_path: Path) -> None:
    """The check a consumer can actually run: no registry, no gdg.bench.compose.

    Every permutation comes out of the exported ``permutation_map`` and the
    composition is written from the metadata's own English, so this is the one
    place where the prose and the data are required to pose the same question.
    """
    out = _export(tmp_path, "s5", "s5", train=25, test=5)
    meta = _metadata(out)
    composition = meta["composition"]
    assert isinstance(composition, str)
    assert _CONVENTION in composition, "the metadata no longer states the applied convention"

    perms = _permutation_map(out)
    degree = meta["group_degree"]
    assert isinstance(degree, int)
    for split in ("train", "test"):
        for sequence, target in zip(
            _column(out, split, "input_sequence"),
            _column(out, split, "target"),
            strict=True,
        ):
            factors = [perms[int(token)] for token in sequence.split()]
            assert _apply_rightmost_first(factors, degree) == perms[int(target)]


def test_the_exported_sequences_distinguish_the_two_orderings(tmp_path: Path) -> None:
    """Guards the two target tests above against passing vacuously.

    Composing a sequence backwards usually lands somewhere else in a
    non-abelian group, but "usually" is not "always" and these fixtures are
    fixed. If this stopped holding, both ordering checks would stay green while
    testing nothing.
    """
    spec = registry.get("s5")
    out = _export(tmp_path, "s5", "s5", train=12, test=1)
    elements = build_elements(spec)
    differing = 0
    for sequence, target in zip(
        _column(out, "train", "input_sequence"),
        _column(out, "train", "target"),
        strict=True,
    ):
        ids = [int(token) for token in sequence.split()]
        flipped = compose_sequence([elements[i] for i in reversed(ids)], spec.degree)
        differing += not np.array_equal(flipped, elements[int(target)])
    assert differing >= 11


def test_row_metadata_columns_carry_the_spec_not_each_other(tmp_path: Path) -> None:
    """``group_degree`` and ``group_order`` are both spec attributes and adjacent.

    S3 has order 6 and degree 3, so a swap is visible; a group where they
    coincided would hide it.
    """
    spec = registry.get("s3")
    assert spec.order != spec.degree, "fixture needs order and degree to differ"
    out = _export(tmp_path, "s3", "s3", train=6, test=3)
    for split in ("train", "test"):
        loaded = _loaded(out)[split]
        assert set(loaded["group_order"]) == {spec.order}
        assert set(loaded["group_degree"]) == {spec.degree}
        assert set(loaded["group_type"]) == {spec.family}


def test_sampled_ids_range_over_the_whole_group(tmp_path: Path) -> None:
    """Indices must be drawn from all ``order`` elements, not a corner of the table.

    Bounding the draw by ``degree`` instead of ``order`` - both are spec
    attributes and easy to confuse - still yields valid rows with correct
    targets, and would confine the whole corpus to the first handful of
    elements without any other test noticing.
    """
    spec = registry.get("s5")
    out = _export(tmp_path, "s5", "s5", train=8, test=1)
    drawn = {
        int(token)
        for sequence in _column(out, "train", "input_sequence")
        for token in sequence.split()
    }
    assert max(drawn) >= spec.order - spec.order // 10
    assert len(drawn) >= spec.order // 2


def test_sequence_lengths_stay_inside_the_published_range(tmp_path: Path) -> None:
    """3 to 1024 inclusive, and genuinely spread across it.

    The bounds catch an off-by-one or a wrong constant; the spread catches a
    length that is constant, or drawn from a far narrower range, which the
    bounds alone would accept.
    """
    out = _export(tmp_path, "s3", "s3", train=300, test=1)
    meta = _metadata(out)
    assert meta["min_seq_length"] == 3
    assert meta["max_seq_length"] == 1024

    lengths = [int(value) for value in _column(out, "train", "sequence_length")]
    assert min(lengths) >= 3
    assert max(lengths) <= 1024
    assert max(lengths) > 900
    assert min(lengths) < 100


# ---------------------------------------------------------------------------
# Metadata
# ---------------------------------------------------------------------------


def test_metadata_uses_compact_separators(tmp_path: Path) -> None:
    """The file must be one line and the permutation map unpadded.

    Searching the whole file for ``", "`` tests neither half of this, in two
    separate ways. It does not detect ``json.dump(..., indent=2)`` - the form
    this replaces, and most of why the published files total 200 MB - because
    with an indent the item separator becomes ``",\\n"`` and no ``", "`` is
    emitted at all. And it fails against a correct compact file anyway, because
    the ``composition`` sentence contains ``", "`` as *content*: a substring
    search cannot tell a separator from prose.

    So the serialisation is pinned directly, by requiring the file to equal the
    canonical compact dump of its own content, and the claim about size is made
    where the size is - the permutation map, which is almost the whole file and
    holds no strings, so a single space in it is padding by construction.
    """
    out = _export(tmp_path, "s3", "s3")
    raw = (out / "metadata.json").read_text()

    assert raw.endswith("\n")
    assert raw.count("\n") == 1, "metadata.json is not a single line"

    bulk = raw[raw.index('"permutation_map"') :].rstrip("\n")
    assert " " not in bulk, "the permutation map is padded, which is most of the file"

    assert raw.rstrip("\n") == json.dumps(json.loads(raw), separators=(",", ":"))
    assert json.loads(raw)["permutation_map"]["0"] == [0, 1, 2]


def test_metadata_carries_every_published_field(tmp_path: Path) -> None:
    """v1 consumers read these nine keys; dropping one breaks them."""
    out = _export(tmp_path, "s3", "s3", train=7, test=3)
    meta = _metadata(out)
    assert set(meta) >= _PUBLISHED_METADATA_FIELDS
    assert meta["num_train_samples"] == 7
    assert meta["num_test_samples"] == 3


@pytest.mark.parametrize("name", ["s3", "a5", "z3_2"])
def test_metadata_mirrors_the_spec(tmp_path: Path, name: str) -> None:
    """Solvability, class, family and params all differ across these groups."""
    spec = registry.get(name)
    out = _export(tmp_path, name, name, train=2, test=2, seed=5)
    meta = _metadata(out)
    assert meta["group_name"] == spec.name
    assert meta["group_type"] == spec.family
    assert meta["group_parameters"] == dict(spec.params)
    assert meta["group_order"] == spec.order
    assert meta["group_degree"] == spec.degree
    assert meta["solvable"] == spec.solvable
    assert meta["complexity_class"] == spec.complexity_class
    assert meta["seed"] == 5


def test_metadata_records_the_package_version(tmp_path: Path) -> None:
    """A corpus dump has to name its producer, or a drift is untraceable.

    Asserted against ``importlib.metadata`` rather than a literal: a version
    written down twice is a version that will disagree with itself, which is
    exactly what ``gdg.__version__`` and ``pyproject.toml`` did.
    """
    out = _export(tmp_path, "s3", "s3", train=2, test=2)
    assert _metadata(out)["gdg_version"] == version("Group-Dataset-Generator")


def test_returned_metadata_is_what_was_written(tmp_path: Path) -> None:
    out = tmp_path / "s3"
    returned = export_group(registry.get("s3"), train=3, test=2, seed=1, out_dir=out)
    assert dict(returned) == _metadata(out)


@pytest.mark.parametrize("name", ["s3", "f20", "psl2_2"])
def test_permutation_map_reproduces_the_registry_element_ordering(
    tmp_path: Path, name: str
) -> None:
    """Index ``i`` must denote the same permutation it has always denoted.

    Published targets are indices into this list, so a reordering voids every
    one of them. ``f20`` and ``psl2_2`` materialise their elements from a Python
    set, which is where an accidental reordering would actually come from;
    ``s3`` is the control.
    """
    spec = registry.get(name)
    exported = _permutation_map(_export(tmp_path, name, name, train=2, test=2))
    expected = [[int(x) for x in perm] for perm in build_elements(spec)]
    assert [exported[i] for i in range(len(expected))] == expected
    assert len(exported) == spec.order


# ---------------------------------------------------------------------------
# Determinism
# ---------------------------------------------------------------------------


def test_export_is_reproducible(tmp_path: Path) -> None:
    rows = [
        _column(_export(tmp_path, name, "s5", train=20, test=5, seed=3), "train", "input_sequence")
        for name in ("a", "b")
    ]
    assert rows[0] == rows[1]


def test_train_and_test_are_drawn_from_different_streams(tmp_path: Path) -> None:
    """Without a split term in the seed derivation the two splits coincide."""
    out = _export(tmp_path, "s5", "s5", train=100, test=100)
    train = set(_column(out, "train", "input_sequence"))
    test = set(_column(out, "test", "input_sequence"))
    assert len(train & test) < 5
    assert _column(out, "train", "input_sequence")[:5] != _column(out, "test", "input_sequence")[:5]


def test_a_split_does_not_depend_on_the_size_of_the_other(tmp_path: Path) -> None:
    """A single stream shared across the export would fail this.

    Reproducibility and the prefix property below both survive an
    implementation that draws train rows and then test rows from one sequential
    stream. This one does not: the test rows land at a different offset
    depending on how many train rows preceded them.
    """
    small = _export(tmp_path, "small", "s5", train=5, test=10)
    large = _export(tmp_path, "large", "s5", train=40, test=10)
    assert _column(small, "test", "input_sequence") == _column(large, "test", "input_sequence")


def test_a_split_does_not_depend_on_how_many_rows_were_requested(tmp_path: Path) -> None:
    """Row k must be the same row whether the export asked for 5 or 25."""
    few = _export(tmp_path, "few", "s5", train=5, test=2)
    many = _export(tmp_path, "many", "s5", train=25, test=2)
    assert _column(many, "train", "input_sequence")[:5] == _column(few, "train", "input_sequence")


def test_a_row_is_derived_from_its_own_item_seed(tmp_path: Path) -> None:
    """Every row must be regenerable in isolation, which pins per-row seeding.

    Row 0 of a split is identical under per-row seeding and under a single
    per-split stream, so this checks row 7, where the two diverge. Deriving the
    draw here rather than delegating is the point: it makes the documented
    derivation - schema, split, group, index, seed - a contract the export
    cannot quietly change.
    """
    spec = registry.get("s5")
    out = _export(tmp_path, "s5", "s5", train=10, test=2, seed=5)
    meta = _metadata(out)
    low, high = meta["min_seq_length"], meta["max_seq_length"]
    assert isinstance(low, int) and isinstance(high, int)

    rng = item_rng(f"{TASK_SCHEMA}|hf|train", spec.name, 0, 7, 5)
    length = int(rng.integers(low, high + 1))
    ids = [int(x) for x in rng.integers(0, spec.order, size=length, dtype="int64")]

    assert int(_column(out, "train", "sequence_length")[7]) == length
    assert _column(out, "train", "input_sequence")[7] == " ".join(str(i) for i in ids)


def test_export_does_not_depend_on_what_was_exported_before(tmp_path: Path) -> None:
    """The defect this design replaces: output depended on generation order."""
    alone = _column(_export(tmp_path, "alone", "s5", train=20, test=2), "train", "input_sequence")
    _export(tmp_path, "other", "s3", train=33, test=9)
    _export(tmp_path, "another", "a5", train=11, test=7)
    after = _column(_export(tmp_path, "after", "s5", train=20, test=2), "train", "input_sequence")
    assert alone == after


def test_two_groups_of_equal_order_sample_differently(tmp_path: Path) -> None:
    """The group is part of the item key, so equal-order groups must not align."""
    a5, psl = registry.get("a5"), registry.get("psl2_5")
    assert a5.order == psl.order, "fixture needs two groups of equal order"
    left = _column(_export(tmp_path, "a5", "a5", train=10, test=1), "train", "input_sequence")
    right = _column(_export(tmp_path, "psl", "psl2_5", train=10, test=1), "train", "input_sequence")
    assert left != right


def test_different_seeds_give_different_rows(tmp_path: Path) -> None:
    zero = _column(
        _export(tmp_path, "zero", "s5", train=10, test=2, seed=0), "train", "input_sequence"
    )
    one = _column(
        _export(tmp_path, "one", "s5", train=10, test=2, seed=1), "train", "input_sequence"
    )
    assert zero != one


def test_export_is_independent_of_the_global_numpy_state(tmp_path: Path) -> None:
    np.random.seed(99)
    first = _column(_export(tmp_path, "a", "s5", train=10, test=2), "train", "input_sequence")
    np.random.rand(1000)
    second = _column(_export(tmp_path, "b", "s5", train=10, test=2), "train", "input_sequence")
    assert first == second


def test_export_leaves_the_global_numpy_state_untouched(tmp_path: Path) -> None:
    """Nothing in ``gdg.bench`` may seed or draw from the global numpy RNG.

    This is the converse of the test above, and it is the one that catches a
    stray ``np.random.seed(seed)`` at the top of ``export_group`` - which would
    make the export look perfectly reproducible to every other test in this
    file while trampling an unrelated caller's stream.
    """
    np.random.seed(1234)
    expected = np.random.random(4).tolist()

    np.random.seed(1234)
    _export(tmp_path, "s3", "s3", train=5, test=5)
    assert np.random.random(4).tolist() == expected


# ---------------------------------------------------------------------------
# Failure modes
# ---------------------------------------------------------------------------


def test_a_composition_outside_the_element_set_is_reported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A product that escapes the table is a defect, not a missing dict key.

    Looking the product up in the reverse index directly raises a bare
    ``KeyError`` carrying only a tuple, which names neither the group nor the
    problem - and which the CLI's error boundary does not catch, so it would
    surface as a traceback.
    """
    rotation = np.array([1, 2, 0], dtype=np.int64)
    # C3 with its third element replaced by a copy of the second, so composing
    # the rotation with itself now leaves the set.
    broken = [np.array([0, 1, 2], dtype=np.int64), rotation, rotation]
    monkeypatch.setattr("gdg.bench.export_hf.build_elements", lambda _spec: broken)
    with pytest.raises(GroupNotClosedError, match="c3"):
        export_group(registry.get("c3"), train=10, test=1, seed=0, out_dir=tmp_path / "c3")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _resolved(selector: str) -> list[GroupSpec]:
    """Expand a selector, for comparing against what the CLI actually wrote.

    Args:
        selector: A selector as accepted by :func:`gdg.bench.registry.resolve`.

    Returns:
        The matching specs.
    """
    return registry.resolve(selector)


def test_cli_export_hf_writes_a_loadable_dataset(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "s3"
    assert (
        main(["export-hf", "--group", "s3", "--train", "6", "--test", "4", "--out", str(out)]) == 0
    )
    assert "s3" in capsys.readouterr().out
    loaded = _loaded(out)
    assert (len(loaded["train"]), len(loaded["test"])) == (6, 4)
    assert (out / "metadata.json").exists()


def test_cli_export_hf_passes_every_flag_through(tmp_path: Path) -> None:
    """Every value here differs from the default, so a dropped flag cannot hide.

    The rows are compared against a direct ``export_group`` call rather than
    against the CLI's own output, so a CLI that parsed ``--seed`` and then
    exported with the default is visible.
    """
    through = tmp_path / "through"
    assert (
        main(
            [
                "export-hf",
                "--group",
                "s3",
                "--train",
                "7",
                "--test",
                "3",
                "--seed",
                "11",
                "--out",
                str(through),
            ]
        )
        == 0
    )
    direct = tmp_path / "direct"
    export_group(registry.get("s3"), train=7, test=3, seed=11, out_dir=direct)

    for split in ("train", "test"):
        assert _column(through, split, "input_sequence") == _column(direct, split, "input_sequence")
    assert _metadata(through) == _metadata(direct)


def test_cli_export_hf_defaults_to_the_published_split_sizes() -> None:
    """100 000 train and 20 000 test, which is what the published files report.

    Checked on the parser rather than by exporting, since exporting the default
    would take hours. A default of 20 000/20 000 - the ratio the dataset card
    used to claim - would be wrong in both numbers.
    """
    args = _build_parser().parse_args(["export-hf", "--group", "s3", "--out", "somewhere"])
    assert args.train == 100000
    assert args.test == 20000
    assert args.seed == 0


def test_cli_export_hf_expands_a_cohort_into_one_directory_per_group(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "corpus"
    assert (
        main(["export-hf", "--group", "degree10", "--train", "2", "--test", "2", "--out", str(out)])
        == 0
    )
    capsys.readouterr()

    expected = {spec.name for spec in _resolved("degree10")}
    assert len(expected) > 1, "degree10 must expand to several groups for this test to bite"
    assert {path.name for path in out.iterdir() if path.is_dir()} == expected
    for name in expected:
        assert (out / name / "metadata.json").exists()
        assert len(_loaded(out / name)["train"]) == 2


def test_cli_export_hf_selector_is_case_insensitive(tmp_path: Path) -> None:
    out = tmp_path / "s3"
    assert (
        main(["export-hf", "--group", "S3", "--train", "2", "--test", "2", "--out", str(out)]) == 0
    )
    assert _metadata(out)["group_name"] == "s3"


def test_cli_export_hf_unknown_group_exits_2(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "s55"
    assert (
        main(["export-hf", "--group", "s55", "--train", "2", "--test", "2", "--out", str(out)]) == 2
    )
    assert "s5" in capsys.readouterr().err
    assert not out.exists()


def test_cli_export_hf_unwritable_output_exits_2(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    blocker = tmp_path / "blocker"
    blocker.write_text("not a directory\n")
    assert (
        main(
            [
                "export-hf",
                "--group",
                "s3",
                "--train",
                "2",
                "--test",
                "2",
                "--out",
                str(blocker / "s3"),
            ]
        )
        == 2
    )
    assert capsys.readouterr().err.strip(), "no message explaining the write failure"


@pytest.mark.parametrize("flag", ["--train", "--test"])
@pytest.mark.parametrize("count", ["0", "-1", "two"])
def test_cli_export_hf_rejects_non_positive_counts(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], flag: str, count: str
) -> None:
    """A zero-row split is a broken artifact, not an empty one.

    ``Dataset.from_dict`` types a column with no values as ``null``, so an
    export of zero rows writes a dataset whose six columns all have the wrong
    type - something a consumer would hit long after the export looked fine.
    """
    out = tmp_path / "s3"
    with pytest.raises(SystemExit) as excinfo:
        main(["export-hf", "--group", "s3", "--out", str(out), flag, count])
    assert excinfo.value.code == 2
    assert flag in capsys.readouterr().err
    assert not out.exists()


def test_the_cli_normalises_the_repeated_length_the_library_rejects(tmp_path: Path) -> None:
    """The two halves of one boundary, which only bite together.

    ``generate_tasks`` now refuses a repeated length with :class:`ValueError`,
    which :func:`gdg.cli.main` does not catch - it catches only ``GdgError`` and
    ``OSError``. So if the CLI ever stopped normalising ``--lengths``, that
    refusal would reach the user as a traceback instead of a usage error. This
    lives here rather than in ``test_cli.py`` only because that file is owned by
    a concurrent change; it belongs beside the other ``generate`` CLI tests.
    """
    with pytest.raises(ValueError, match="repeats"):
        generate_tasks(registry.get("s3"), lengths=(4, 4), n=1, seed=0)

    out = tmp_path / "tasks.jsonl"
    argv = ["generate", "--group", "s3", "--lengths", "4,4,8", "--n", "1", "--out", str(out)]
    assert main(argv) == 0
    assert out.exists()


# ---------------------------------------------------------------------------
# Golden first row: the exported corpus's exact content is the contract
# ---------------------------------------------------------------------------


def test_export_first_row_matches_pinned_values() -> None:
    """Pin one row end to end: item_seed -> PCG64 -> length -> ids -> target.

    The property tests above all survive a change of the seed-derivation hash
    (proven by mutation in the 2026-08 audit), because they re-derive through
    item_rng themselves. This literal does not: it is what row 0 of a c5 train
    export at seed 0 contained when the derivation was pinned. A failure means
    a regenerated corpus no longer matches an already-published one. Do not
    update the numbers - revert the change to the derivation or sampling.
    """
    spec = registry.get("c5")
    elements = build_elements(spec)
    columns = _build_split(spec, elements, element_index_map(elements), "train", 1, 0)

    assert columns["sequence_length"][0] == 98
    assert columns["target"][0] == "0"
    first_sequence = columns["input_sequence"][0]
    assert isinstance(first_sequence, str)
    assert first_sequence.split()[:10] == ["4", "0", "0", "3", "3", "4", "4", "2", "3", "2"]
    digest = hashlib.sha256(first_sequence.encode()).hexdigest()
    assert digest == "aa6ca59eeb350ced2b0add97aabe254a57158c88faf3f45e841613230a9c0c0e"


def test_export_refuses_a_non_empty_destination(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Stale files from an earlier run must not ship inside a fresh export.

    save_to_disk overwrites its own files but leaves everything else, so
    exporting into a directory that already holds files would merge two runs
    into one artifact. The refusal happens before anything is written.
    """
    out = tmp_path / "dump"
    out.mkdir()
    (out / "stale.txt").write_text("left over from a previous run")

    code = main(["export-hf", "--group", "s3", "--train", "2", "--test", "1", "--out", str(out)])

    assert code == 2
    assert "non-empty" in capsys.readouterr().err
    assert (out / "stale.txt").read_text() == "left over from a previous run"
    assert not (out / "metadata.json").exists(), "nothing may be written on refusal"


def test_export_force_overwrites_in_place(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "dump"
    out.mkdir()
    (out / "stale.txt").write_text("survives, by explicit request")

    code = main(
        [
            "export-hf",
            "--group",
            "s3",
            "--train",
            "2",
            "--test",
            "1",
            "--out",
            str(out),
            "--force",
        ]
    )

    assert code == 0
    assert (out / "metadata.json").exists()


def test_export_into_a_fresh_or_empty_directory_needs_no_flag(tmp_path: Path) -> None:
    empty = tmp_path / "empty"
    empty.mkdir()
    assert (
        main(["export-hf", "--group", "s3", "--train", "2", "--test", "1", "--out", str(empty)])
        == 0
    )
    fresh = tmp_path / "fresh"
    assert (
        main(["export-hf", "--group", "s3", "--train", "2", "--test", "1", "--out", str(fresh)])
        == 0
    )
