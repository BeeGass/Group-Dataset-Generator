"""Tests for deterministic sweep generation.

Three properties carry the weight here, and each is tested against an
independent reimplementation rather than against the code under test:

1. **Determinism is order-independent.** A task's content must follow from
   ``(group, length, index, seed)`` alone, so the tests below vary everything
   else - which groups ran first, which other lengths were in the sweep, how
   many tasks were asked for, the global numpy state - and require the output
   not to move.
2. **The manifest carries exactly the referenced elements**, with the right
   permutations under them, since that mapping is the only way a consumer can
   decode an index.
3. **The prompt and the stored answer pose the same question.** The composition
   used here is written from the prompt's own English and deliberately does not
   call :func:`gdg.bench.compose.compose_sequence`, so a convention flip in
   either the prompt or the target is visible.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pytest

from gdg.bench import TASK_SCHEMA, registry
from gdg.bench.compose import compose_sequence
from gdg.bench.errors import GroupNotClosedError, RendererError
from gdg.bench.generate import generate_tasks
from gdg.bench.groups import build_elements, table_sha256
from gdg.bench.render import available_renderers, get_renderer
from gdg.bench.task import read_tasks, write_tasks

# The wording every prose renderer wraps its factor list in.
_PROSE_PREFIX = "Compute the product "
_PROSE_SUFFIX = " in the group "

# The convention sentence the prose renderers state. Asserting it alongside
# _apply_rightmost_first ties the composition these tests perform to the one the
# prompt asks a model to perform; without it the tests would merely be checking
# that generation is self-consistent under an assumption nothing states.
_CONVENTION = "rightmost factor acts on a point first"


def _apply_rightmost_first(factors: list[tuple[int, ...]], degree: int) -> tuple[int, ...]:
    """Compose factors exactly as the rendered prompt instructs.

    Written from the prompt's English - "compose so that the rightmost factor
    acts on a point first" - by pushing each point through the factors in
    reverse. It shares no code with :mod:`gdg.bench.compose`, so a convention
    flip there cannot hide behind agreement with itself.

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
    return tuple(images)


def _cycles_to_perm(text: str, degree: int) -> tuple[int, ...]:
    """Parse disjoint-cycle notation without the renderer's own parser.

    Args:
        text: Cycle notation, e.g. ``"(0 1 2)(3 4)"``.
        degree: Number of points the permutation acts on.

    Returns:
        The permutation in one-line notation.
    """
    perm = list(range(degree))
    for body in re.findall(r"\(([^()]*)\)", text):
        points = [int(token) for token in body.split()]
        for position, point in enumerate(points):
            perm[point] = points[(position + 1) % len(points)]
    return tuple(perm)


def _array_to_perm(text: str, degree: int) -> tuple[int, ...]:
    """Parse a bracketed one-line array without the renderer's own parser.

    Args:
        text: An array, e.g. ``"[1, 2, 0]"``.
        degree: Number of points the permutation acts on.

    Returns:
        The permutation in one-line notation.
    """
    perm = tuple(int(token) for token in text.strip().strip("[]").split(","))
    assert len(perm) == degree, text
    return perm


_PARSERS: dict[str, Callable[[str, int], tuple[int, ...]]] = {
    "cycle": _cycles_to_perm,
    "inline": _array_to_perm,
}


def _prompt_factors(prompt: str) -> list[str]:
    """Pull the factor list out of a prose prompt, in the order written.

    Args:
        prompt: A rendered prompt from the ``cycle`` or ``inline`` renderer.

    Returns:
        The rendered factors, left to right.
    """
    start = prompt.index(_PROSE_PREFIX) + len(_PROSE_PREFIX)
    end = prompt.index(_PROSE_SUFFIX, start)
    return prompt[start:end].split(" . ")


def test_task_count_and_shape() -> None:
    spec = registry.get("s5")
    manifest, tasks = generate_tasks(spec, lengths=(4, 8), n=10, seed=0)
    assert len(tasks) == 20
    assert manifest.group == "s5"
    assert manifest.lengths == (4, 8)
    assert manifest.n == 10
    assert all(len(task.input) == task.length for task in tasks)
    assert sorted({task.length for task in tasks}) == [4, 8]
    # Task 12's verifier requires exactly n records per declared length, so pin
    # the per-cell count rather than only the total.
    assert [task.length for task in tasks].count(4) == 10
    assert [task.length for task in tasks].count(8) == 10
    assert all(0 <= index < spec.order for task in tasks for index in task.input)
    assert all(0 <= task.target < spec.order for task in tasks)


def test_targets_are_correct_compositions() -> None:
    spec = registry.get("s5")
    elements = build_elements(spec)
    _, tasks = generate_tasks(spec, lengths=(6,), n=50, seed=0)
    for task in tasks:
        expected = compose_sequence([elements[i] for i in task.input], spec.degree)
        assert np.array_equal(expected, elements[task.target])


def test_the_sampled_sequences_distinguish_the_two_orderings() -> None:
    """Guards the convention tests below against passing vacuously.

    Composing a sequence in the reverse order usually gives a different element
    in a non-abelian group, but "usually" is not "always" and the fixtures are
    fixed. If this ever stopped holding, every ordering assertion in this file
    would still be green while testing nothing.
    """
    spec = registry.get("s5")
    elements = build_elements(spec)
    _, tasks = generate_tasks(spec, lengths=(5,), n=8, seed=3)
    flipped = [
        compose_sequence([elements[i] for i in reversed(task.input)], spec.degree) for task in tasks
    ]
    differing = sum(
        not np.array_equal(other, elements[task.target])
        for other, task in zip(flipped, tasks, strict=True)
    )
    assert differing >= len(tasks) - 1


@pytest.mark.parametrize("renderer_name", ["cycle", "inline"])
def test_prompt_and_answer_pose_the_same_question(renderer_name: str) -> None:
    """Apply the factors as the prompt instructs and land on the stored target.

    The renderer shipped in Task 10 first asked for left-to-right application
    while its reference answer was composed rightmost-first, and every test in
    that brief stayed green because none of them read the prompt. This one reads
    the prompt, applies it, and compares against the manifest's own permutation
    for the target - the two ends a consumer actually sees.
    """
    spec = registry.get("s5")
    manifest, tasks = generate_tasks(spec, lengths=(2, 5), n=8, seed=3, renderer_name=renderer_name)
    parse = _PARSERS[renderer_name]
    for task in tasks:
        assert _CONVENTION in task.prompt, "prompt no longer states the applied convention"
        factors = [parse(text, spec.degree) for text in _prompt_factors(task.prompt)]
        assert len(factors) == task.length
        assert factors == [manifest.elements[i] for i in task.input]
        assert _apply_rightmost_first(factors, spec.degree) == manifest.elements[task.target]
        assert parse(task.answer, spec.degree) == manifest.elements[task.target]


def test_index_renderer_prompt_and_answer_name_the_task() -> None:
    """The index renderer writes no permutations, so check the indices instead."""
    spec = registry.get("s5")
    manifest, tasks = generate_tasks(spec, lengths=(4,), n=10, seed=3, renderer_name="index")
    for task in tasks:
        assert tuple(int(token) for token in task.prompt.split()) == task.input
        assert task.answer == str(task.target)
        factors = [manifest.elements[i] for i in task.input]
        assert _apply_rightmost_first(factors, spec.degree) == manifest.elements[task.target]


@pytest.mark.parametrize("renderer_name", ["cycle", "index", "inline"])
def test_answer_scores_correct_using_only_the_manifest(renderer_name: str) -> None:
    """The scoring path a runner takes: parse the answer against the manifest.

    This is the end-to-end contract of a task file being self-contained - if the
    manifest omitted the target, or carried the wrong permutation under it, the
    reference answer would score as wrong against its own task.
    """
    spec = registry.get("s5")
    manifest, tasks = generate_tasks(
        spec, lengths=(3, 6), n=8, seed=11, renderer_name=renderer_name
    )
    renderer = get_renderer(renderer_name)
    for task in tasks:
        assert renderer.parse_answer(task.answer, spec, manifest.elements) == task.target


def test_generation_is_reproducible() -> None:
    spec = registry.get("s5")
    a = generate_tasks(spec, lengths=(4,), n=20, seed=0)[1]
    b = generate_tasks(spec, lengths=(4,), n=20, seed=0)[1]
    assert a == b


def test_generation_is_independent_of_order() -> None:
    """The defect this replaces: output depended on what was generated first."""
    s5 = registry.get("s5")
    alone = generate_tasks(s5, lengths=(4,), n=20, seed=0)[1]
    generate_tasks(registry.get("s3"), lengths=(9,), n=33, seed=0)
    generate_tasks(registry.get("a5"), lengths=(7,), n=11, seed=0)
    after = generate_tasks(s5, lengths=(4,), n=20, seed=0)[1]
    assert alone == after


def test_a_length_cell_does_not_depend_on_the_other_lengths_swept() -> None:
    """A per-call RNG that draws items in sequence would fail this.

    Reseeding once per call already survives the order test above, because both
    calls there restart from the same point. It does not survive this one: with
    a single stream per sweep, the length-6 cell lands at a different offset
    depending on which cells preceded it.
    """
    spec = registry.get("s5")
    alone = generate_tasks(spec, lengths=(6,), n=15, seed=0)[1]
    swept = generate_tasks(spec, lengths=(2, 6, 9), n=15, seed=0)[1]
    assert [task for task in swept if task.length == 6] == alone


def test_a_cell_does_not_depend_on_how_many_tasks_were_requested() -> None:
    """Item k must be the same item whether the sweep asked for 3 or 30."""
    spec = registry.get("s5")
    few = generate_tasks(spec, lengths=(4,), n=3, seed=0)[1]
    many = generate_tasks(spec, lengths=(4,), n=30, seed=0)[1]
    assert many[:3] == few


def test_generation_is_independent_of_global_numpy_state() -> None:
    spec = registry.get("s5")
    np.random.seed(99)
    a = generate_tasks(spec, lengths=(4,), n=20, seed=0)[1]
    np.random.rand(1000)
    b = generate_tasks(spec, lengths=(4,), n=20, seed=0)[1]
    assert a == b


def test_generation_leaves_the_global_numpy_state_untouched() -> None:
    """Nothing in ``gdg.bench`` may seed or draw from the global numpy RNG.

    The independence test above only shows generation is unaffected by the
    global stream. This shows the converse: an unrelated caller's stream is
    unaffected by generation. A stray ``np.random.seed`` would break it even
    though it makes generation look perfectly reproducible.
    """
    np.random.seed(1234)
    expected = np.random.random(4).tolist()

    np.random.seed(1234)
    generate_tasks(registry.get("s5"), lengths=(4,), n=10, seed=0)
    assert np.random.random(4).tolist() == expected


def test_sampling_does_not_depend_on_the_renderer() -> None:
    """Rendering is presentation: it must not perturb what was sampled."""
    spec = registry.get("s5")
    by_renderer = {
        name: generate_tasks(spec, lengths=(4,), n=12, seed=0, renderer_name=name)[1]
        for name in available_renderers()
    }
    baseline = [(task.input, task.target) for task in by_renderer["cycle"]]
    for name, tasks in by_renderer.items():
        assert [(task.input, task.target) for task in tasks] == baseline, name
    # Non-vacuity: the renderer argument has to be reaching the output at all.
    assert len({tasks[0].prompt for tasks in by_renderer.values()}) == len(by_renderer)


def test_sampling_ranges_over_the_whole_group() -> None:
    """Indices must be drawn from all ``order`` elements, not a corner of the table.

    Bounding the draw by ``degree`` instead of ``order`` - the two are both
    attributes of the spec and are easy to confuse - still yields valid tasks
    with correct targets, and would restrict the entire benchmark to the first
    handful of elements without any other test noticing.
    """
    spec = registry.get("s5")
    _, tasks = generate_tasks(spec, lengths=(8,), n=60, seed=0)
    drawn = {index for task in tasks for index in task.input}
    assert max(drawn) >= spec.order - spec.order // 10
    assert len(drawn) >= spec.order // 2


def test_cells_of_different_lengths_are_not_prefixes_of_each_other() -> None:
    """The length is part of the item key, so the cells must not share a stream.

    Dropping it leaves generation perfectly reproducible and order-independent
    while making every length-4 task the opening of a length-8 one, which
    correlates the cells a length sweep is meant to compare.
    """
    spec = registry.get("s5")
    _, tasks = generate_tasks(spec, lengths=(4, 8), n=20, seed=0)
    short = [task.input for task in tasks if task.length == 4]
    long_openings = [task.input[:4] for task in tasks if task.length == 8]
    assert short != long_openings


def test_two_groups_of_equal_order_sample_differently() -> None:
    """The group is part of the item key, so equal-order groups must not align."""
    a5 = registry.get("a5")
    psl = registry.get("psl2_5")
    assert a5.order == psl.order, "fixture needs two groups of equal order"
    left = [task.input for task in generate_tasks(a5, lengths=(6,), n=20, seed=0)[1]]
    right = [task.input for task in generate_tasks(psl, lengths=(6,), n=20, seed=0)[1]]
    assert left != right


def test_different_seeds_give_different_tasks() -> None:
    spec = registry.get("s5")
    a = generate_tasks(spec, lengths=(4,), n=20, seed=0)[1]
    b = generate_tasks(spec, lengths=(4,), n=20, seed=1)[1]
    assert a != b
    # Task ids do not carry the seed, so the difference has to be in the data.
    assert [task.input for task in a] != [task.input for task in b]


def test_manifest_carries_exactly_the_referenced_elements() -> None:
    """No more, no fewer, and with the right permutation under each index."""
    spec = registry.get("s5")
    elements = build_elements(spec)
    manifest, tasks = generate_tasks(spec, lengths=(3,), n=3, seed=0)
    referenced = {i for task in tasks for i in task.input} | {task.target for task in tasks}
    assert set(manifest.elements) == referenced
    # Non-vacuity: a manifest that dumped the whole group would satisfy the set
    # equality above only if the sample happened to touch every element.
    assert len(manifest.elements) < spec.order
    for index, perm in manifest.elements.items():
        assert perm == tuple(int(x) for x in elements[index])


def test_manifest_records_the_table_hash_and_renderer() -> None:
    spec = registry.get("s5")
    manifest, _ = generate_tasks(spec, lengths=(4,), n=5, seed=0, renderer_name="inline")
    assert manifest.renderer == "inline"
    assert len(manifest.table_sha256) == 64
    # The hash must be of this group's full table, not of the subset shipped in
    # the manifest and not of some other group's.
    assert manifest.table_sha256 == table_sha256(build_elements(spec))
    assert manifest.table_sha256 != table_sha256(build_elements(registry.get("a5")))


def test_manifest_defaults_to_the_cycle_renderer() -> None:
    manifest, _ = generate_tasks(registry.get("s5"), lengths=(4,), n=2, seed=0)
    assert manifest.renderer == "cycle"


@pytest.mark.parametrize("name", ["s5", "d6", "z3_2"])
def test_manifest_mirrors_the_spec(name: str) -> None:
    """Solvability and class differ across these groups, so neither can be fixed."""
    spec = registry.get(name)
    manifest, _ = generate_tasks(spec, lengths=(3,), n=2, seed=5)
    assert manifest.schema == TASK_SCHEMA
    assert manifest.group == spec.name
    assert manifest.family == spec.family
    assert manifest.params == dict(spec.params)
    assert manifest.degree == spec.degree
    assert manifest.order == spec.order
    assert manifest.solvable == spec.solvable
    assert manifest.complexity_class == spec.complexity_class
    assert manifest.seed == 5


def test_manifest_records_the_package_version() -> None:
    manifest, _ = generate_tasks(registry.get("s3"), lengths=(2,), n=1, seed=0)
    assert manifest.gdg_version == version("Group-Dataset-Generator")


def test_task_ids_are_stable_and_unique() -> None:
    spec = registry.get("s5")
    _, tasks = generate_tasks(spec, lengths=(4, 8), n=10, seed=0)
    ids = [task.id for task in tasks]
    assert len(set(ids)) == len(ids)
    assert tasks[0].id == "s5/len4/0000"
    assert tasks[-1].id == "s5/len8/0009"
    # An id has to describe the record it labels, since it is the only handle a
    # results file carries back to the task.
    for position, task in enumerate(tasks):
        assert task.id == f"s5/len{task.length}/{position % 10:04d}"


def test_prompt_chars_matches_the_prompt() -> None:
    spec = registry.get("s5")
    _, tasks = generate_tasks(spec, lengths=(4,), n=5, seed=0)
    assert all(task.prompt_chars == len(task.prompt) for task in tasks)


def test_a_single_factor_composes_to_itself() -> None:
    """A length-1 product is the factor, so this pins the composition wiring."""
    spec = registry.get("s5")
    _, tasks = generate_tasks(spec, lengths=(1,), n=25, seed=0)
    assert [task.target for task in tasks] == [task.input[0] for task in tasks]
    # Non-vacuity: the sample must not be all identity.
    assert len({task.target for task in tasks}) > 1


def test_generated_sweep_round_trips_through_a_task_file(tmp_path: Path) -> None:
    """Generation has to produce something ``read_tasks`` accepts.

    In particular this is what catches a manifest written with the wrong
    ``schema``, which ``read_tasks`` rejects outright, and any field whose value
    does not survive JSON.
    """
    spec = registry.get("s5")
    manifest, tasks = generate_tasks(spec, lengths=(3, 4), n=4, seed=7)
    path = tmp_path / "s5.jsonl"
    write_tasks(path, manifest, tasks)

    loaded_manifest, loaded_tasks = read_tasks(path)
    assert loaded_manifest == manifest
    assert list(loaded_tasks) == tasks


def test_unknown_renderer_raises() -> None:
    with pytest.raises(RendererError):
        generate_tasks(registry.get("s5"), lengths=(4,), n=5, seed=0, renderer_name="no-such")


@pytest.mark.parametrize("lengths", [(4, 4), (4, 8, 4), (2, 2, 2), (8, 4, 8, 4)])
def test_a_repeated_length_is_rejected(lengths: tuple[int, ...]) -> None:
    """A repeated length would make two records share one id.

    Ids are ``{group}/len{length}/{position}``, so a second pass over length 4
    re-emits ``s5/len4/0000``. Silently de-duplicating would answer a different
    question than the caller asked; raising says so.
    """
    with pytest.raises(ValueError, match="repeats") as excinfo:
        generate_tasks(registry.get("s5"), lengths=lengths, n=3, seed=0)
    assert "4" in str(excinfo.value) or "2" in str(excinfo.value)


def test_the_rejection_happens_before_any_work(monkeypatch: pytest.MonkeyPatch) -> None:
    """The check must precede group construction, not follow it.

    S9 has 362880 elements. A caller error found after enumerating them is a
    caller error found too late, so this replaces ``build_elements`` with a
    tripwire and requires it never to fire.
    """

    def _tripwire(_spec: object) -> list[object]:
        raise AssertionError("build_elements was reached despite a repeated length")

    monkeypatch.setattr("gdg.bench.generate.build_elements", _tripwire)
    with pytest.raises(ValueError, match="repeats"):
        generate_tasks(registry.get("s9"), lengths=(4, 4), n=1, seed=0)


def test_distinct_lengths_and_empty_sweeps_are_still_accepted() -> None:
    """The guard must reject only genuine repeats."""
    manifest, tasks = generate_tasks(registry.get("s5"), lengths=(4, 8, 16), n=2, seed=0)
    assert manifest.lengths == (4, 8, 16)
    assert len({task.id for task in tasks}) == len(tasks) == 6
    assert generate_tasks(registry.get("s5"), lengths=(), n=2, seed=0)[1] == []


def test_a_composition_outside_the_element_set_is_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    """A product that escapes the table is a defect, not a missing dict key.

    Looking the product up in the reverse index directly would raise a bare
    ``KeyError`` carrying only the tuple, which says nothing about which group
    failed to enumerate.
    """
    spec = registry.get("c3")
    rotation = np.array([1, 2, 0], dtype=np.int64)
    # C3 with its third element replaced by a copy of the second: composing the
    # rotation with itself now leaves the set.
    broken = [np.array([0, 1, 2], dtype=np.int64), rotation, rotation]
    monkeypatch.setattr("gdg.bench.generate.build_elements", lambda _spec: broken)
    with pytest.raises(GroupNotClosedError, match="c3"):
        generate_tasks(spec, lengths=(4,), n=20, seed=0)


def test_an_empty_sweep_still_produces_a_usable_manifest(tmp_path: Path) -> None:
    """Zero tasks is a degenerate sweep, not a crash and not a corrupt file."""
    spec = registry.get("s5")
    manifest, tasks = generate_tasks(spec, lengths=(), n=10, seed=0)
    assert tasks == []
    assert manifest.lengths == ()
    assert manifest.elements == {}

    path = tmp_path / "empty.jsonl"
    write_tasks(path, manifest, tasks)
    loaded_manifest, loaded_tasks = read_tasks(path)
    assert loaded_manifest == manifest
    assert list(loaded_tasks) == []


@pytest.mark.parametrize("name", ["s3", "a5", "c7", "d6", "v4", "q8", "z2_3", "f20", "psl2_5"])
def test_targets_are_correct_across_families(name: str) -> None:
    """Composition and index lookup must hold for every family, not just S5."""
    spec = registry.get(name)
    elements = build_elements(spec)
    manifest, tasks = generate_tasks(spec, lengths=(2, 7), n=6, seed=13)
    for task in tasks:
        expected = compose_sequence([elements[i] for i in task.input], spec.degree)
        assert np.array_equal(expected, elements[task.target])
        assert manifest.elements[task.target] == tuple(int(x) for x in expected)
