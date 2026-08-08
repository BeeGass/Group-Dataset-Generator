"""Deterministic sweep generation.

Every task is derived from ``(group, length, index, seed)`` alone, so a sweep is
reproducible regardless of what else was generated in the same process, can be
sharded across machines, and can be resumed from any point. Randomness comes
only from :mod:`gdg.bench.sampling`; this module never touches the global numpy
random state, which is what the scheme it replaces did.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence

from gdg.bench import TASK_SCHEMA
from gdg.bench.compose import compose_sequence
from gdg.bench.groups import build_elements, element_index_map, table_sha256
from gdg.bench.registry import GroupSpec
from gdg.bench.render import get_renderer
from gdg.bench.sampling import item_rng
from gdg.bench.table import find_index
from gdg.bench.task import Manifest, Task

__all__ = ["generate_tasks"]


def _version() -> str:
    """Report the version that produced a sweep.

    Returns:
        :data:`gdg.__version__`, which is itself derived from the installed
        distribution metadata and falls back to ``"0.0.0+unknown"`` in a source
        checkout with no install - a manifest still has to be writable there
        rather than raising.

    This used to re-derive the version with its own ``try``/``except`` and its
    own fallback literal, duplicating :mod:`gdg`. Two copies of a
    single-source rule is one copy too many: the guard in
    ``tests/bench/test_version.py`` originally parsed only ``gdg/__init__.py``,
    so a literal reintroduced *here* that happened to match the release went
    uncaught. Deferring to ``gdg`` removes the second copy; the guard now scans
    every module in the package so the property holds by construction and is
    checked as well.
    """
    # Imported inside the function, not at module scope. ``gdg/__init__.py``
    # assigns ``__version__`` after importing from ``gdg.bench``, so a
    # top-level import here would become a circular import the moment anything
    # reachable from that ``__init__`` pulled in this module.
    from gdg import __version__

    return __version__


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
        lengths: Sequence lengths to sweep, one cell of ``n`` tasks per length.
            Each length may appear at most once; an empty sweep is allowed.
        n: Tasks per cell.
        seed: Master seed. Combined with the group, length and index to seed
            each task independently.
        renderer_name: Registered renderer name.

    Returns:
        The file manifest and the generated tasks, ordered by length and then by
        index within the length.

    Raises:
        ValueError: If ``lengths`` repeats a length. A task id is
            ``{group}/len{length}/{position}``, so a length asked for twice
            yields two records under one id, and a file whose ids collide cannot
            be scored per task. Rejecting rather than silently de-duplicating
            keeps the caller's request and the output in step: they asked for
            something incoherent, and quietly generating half of it would hide
            that.
        RendererError: If ``renderer_name`` is not registered.
        UnknownGroupError: If the group's family has no registered generator.
        GroupNotClosedError: If a composition escapes the element set.
    """
    # Cheapest caller error first, then the renderer: both are wrong before any
    # work happens, and finding out after enumerating a group of 362880 elements
    # helps nobody.
    repeated = [length for length, count in Counter(lengths).items() if count > 1]
    if repeated:
        raise ValueError(
            f"lengths {list(lengths)} repeats {repeated}; each length may appear at most "
            f"once, because task ids are derived from (group, length, position) and would "
            f"collide"
        )

    renderer = get_renderer(renderer_name)
    elements = build_elements(spec)
    index_of = element_index_map(elements)

    # Doubles as the manifest payload and as a conversion cache. An element
    # becomes a tuple the first time it is referenced and is recorded by that
    # act, so the manifest ends up carrying exactly the indices the file
    # mentions: no fewer, because every reference goes through here, and no
    # more, because nothing else writes to it. Materialising only these also
    # keeps a sweep over a large group from paying for the whole table.
    referenced: dict[int, tuple[int, ...]] = {}

    def element_tuple(index: int) -> tuple[int, ...]:
        """Materialise one element as a tuple, recording it as referenced."""
        cached = referenced.get(index)
        if cached is None:
            cached = tuple(int(x) for x in elements[index])
            referenced[index] = cached
        return cached

    tasks: list[Task] = []
    for length in lengths:
        for position in range(n):
            # Seeded per item, not per sweep: nothing here may depend on the
            # cells or the groups that came before.
            rng = item_rng(TASK_SCHEMA, spec.name, length, position, seed)
            input_ids = tuple(
                int(x) for x in rng.integers(0, spec.order, size=length, dtype="int64")
            )
            product = compose_sequence([elements[i] for i in input_ids], spec.degree)
            target = find_index(index_of, product, spec.name)

            # Render against exactly the elements this task references, which is
            # a subset of what the manifest will carry. A renderer that reached
            # outside that set would work here and then fail for the consumer,
            # who only ever holds the manifest.
            view = {index: element_tuple(index) for index in (*input_ids, target)}
            prompt = renderer.render_prompt(input_ids, spec, view)
            answer = renderer.render_answer(target, spec, view)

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
        # The renderer's own name rather than the lookup key: registration
        # already requires the two to agree, and this records what actually ran.
        renderer=renderer.name,
        lengths=tuple(lengths),
        n=n,
        table_sha256=table_sha256(elements),
        elements={index: referenced[index] for index in sorted(referenced)},
    )
    return manifest, tasks
