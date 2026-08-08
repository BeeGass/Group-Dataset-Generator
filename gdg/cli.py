"""Command-line interface for the group-composition benchmark.

Four subcommands cover the whole workflow: ``groups`` to see what is available,
``generate`` to produce a task file, ``verify`` to check one, and ``export-hf``
to write the same content in the published corpus layout. Everything below this
module raises :class:`~gdg.bench.errors.GdgError`; this is the one place that
catches it, turning a domain failure into a one-line message and an exit code
rather than a traceback.

Exit codes are the contract for scripting:

0
    Success.
1
    Verification found failures. The file was read and understood; its contents
    are wrong.
2
    Usage or domain error - an unknown group, an unknown renderer, a malformed
    argument, an unreadable or unwritable file. Nothing was produced.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

from gdg.bench import registry
from gdg.bench.errors import GdgError, TaskFileError
from gdg.bench.generate import generate_tasks
from gdg.bench.render import available_renderers, get_renderer
from gdg.bench.task import write_tasks
from gdg.bench.verify import verify_against_registry, verify_file

__all__ = ["main"]


def _lengths(raw: str) -> list[int]:
    """Parse ``--lengths`` into distinct positive lengths, in the order given.

    :func:`~gdg.bench.generate.generate_tasks` refuses a repeated length,
    raising :class:`ValueError`: a task id is ``{group}/len{length}/{position}``,
    so ``4,4`` would yield two records under ``<group>/len4/0000`` and a file
    whose ids are not unique cannot be scored per task. The library is right to
    reject an incoherent request. ``--lengths 4,4,8`` typed at a shell is not
    incoherent, though - it plainly means ``4,8`` - so the CLI normalises it
    here, at the boundary where the intent is obvious, and the library never
    sees a request it would have to refuse. That division matters because
    :func:`main` catches only :class:`~gdg.bench.errors.GdgError` and
    :class:`OSError`: passing the duplicate through would surface the rejection
    as a traceback rather than as a usage error.

    Order is preserved because a sweep reads as the ladder it was asked for;
    sorting would silently reorder the manifest.

    Args:
        raw: The raw flag value, e.g. ``"4,8,16"``.

    Returns:
        The lengths, de-duplicated, in first-appearance order.

    Raises:
        argparse.ArgumentTypeError: If the value is empty, is not a
            comma-separated list of integers, or contains a non-positive one.
            Raising this rather than exiting lets argparse render the failure as
            a normal usage error naming the flag.
    """
    parts = [part.strip() for part in raw.split(",") if part.strip()]
    if not parts:
        raise argparse.ArgumentTypeError(f"expected comma-separated positive integers, got {raw!r}")
    values: list[int] = []
    for part in parts:
        try:
            value = int(part)
        except ValueError:
            raise argparse.ArgumentTypeError(f"{part!r} is not an integer") from None
        if value < 1:
            raise argparse.ArgumentTypeError(f"lengths must be positive, got {value}")
        if value not in values:
            values.append(value)
    return values


def _positive_int(raw: str) -> int:
    """Parse a flag that has to be at least one.

    ``--n 0`` would write a file with no records, which :func:`verify_file`
    reports as not ok - producing something the package's own verifier rejects
    is worse than refusing the argument.

    Args:
        raw: The raw flag value.

    Returns:
        The parsed value.

    Raises:
        argparse.ArgumentTypeError: If the value is not an integer above zero.
    """
    try:
        value = int(raw)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{raw!r} is not an integer") from None
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be positive, got {value}")
    return value


def _print_cohorts() -> int:
    """Print the degree-matched TC0/NC1 cohorts.

    Returns:
        The exit code, always 0.
    """
    available = registry.cohorts()
    for degree, cohort in available.items():
        print(f"degree {degree}")
        print(f"  tc0: {', '.join(spec.name for spec in cohort.solvable)}")
        print(f"  nc1: {', '.join(spec.name for spec in cohort.non_solvable)}")
    print(f"\n{len(available)} cohort(s)")
    return 0


def _cmd_groups(args: argparse.Namespace) -> int:
    """Run the ``groups`` subcommand.

    Args:
        args: Parsed arguments.

    Returns:
        The exit code, always 0. An empty selection is a legitimate answer, not
        an error.
    """
    if args.cohorts:
        return _print_cohorts()

    complexity_class: str | None = args.complexity_class
    degree: int | None = args.degree
    family: str | None = args.family

    specs = registry.select(complexity_class=complexity_class, degree=degree, family=family)
    print(f"{'name':<10}{'family':<20}{'class':<7}{'order':>8}{'degree':>8}")
    for spec in specs:
        print(
            f"{spec.name:<10}{spec.family:<20}{spec.complexity_class:<7}"
            f"{spec.order:>8}{spec.degree:>8}"
        )
    print(f"\n{len(specs)} group(s)")
    return 0


def _cmd_generate(args: argparse.Namespace) -> int:
    """Run the ``generate`` subcommand.

    A selector naming one group writes that file; a selector expanding to
    several writes one file per group into ``--out`` as a directory.

    Args:
        args: Parsed arguments.

    Returns:
        The exit code, always 0 - every failure below raises.

    Raises:
        UnknownGroupError: If the selector matches no group.
        RendererError: If the renderer is not registered.
        OSError: If the output cannot be written.
    """
    lengths: list[int] = args.lengths
    n: int = args.n
    seed: int = args.seed
    renderer: str = args.renderer
    group: str = args.group
    out = Path(args.out)

    # Both are resolved before anything touches the filesystem: a typo in either
    # should leave no half-written file and no empty sweep directory behind.
    specs = registry.selectors([group])
    get_renderer(renderer)

    if len(specs) == 1:
        manifest, tasks = generate_tasks(specs[0], lengths, n, seed, renderer)
        write_tasks(out, manifest, tasks)
        print(f"wrote {len(tasks)} tasks for {specs[0].name} to {out}")
        return 0

    out.mkdir(parents=True, exist_ok=True)
    total = 0
    for spec in specs:
        manifest, tasks = generate_tasks(spec, lengths, n, seed, renderer)
        write_tasks(out / f"{spec.name}.jsonl", manifest, tasks)
        total += len(tasks)
    print(f"wrote {total} tasks across {len(specs)} groups to {out}")
    return 0


def _cmd_export_hf(args: argparse.Namespace) -> int:
    """Run the ``export-hf`` subcommand.

    A dump is a directory rather than a file, so a selector naming one group
    writes into ``--out`` itself, and a selector expanding to several writes one
    subdirectory per group beneath it.

    Args:
        args: Parsed arguments.

    Returns:
        The exit code, always 0 - every failure below raises.

    Raises:
        UnknownGroupError: If the selector matches no group, or a matched
            group's family has no registered generator.
        GroupNotClosedError: If a composition escapes the element set.
        TaskFileError: If a destination already holds files and ``--force``
            was not given.
        OSError: If the output cannot be written.
    """
    # Deferred: importing gdg.bench.export_hf pulls in `datasets`, which costs a
    # second or two. The other three subcommands never need it and should not
    # pay for it.
    from gdg.bench.export_hf import export_group

    group: str = args.group
    train: int = args.train
    test: int = args.test
    seed: int = args.seed
    force: bool = args.force
    out = Path(args.out)

    specs = registry.selectors([group])

    # Refuse to write into directories that already hold files. save_to_disk
    # overwrites the files it writes but leaves anything else - a stale
    # metadata.json, another group's shards, a half-finished previous run - and
    # an upload of the merged directory would ship those stale files as if
    # they were part of this export. Checked for every destination before any
    # export starts, so the refusal cannot strand a partial run.
    if not force:
        occupied = []
        for spec in specs:
            destination = out if len(specs) == 1 else out / spec.name
            if destination.exists() and any(destination.iterdir()):
                occupied.append(str(destination))
        if occupied:
            shown = ", ".join(occupied[:5])
            more = f" (and {len(occupied) - 5} more)" if len(occupied) > 5 else ""
            raise TaskFileError(
                f"refusing to export into non-empty {shown}{more}; exports belong in a "
                f"fresh directory so stale files cannot ship with them. Pass --force to "
                f"overwrite in place."
            )

    for spec in specs:
        destination = out if len(specs) == 1 else out / spec.name
        export_group(spec, train, test, seed, destination)
        print(f"exported {spec.name} to {destination}")
    return 0


def _cmd_verify(args: argparse.Namespace) -> int:
    """Run the ``verify`` subcommand.

    Args:
        args: Parsed arguments.

    Returns:
        0 if every checked task recomputed, otherwise 1.

    Raises:
        TaskFileError: If the file is missing, malformed, or - under
            ``--against-registry`` - was generated against a different element
            ordering.
    """
    path = Path(args.tasks)
    against_registry: bool = args.against_registry

    report = verify_against_registry(path) if against_registry else verify_file(path)
    print(f"checked {report.checked}, passed {report.passed}, failed {report.failed}")
    for failure in report.failures:
        print(f"  {failure}", file=sys.stderr)
    return 0 if report.ok else 1


def _build_parser() -> argparse.ArgumentParser:
    """Build the argument parser.

    Returns:
        A parser whose every subcommand sets ``func`` to its handler.
    """
    parser = argparse.ArgumentParser(
        prog="gdg", description="Generate and verify group-composition benchmark tasks."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    groups = subparsers.add_parser("groups", help="list registered groups")
    groups.add_argument("--class", dest="complexity_class", choices=["tc0", "nc1"])
    groups.add_argument("--degree", type=int)
    groups.add_argument("--family")
    groups.add_argument(
        "--cohorts", action="store_true", help="show degree-matched TC0/NC1 cohorts"
    )
    groups.set_defaults(func=_cmd_groups)

    generate = subparsers.add_parser("generate", help="generate a task sweep")
    generate.add_argument(
        "--group", required=True, help="group name, 'all', 'tc0', 'nc1', or 'degree<N>'"
    )
    generate.add_argument(
        "--lengths",
        required=True,
        type=_lengths,
        help="comma-separated sequence lengths, e.g. 4,8,16,32,64",
    )
    generate.add_argument("--n", type=_positive_int, default=200, help="tasks per length")
    generate.add_argument("--seed", type=int, default=0)
    generate.add_argument(
        "--renderer", default="cycle", help=f"one of: {', '.join(available_renderers())}"
    )
    generate.add_argument(
        "--out",
        required=True,
        help="output file, or directory when the selector expands to several groups",
    )
    generate.set_defaults(func=_cmd_generate)

    verify = subparsers.add_parser("verify", help="recompute every target in a file")
    verify.add_argument("tasks")
    verify.add_argument(
        "--against-registry",
        action="store_true",
        help="also confirm the manifest's table hash against this package",
    )
    verify.set_defaults(func=_cmd_verify)

    export = subparsers.add_parser("export-hf", help="write the corpus dump layout")
    export.add_argument(
        "--group", required=True, help="group name, 'all', 'tc0', 'nc1', or 'degree<N>'"
    )
    # The published split sizes, which are 100000/20000 and not the 20000/20000
    # the v1 dataset card claimed.
    export.add_argument(
        "--train", type=_positive_int, default=100000, help="rows in the train split"
    )
    export.add_argument("--test", type=_positive_int, default=20000, help="rows in the test split")
    export.add_argument("--seed", type=int, default=0)
    export.add_argument(
        "--out",
        required=True,
        help="output directory, holding one subdirectory per group when the selector "
        "expands to several",
    )
    export.add_argument(
        "--force",
        action="store_true",
        help="export into a non-empty destination, overwriting in place; without this "
        "flag a destination already holding files is refused so stale files from an "
        "earlier run cannot ship with a fresh export",
    )
    export.set_defaults(func=_cmd_export_hf)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI.

    Args:
        argv: Argument vector, defaulting to ``sys.argv[1:]``.

    Returns:
        Process exit code: 0 success, 1 verification failure, 2 domain error.

    Raises:
        SystemExit: For a malformed argument vector, which argparse reports
            itself with usage text and status 2. Every failure this module
            detects is returned rather than raised.
    """
    parser = _build_parser()
    args = parser.parse_args(argv)
    handler: Callable[[argparse.Namespace], int] = args.func
    try:
        return handler(args)
    except (GdgError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
