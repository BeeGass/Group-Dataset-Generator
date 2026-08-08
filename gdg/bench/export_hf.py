"""HuggingFace corpus export.

The second serializer on the benchmark core. Emits the same six-column layout as
the published v1 corpus so existing consumers keep working, while sharing one
sampler and one composer with :mod:`gdg.bench.generate`. There is no second
pipeline here: the only thing this module owns is the shape of the output.

Train and test rows come from separate RNG streams, distinguished by a split
term in the seed derivation, so the two splits do not coincide. Within a split
each row is seeded from ``(schema, split, group, index, seed)`` alone, so a row
is regenerable in isolation and does not move when the export around it changes
size.

``metadata.json`` is written with compact separators. The published files use
``json.dump(..., indent=2)``, which puts every integer of every permutation on
its own line and is most of why they total 200 MB; the compact form carries the
same information in roughly a third of the bytes.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import TypedDict

import numpy as np
from datasets import Dataset, DatasetDict

from gdg import __version__
from gdg.bench import TASK_SCHEMA
from gdg.bench.compose import compose_sequence
from gdg.bench.groups import build_elements, element_index_map
from gdg.bench.registry import GroupSpec
from gdg.bench.sampling import item_rng
from gdg.bench.table import find_index

__all__ = ["ExportMetadata", "export_group"]

# The published corpus draws sequence lengths uniformly from this closed range.
_MIN_LENGTH = 3
_MAX_LENGTH = 1024

# Stated in the metadata so the artifact is self-describing, and worded from
# gdg.bench.compose, which is the only definition of the convention.
_COMPOSITION = (
    "For input [p_1, ..., p_n] the target is p_1 . p_2 . ... . p_n, so "
    "result(x) = p_1(p_2(...p_n(x)...)). The LAST element listed acts on "
    "the point first."
)


class ExportMetadata(TypedDict):
    """The ``metadata.json`` written beside each exported ``DatasetDict``.

    Every field published v1 carries is present, so a v1 consumer keeps
    working. The rest are additions, and each closes a gap v1 had:
    ``complexity_class`` is the machine-readable TC0/NC1 marker whose absence
    left a directory prefix as the only in-data record of a group's class;
    ``composition`` states the convention the targets were computed under
    instead of leaving it to a document that can drift; and ``gdg_version``
    names the producer, which is the field that makes such a drift traceable
    after the fact.

    Attributes:
        group_type: Family name, e.g. ``"symmetric"``.
        group_name: Registry group name, e.g. ``"s5"``.
        group_parameters: The family's parameters, e.g. ``{"n": 5}``.
        group_order: Number of elements in the group.
        group_degree: Number of points the group acts on.
        solvable: Whether the group is solvable.
        complexity_class: ``"tc0"`` if solvable, otherwise ``"nc1"``.
        num_train_samples: Rows in the train split.
        num_test_samples: Rows in the test split.
        min_seq_length: Smallest sequence length that can be drawn.
        max_seq_length: Largest sequence length that can be drawn, inclusive.
        seed: The master seed the rows were derived from.
        composition: The composition convention, in prose.
        gdg_version: Version of this package that produced the export.
        permutation_map: Element index, as a decimal string, to one-line
            notation. Every ``target`` is a key of this mapping.
    """

    group_type: str
    group_name: str
    group_parameters: dict[str, int]
    group_order: int
    group_degree: int
    solvable: bool
    complexity_class: str
    num_train_samples: int
    num_test_samples: int
    min_seq_length: int
    max_seq_length: int
    seed: int
    composition: str
    gdg_version: str
    permutation_map: dict[str, list[int]]


def _build_split(
    spec: GroupSpec,
    elements: list[np.ndarray],
    index_of: dict[tuple[int, ...], int],
    split: str,
    count: int,
    seed: int,
) -> dict[str, list[str] | list[int]]:
    """Sample and compose one split's rows.

    Args:
        spec: The group being exported.
        elements: Its elements in canonical order.
        index_of: The reverse lookup from permutation to index.
        split: ``"train"`` or ``"test"``. Enters the seed derivation, which is
            what keeps the two splits from drawing the same rows.
        count: Number of rows to produce.
        seed: Master seed.

    Returns:
        The published six columns, in row order:

        ``input_sequence``
            Space-separated element indices, one string per row.
        ``target``
            The composed element's index, as a decimal string rather than an
            integer, because it indexes ``permutation_map``, whose JSON keys are
            strings. Published v1 types it that way and consumers parse it that
            way.
        ``sequence_length``
            Number of indices in the row's input sequence.
        ``group_degree``, ``group_order``, ``group_type``
            Constant per group, repeated per row, as published.

    Raises:
        GroupNotClosedError: If a composition escapes the element set.
    """
    sequences: list[str] = []
    targets: list[str] = []
    lengths: list[int] = []

    for position in range(count):
        # Seeded per row, not per split and not per export: nothing here may
        # depend on the rows, the splits or the groups that came before.
        rng = item_rng(f"{TASK_SCHEMA}|hf|{split}", spec.name, 0, position, seed)
        length = int(rng.integers(_MIN_LENGTH, _MAX_LENGTH + 1))
        ids = [int(x) for x in rng.integers(0, spec.order, size=length, dtype="int64")]
        product = compose_sequence([elements[i] for i in ids], spec.degree)

        sequences.append(" ".join(str(i) for i in ids))
        # find_index rather than a direct lookup: a product outside the table
        # means the group failed to enumerate, and a bare KeyError carrying only
        # a tuple names neither the group nor the problem - and escapes the
        # CLI's error boundary as a traceback.
        targets.append(str(find_index(index_of, product, spec.name)))
        lengths.append(length)

    return {
        "input_sequence": sequences,
        "target": targets,
        "sequence_length": lengths,
        "group_degree": [spec.degree] * count,
        "group_order": [spec.order] * count,
        "group_type": [spec.family] * count,
    }


def export_group(
    spec: GroupSpec, train: int, test: int, seed: int, out_dir: Path
) -> ExportMetadata:
    """Write one group's corpus dump to disk.

    Args:
        spec: The group to export.
        train: Number of training rows.
        test: Number of test rows.
        seed: Master seed.
        out_dir: Destination directory, created with its parents if absent.

    Returns:
        The metadata that was written alongside the dataset.

    Raises:
        UnknownGroupError: If the group's family has no registered generator.
        GroupNotClosedError: If a composition escapes the element set.
        OSError: If the destination cannot be created or written.
    """
    out_dir.mkdir(parents=True, exist_ok=True)

    # Built once and shared by both splits: element_index_map is O(order) and
    # the two splits index the same table.
    elements = build_elements(spec)
    index_of = element_index_map(elements)

    bundle = DatasetDict(
        {
            "train": Dataset.from_dict(
                _build_split(spec, elements, index_of, "train", train, seed)
            ),
            "test": Dataset.from_dict(_build_split(spec, elements, index_of, "test", test, seed)),
        }
    )
    bundle.save_to_disk(str(out_dir))

    metadata: ExportMetadata = {
        "group_type": spec.family,
        "group_name": spec.name,
        "group_parameters": dict(spec.params),
        "group_order": spec.order,
        "group_degree": spec.degree,
        "solvable": spec.solvable,
        "complexity_class": spec.complexity_class,
        "num_train_samples": train,
        "num_test_samples": test,
        "min_seq_length": _MIN_LENGTH,
        "max_seq_length": _MAX_LENGTH,
        "seed": seed,
        "composition": _COMPOSITION,
        "gdg_version": __version__,
        "permutation_map": {str(i): [int(x) for x in perm] for i, perm in enumerate(elements)},
    }
    # Written last, so that its presence means the dataset beside it is
    # complete. A save that fails partway leaves no metadata claiming rows that
    # were never written.
    (out_dir / "metadata.json").write_text(json.dumps(metadata, separators=(",", ":")) + "\n")
    return metadata
