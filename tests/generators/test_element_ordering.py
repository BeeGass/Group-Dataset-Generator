"""Golden hashes pinning element ordering for the set-materialised families.

`frobenius`, `mathieu`, and `psl` build their element list from a Python set, so
the published element indices are set-iteration order over the elements
discovered by breadth-first expansion -- not BFS discovery order itself. That
order is reproducible, because it depends only on the insertion sequence and on
integer hashing, which PYTHONHASHSEED does not randomise. It is also fragile:
replacing the set with an ordered structure, sorting the result, or changing the
insertion sequence all silently renumber every element.

A failure here means element ordering changed and every published target for
that group is now wrong. This is NOT a test to update with the newly printed
hash. Revert the change that altered enumeration instead.

The encoding matches what `gdg/bench/groups.py` computes:

    hashlib.sha256(
        json.dumps(table, separators=(",", ":")).encode("utf-8")
    ).hexdigest()

where `table` is the element list as `list[list[int]]` in index order.
"""

import hashlib
import json

import pytest

from gdg.generators.frobenius import FrobeniusGroupGenerator
from gdg.generators.mathieu import MathieuGroupGenerator
from gdg.generators.psl import PSLGroupGenerator

# (name, factory, expected sha256 of the element table, group order, degree)
# m12 and psl3_* are deliberately omitted: they are large, and these five cover
# every set-materialised code path.
CASES = [
    (
        "f20",
        lambda: FrobeniusGroupGenerator(n=20),
        "125f766a0d690111a90fdda27b2b549697ee277b488aa8b1f3ce512d300dadf0",
        20,
        5,
    ),
    (
        "f21",
        lambda: FrobeniusGroupGenerator(n=21),
        "8419248db84c2cf7647a0b6febb442353cb159f8e204eaeb710c428bdbae8ca1",
        21,
        7,
    ),
    (
        "m11",
        lambda: MathieuGroupGenerator(n=11),
        "990ec04f0796e83242ade82d50e4ef32622c62ffc3ca0f2ab328f81d34e40007",
        7920,
        11,
    ),
    (
        "psl2_7",
        lambda: PSLGroupGenerator(dim=2, p=7, n=1),
        "b9d2d22b37c88054436758276f6790b0e24808765171b81a6a78611a61b04de6",
        168,
        8,
    ),
    (
        "psl2_11",
        lambda: PSLGroupGenerator(dim=2, p=11, n=1),
        "b79c079c5374692be40955ec3ea8a41f017bc4ad19926f8c904ef53c525aaee4",
        660,
        12,
    ),
]


def element_table_hash(elements):
    """Hash an element list exactly as the benchmark core does.

    Args:
        elements: Group elements in canonical order.

    Returns:
        The hex sha256 digest of the compact JSON element table.
    """
    table = [[int(x) for x in perm] for perm in elements]
    payload = json.dumps(table, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


@pytest.mark.parametrize(
    ("name", "factory", "expected_hash", "expected_order", "expected_degree"),
    CASES,
    ids=[case[0] for case in CASES],
)
def test_element_ordering_is_unchanged(
    name, factory, expected_hash, expected_order, expected_degree
):
    """Pin the exact element table, so ordering drift fails here immediately."""
    elements = factory().generate_group()

    assert len(elements) == expected_order, (
        f"{name}: group order changed from {expected_order} to {len(elements)}"
    )
    assert len(elements[0]) == expected_degree, (
        f"{name}: degree changed from {expected_degree} to {len(elements[0])}"
    )
    assert element_table_hash(elements) == expected_hash, (
        f"{name}: element ordering changed. Every published target for this "
        "group is an index into this list and is now wrong. Do not update this "
        "hash -- revert the change to element enumeration."
    )
