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

The eight prime-`q` PSL entries below exist for one specific reason: to guard
the `if n == 1:` branch in `generate_psl2_matrices` and `generate_psl3_matrices`.
Those two functions carry a corrected transvection generating set for `n > 1`
and today's original generating set for `n == 1`, and the split is deliberate --
`n == 1` is the ordering that published targets for every prime-`q` PSL group
are indices into. The two branches look redundant and invite being collapsed
into one. Collapsing them silently renumbers seven of these eight groups. These
hashes are what turns that from a silent data corruption into a test failure,
so every prime-`q` PSL group is pinned, not just a sample.

That was verified by mutation, not assumed: forcing the `n > 1` branch to run
for `n == 1` fails psl2_3, psl2_5, psl2_7, psl2_11, psl3_2, psl3_3 and psl3_5,
and leaves f20, f21 and m11 passing. psl2_2 is the one exception and the note on
its entry explains why.

The four prime-power PSL entries (psl2_4, psl2_8, psl2_9, psl3_4) guard the
other branch, and only that branch: the mutation above does not touch them.
Reversing the `nonzero` coefficient list in the `n > 1` path -- a change that
leaves every group order intact and so slips past
tests/generators/test_psl_orders.py -- fails all four and leaves the eight
prime-`q` entries passing. Read their per-entry notes before acting on a
failure: they are pinned differently from everything else here.
"""

import hashlib
import json

import pytest

from gdg.generators.frobenius import FrobeniusGroupGenerator
from gdg.generators.mathieu import MathieuGroupGenerator
from gdg.generators.psl import PSLGroupGenerator
from gdg.generators.quaternion import QuaternionGroupGenerator

# (name, factory, expected sha256 of the element table, group order, degree)
#
# Two derivation rules are in play here, and which one an entry was pinned under
# decides what a failure on it means.
#
# PUBLISHED-VERIFIED -- every entry except the four named below. Derived by
# building the group at HEAD and then confirming the element list matches the
# published `data/<name>/metadata.json` `permutation_map` element-for-element,
# so the hash pins the *published* ordering rather than merely whatever the code
# happened to produce. A failure means published targets are now wrong.
#
# CURRENT-BEHAVIOUR-ONLY -- psl2_4, psl2_8, psl2_9, psl3_4, and the three
# quaternion groups q8, q16, q32. Task 5 corrected the PSL generating set, and
# the 2026-08 audit fix corrected the quaternion twist (the shipped generator
# satisfied b^2 = 1 and enumerated D4/D8/D16), so v1 published data for all
# seven is void by design and checking them against it would fail, correctly.
# Their hashes were derived from HEAD alone and pin nothing but today's
# ordering. Each entry repeats this. Do not read a failure on one of them as
# "the published map was right" -- there is no published map for them worth
# reconciling with until they are regenerated.
#
# The quaternion entries are not set-materialised (their ordering is loop
# order, not set-iteration order), but they are pinned here for the same
# reason as the repaired PSL groups: they are the other family whose v2
# tables replace defective published data, and these hashes are the public
# contract v2 targets will index into.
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
    # 95040 elements, about 0.4s to build, so size was never a reason to leave
    # it out. 120000 published m12 rows are indices into this ordering and
    # nothing else in the suite guards it: m12 appears in no parametrize list in
    # tests/bench/test_published_split.py either. Verified by mutation, not
    # assumed: swapping the order of gen_b and gen_c in MathieuGroupGenerator --
    # still M12, still 95040 elements, just a different insertion sequence --
    # fails this entry and no other.
    (
        "m12",
        lambda: MathieuGroupGenerator(n=12),
        "39169e8d571c73a330ec50d119f6682c1c1fcedc6028bbf3ecd9d9038bb8d83e",
        95040,
        12,
    ),
    # Caveat, measured rather than assumed: this entry pins psl2_2's element
    # set but NOT its ordering. With 6 elements of degree 3 the CPython set
    # lands in a 32-slot table with no collisions, so iteration order is
    # hash(tuple) & 31 and is independent of insertion order -- inserting these
    # 6 tuples in 200 different orders yields one single iteration order. Under
    # the branch-collapse mutation every other prime-`q` PSL entry below changes
    # hash and this one does not. Keep it (it still catches any change to the
    # element set) but do not count it as cover for the n == 1 branch at q = 2.
    (
        "psl2_2",
        lambda: PSLGroupGenerator(dim=2, p=2, n=1),
        "d61844ee6897baa45e1de39937be4b1fe7a6fec14c976a1e3c7720c3b0e281be",
        6,
        3,
    ),
    (
        "psl2_3",
        lambda: PSLGroupGenerator(dim=2, p=3, n=1),
        "c52b4bcb1ba0c5587acaf1f2500c2ec9e7ef3f88a05398a23e2b7ea7a5a0ddb1",
        12,
        4,
    ),
    # CURRENT-BEHAVIOUR-ONLY, not published-verified: psl2_4's v1 ordering came
    # from the defective pre-Task-5 generating set that closed up at 10 elements
    # instead of 60, so the published permutation_map is void and this hash
    # pins today's `n > 1` ordering alone.
    (
        "psl2_4",
        lambda: PSLGroupGenerator(dim=2, p=2, n=2),
        "1bb6d63444512588a62bbcca40c5b02b6592e1b26d618b1dfd3e888e6cba0b0a",
        60,
        5,
    ),
    (
        "psl2_5",
        lambda: PSLGroupGenerator(dim=2, p=5, n=1),
        "ef3755ce700ee420854433ef58b619cbb72b93479260df75198ec8358948ce07",
        60,
        6,
    ),
    (
        "psl2_7",
        lambda: PSLGroupGenerator(dim=2, p=7, n=1),
        "b9d2d22b37c88054436758276f6790b0e24808765171b81a6a78611a61b04de6",
        168,
        8,
    ),
    # CURRENT-BEHAVIOUR-ONLY, not published-verified: psl2_8 closed up at 18
    # elements instead of 504 before Task 5, so its published permutation_map is
    # void and this hash pins today's `n > 1` ordering alone.
    (
        "psl2_8",
        lambda: PSLGroupGenerator(dim=2, p=2, n=3),
        "6fedbed1f382df2ece270248b4e66d9f218622015008ab2edb7643a1694b2cb4",
        504,
        9,
    ),
    # CURRENT-BEHAVIOUR-ONLY, not published-verified: psl2_9 closed up at 60
    # elements instead of 360 before Task 5, so its published permutation_map is
    # void and this hash pins today's `n > 1` ordering alone.
    (
        "psl2_9",
        lambda: PSLGroupGenerator(dim=2, p=3, n=2),
        "d4116985c07e322d5e68248be1c4a7389b25fb37582fa117e970a437f8591b00",
        360,
        10,
    ),
    (
        "psl2_11",
        lambda: PSLGroupGenerator(dim=2, p=11, n=1),
        "b79c079c5374692be40955ec3ea8a41f017bc4ad19926f8c904ef53c525aaee4",
        660,
        12,
    ),
    # PSLGroupGenerator.generate_group special-cases dim=3, p=2, n=1 and
    # delegates to PSL(2,7), so psl3_2 shares psl2_7's element table and hash by
    # construction. The published metadata.json for the two groups agrees, so
    # this duplicate is the published ordering, not a copy-paste slip.
    (
        "psl3_2",
        lambda: PSLGroupGenerator(dim=3, p=2, n=1),
        "b9d2d22b37c88054436758276f6790b0e24808765171b81a6a78611a61b04de6",
        168,
        8,
    ),
    (
        "psl3_3",
        lambda: PSLGroupGenerator(dim=3, p=3, n=1),
        "7e70da5ce1f85cee5d0df464e5efedd9c21adb3c44150f3c130ef271f6e96fec",
        5616,
        13,
    ),
    # CURRENT-BEHAVIOUR-ONLY, not published-verified: psl3_4 closed up at
    # exactly |PSL(3,2)| = 168 elements instead of 20160 before Task 5 -- the
    # largest data change in the branch -- so its published permutation_map is
    # void and this hash pins today's `n > 1` ordering alone.
    (
        "psl3_4",
        lambda: PSLGroupGenerator(dim=3, p=2, n=2),
        "4123f0f87cefb77bd8431cb28b6bcb79bdbf6f1fa559a5b48b52cc33df5a0c1f",
        20160,
        21,
    ),
    # 372000 elements, about 3s to build. Deliberately not marked slow: this is
    # the only guard on generate_psl3_matrices' n == 1 branch for q > 2, and a
    # guard that a fast suite skips is not a guard.
    (
        "psl3_5",
        lambda: PSLGroupGenerator(dim=3, p=5, n=1),
        "437fbc2d511eeae4552e5a6ac9d2ea7d6cbef768548952492782bb5a88455e49",
        372000,
        31,
    ),
    # CURRENT-BEHAVIOUR-ONLY: the corrected quaternion tables (see the module
    # docstring). v1 published q8/q16/q32 permutation_maps hold D4/D8/D16 and
    # are void by design; these hashes pin the true Q_{2^k} orderings that v2
    # targets will be indices into. tests/generators/test_quaternion.py pins
    # the invariant (exactly one involution) that separates them from v1.
    (
        "q8",
        lambda: QuaternionGroupGenerator(k=3),
        "6f10a8ad29c00987c1b909f0ff517ac1fadf6f12c424f3a9a7053e2656758396",
        8,
        8,
    ),
    (
        "q16",
        lambda: QuaternionGroupGenerator(k=4),
        "f51a558797f275a7a8fba0b6e0509974a42f22aca2ecda7648b8653b8a21b8be",
        16,
        16,
    ),
    (
        "q32",
        lambda: QuaternionGroupGenerator(k=5),
        "1de5e7aa189d94a99c5b874e0912351d58fda5b147cf3fbe0299e8bf64708f1b",
        32,
        32,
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
