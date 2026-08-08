"""Guards against the documentation defects that motivated this work.

The assertions here are grounded in something checkable rather than in a
hardcoded expectation: the composition convention is verified against
``gdg.bench.compose``, the complexity-class counts against
``gdg.bench.registry``, and the project-structure tree against the filesystem.
A substring check like ``"72" in text`` would pass on any document containing
the digits 72 anywhere, so the checks below extract the specific claim and
compare it against the code.

Every claim that appears in more than one document is parametrized over all of
them. A guard covering only ``README.md`` lets the published dataset card say
the opposite of the source of truth, which is how this project got here.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pytest

from gdg.bench.compose import compose_sequence
from gdg.bench.registry import REGISTRY

REPO_ROOT = Path(__file__).resolve().parents[2]
README = REPO_ROOT / "README.md"
HF_README = REPO_ROOT / "docs" / "HF_README.md"
ARCHITECTURE = REPO_ROOT / "docs" / "ARCHITECTURE.md"
CONTRIBUTING = REPO_ROOT / "docs" / "CONTRIBUTING.md"

# Documents stating the convention in full, the class counts, and the v1
# erratum: the repo README and the published dataset card.
DOCS = [README, HF_README]
# Every document a contributor or user is expected to act on. CONTRIBUTING is
# here because it tells people what code to write: it once instructed them to
# import a module that no longer exists and to register groups in a file this
# repo deleted, so following it produced a generator that could not import.
ALL_DOCS = [README, HF_README, ARCHITECTURE, CONTRIBUTING]
# Documents whose text spells out the full composition chain; ARCHITECTURE
# carries it in ASCII and was previously excluded from the formula check.
FORMULA_DOCS = [README, HF_README, ARCHITECTURE]


def _doc_id(path: Path) -> str:
    return str(path.relative_to(REPO_ROOT))


def _despace(text: str) -> str:
    """Drop every space so table cells can be compared without formatting noise."""
    return re.sub(r"\s+", "", text)


def _collapse(text: str) -> str:
    """Collapse runs of whitespace to a single space, including line breaks."""
    return re.sub(r"\s+", " ", text)


def _normalize_math(text: str) -> str:
    r"""Render LaTeX thin spaces and delimiters as plain text.

    ``$(0\,1\,2)$`` and ``(0 1 2)`` are the same claim written for two
    renderers; the tests should not care which one a given file uses.
    """
    return text.replace(r"\,", " ").replace("$", "")


def _plain(text: str) -> str:
    """Strip the notation differences between the documents.

    ``$A_5$`` and ``A5`` are the same claim, as are ``p_1`` and ``p₁``.
    """
    subscripts = str.maketrans("₀₁₂₃₄₅₆₇₈₉ₙ", "0123456789n")
    return _normalize_math(text).translate(subscripts).replace("_", "").replace("\\", "")


# ---------------------------------------------------------------------------
# Composition convention
# ---------------------------------------------------------------------------

CORRECT_GLOSS = "last element listed acts on the point first"

# Secondary guard only. A blocklist cannot catch a wrong formula spelled a new
# way, so the positive checks below are what actually pin the convention.
REVERSED_CLAIMS = [
    r"p_3 \circ p_2 \circ p_1",
    "p₃ ∘ p₂ ∘ p₁",
    "p_n \\circ \\cdots \\circ p_1",
    "First apply p₁, then p₂, then p₃",
    "First apply p_1, then p_2, then p_3",
    "right-to-left convention",
    "last element listed acts on the point last",
    "first element listed acts on the point first",
]


@pytest.mark.parametrize("path", ALL_DOCS, ids=_doc_id)
def test_no_reversed_composition_claim(path: Path) -> None:
    text = path.read_text()
    for phrase in REVERSED_CLAIMS:
        assert phrase not in text, f"{_doc_id(path)} still contains the reversed claim: {phrase}"


@pytest.mark.parametrize("path", ALL_DOCS, ids=_doc_id)
def test_states_the_correct_convention(path: Path) -> None:
    text = _collapse(path.read_text()).lower()
    assert CORRECT_GLOSS in text, (
        f"{_doc_id(path)} does not state which end of the sequence acts first"
    )


def _index_tokens(segment: str) -> list[str]:
    """Return the subscripts of the ``p`` symbols in the order they are written."""
    return re.findall(r"\bp(\d+|n)\b", _plain(segment))


def _formula_segment(text: str) -> str:
    """The composition chain, e.g. ``p_1 \\circ p_2 \\circ \\cdots \\circ p_n``.

    Also recognises the ASCII spelling ``p_1 . p_2 . ... . p_n`` that
    docs/ARCHITECTURE.md uses, so that document's chain is checked too rather
    than deliberately excluded.
    """
    for line in text.splitlines():
        if "∘" in line or "\\circ" in line:
            return line.split(",")[0]
    ascii_chain = re.search(r"`p_1( \. (?:p_\w+|\.\.\.))+`", text)
    if ascii_chain:
        return ascii_chain.group()
    raise AssertionError("no composition formula found")


def _operational_segment(text: str) -> str:
    """The operational reading, e.g. ``result(x) = p_1(p_2(...p_n(x)...))``.

    Tolerates ``\\text{result}(x)`` as well as a bare ``result(x)``.
    """
    flat = _plain(_collapse(text))
    match = re.search(r"result\}?\s*\(x\)", flat)
    assert match is not None, "no operational reading found"
    segment = flat[match.start() :]
    for terminator in (", ", "`", "**"):
        cut = segment.find(terminator, 1)
        if cut > 0:
            segment = segment[:cut]
    return segment


def _last_acts_first(perms: list[np.ndarray], degree: int) -> bool:
    """True when ``compose_sequence`` applies the final element to the point first."""
    result = compose_sequence(perms, degree)
    first, second, third = perms
    forward = first[second[third[0]]]
    backward = third[second[first[0]]]
    assert forward != backward, "the probe permutations do not distinguish the two orders"
    return bool(result[0] == forward)


def _probe_permutations() -> list[np.ndarray]:
    rng = np.random.default_rng(11)
    return [rng.permutation(5) for _ in range(3)]


@pytest.mark.parametrize("path", FORMULA_DOCS, ids=_doc_id)
def test_stated_formula_orders_the_factors_the_way_the_code_composes(path: Path) -> None:
    """The written chain must start at p_1, matching what the code computes.

    A blocklist of wrong spellings misses any new one; this reads the indices
    off the page in written order and requires them to ascend.
    """
    assert _last_acts_first(_probe_permutations(), 5), (
        "compose_sequence no longer applies the last element first"
    )

    tokens = _index_tokens(_formula_segment(path.read_text()))
    assert len(tokens) >= 3, f"{_doc_id(path)} formula lists only {tokens}"
    assert tokens[0] == "1", f"{_doc_id(path)} formula does not start at p_1: {tokens}"
    assert tokens[-1] in {"n", str(len(tokens))}, (
        f"{_doc_id(path)} formula does not end at the last factor: {tokens}"
    )
    numeric = [int(token) for token in tokens if token.isdigit()]
    assert numeric == sorted(numeric), (
        f"{_doc_id(path)} writes the factors in descending order {tokens}, which is the "
        "reversed convention"
    )


@pytest.mark.parametrize("path", ALL_DOCS, ids=_doc_id)
def test_operational_reading_nests_the_last_element_innermost(path: Path) -> None:
    """result(x) = p_1(p_2(...p_n(x)...)): the innermost factor is the last one."""
    assert _last_acts_first(_probe_permutations(), 5), (
        "compose_sequence no longer applies the last element first"
    )

    tokens = _index_tokens(_operational_segment(path.read_text()))
    assert len(tokens) >= 3, f"{_doc_id(path)} operational reading lists only {tokens}"
    assert tokens[0] == "1", f"{_doc_id(path)} applies p_{tokens[0]} outermost, expected p_1"
    assert tokens[-1] in {"n", str(len(tokens))}, (
        f"{_doc_id(path)} does not nest the final element innermost: {tokens}"
    )


def _cycle_notation(perm: list[int]) -> str:
    """Cycle notation with no spaces, e.g. ``[2, 1, 0]`` becomes ``(02)``."""
    seen: set[int] = set()
    parts: list[str] = []
    for start in range(len(perm)):
        if start in seen or perm[start] == start:
            seen.add(start)
            continue
        cycle: list[int] = []
        point = start
        while point not in seen:
            seen.add(point)
            cycle.append(point)
            point = perm[point]
        parts.append("(" + "".join(str(p) for p in cycle) + ")")
    return "".join(parts) or "()"


def _worked_example_row(text: str, key: str) -> str:
    """Return the table row or list item documenting ``compose(key)``."""
    wanted = _despace(key)
    matches = [
        line
        for line in text.splitlines()
        if wanted in _despace(line) and line.lstrip().startswith(("|", "-", "*"))
    ]
    assert matches, f"the document has no worked-example entry for {key}"
    return matches[0]


@pytest.mark.parametrize("path", DOCS, ids=_doc_id)
def test_worked_example_agrees_with_the_implementation(path: Path) -> None:
    """The S_3 example must state what the code actually computes.

    a = [1,2,0] = (0 1 2) and b = [1,0,2] = (0 1). The two orders differ, so
    the example distinguishes this convention from its reverse; a document that
    swapped the two results would fail here.
    """
    a = np.array([1, 2, 0])
    b = np.array([1, 0, 2])
    expected = {
        "[a, b]": compose_sequence([a, b], 3).tolist(),
        "[b, a]": compose_sequence([b, a], 3).tolist(),
    }
    assert expected["[a, b]"] != expected["[b, a]"], (
        "the example no longer distinguishes the orders"
    )

    text = _normalize_math(path.read_text())
    for key, perm in expected.items():
        row = _despace(_worked_example_row(text, key))
        array = "[" + ",".join(str(v) for v in perm) + "]"
        assert array in row, f"{_doc_id(path)} row for {key} does not state {array}: {row}"
        assert _cycle_notation(perm) in row, (
            f"{_doc_id(path)} row for {key} does not state {_cycle_notation(perm)}: {row}"
        )

    despaced = _despace(text)
    assert "a=[1,2,0]=(012)" in despaced, f"{_doc_id(path)} does not define a as [1,2,0] = (0 1 2)"
    assert "b=[1,0,2]=(01)" in despaced, f"{_doc_id(path)} does not define b as [1,0,2] = (0 1)"


# ---------------------------------------------------------------------------
# Complexity-class counts
# ---------------------------------------------------------------------------

_COUNT_CLAIMS = (
    re.compile(r"-\s*(\d+)\s+Groups\b"),
    re.compile(r"\((\d+)\s+total\)"),
    re.compile(r"\b(\d+)\s+(?:non-)?solvable\s+groups\b", re.IGNORECASE),
)


def _class_counts(text: str) -> tuple[list[int], list[int]]:
    """Extract every counted claim about the TC0 and NC1 classes."""
    solvable: list[int] = []
    non_solvable: list[int] = []
    for line in text.splitlines():
        lowered = line.lower()
        if "non-solvable" in lowered or "nc¹" in lowered or "nc1" in lowered:
            bucket = non_solvable
        elif "solvable" in lowered or "tc⁰" in lowered or "tc0" in lowered:
            bucket = solvable
        else:
            continue
        for pattern in _COUNT_CLAIMS:
            bucket.extend(int(match.group(1)) for match in pattern.finditer(line))
    return solvable, non_solvable


@pytest.mark.parametrize("path", DOCS, ids=_doc_id)
def test_complexity_counts_match_the_registry(path: Path) -> None:
    expected_solvable = sum(1 for spec in REGISTRY.values() if spec.solvable)
    expected_non_solvable = sum(1 for spec in REGISTRY.values() if not spec.solvable)
    assert (expected_solvable, expected_non_solvable) == (72, 22)

    solvable, non_solvable = _class_counts(path.read_text())
    assert len(solvable) >= 2, f"{_doc_id(path)} makes no counted claim about the solvable class"
    assert len(non_solvable) >= 2, (
        f"{_doc_id(path)} makes no counted claim about the non-solvable class"
    )
    assert set(solvable) == {expected_solvable}, (
        f"{_doc_id(path)} states solvable counts {sorted(set(solvable))}, "
        f"registry has {expected_solvable}"
    )
    assert set(non_solvable) == {expected_non_solvable}, (
        f"{_doc_id(path)} states non-solvable counts {sorted(set(non_solvable))}, "
        f"registry has {expected_non_solvable}"
    )


@pytest.mark.parametrize("path", DOCS, ids=_doc_id)
def test_stale_class_headings_are_gone(path: Path) -> None:
    text = path.read_text()
    stale = [
        "TC⁰ (Solvable) - 58",
        "NC¹ (Non-Solvable) - 36",
        "TC⁰ Groups (58 total)",
        "NC¹ Groups (36 total)",
        "TC⁰ Groups (Solvable) - 58",
        "NC¹ Groups (Non-Solvable) - 36",
    ]
    for wrong in stale:
        assert wrong not in text, f"{_doc_id(path)} still claims {wrong}"


# ---------------------------------------------------------------------------
# Project structure
# ---------------------------------------------------------------------------

DELETED_REFERENCES = [
    "generate_all.py",
    "base_generator.py",
    "BaseGroupGenerator",
    "test_generate.py",
]


@pytest.mark.parametrize("path", ALL_DOCS, ids=_doc_id)
def test_docs_do_not_reference_deleted_files(path: Path) -> None:
    text = path.read_text()
    for name in DELETED_REFERENCES:
        assert name not in text, f"{_doc_id(path)} references {name}, which does not exist"


_TREE_ENTRY = re.compile(r"^(?P<indent>[│ ]*)(?:├── |└── )(?P<name>\S+)")


def _tree_paths(text: str) -> list[tuple[str, str]]:
    """Reconstruct the repo-relative paths listed in the project-structure tree."""
    block = re.search(r"```\n(Group-Dataset-Generator/.*?)```", text, re.S)
    assert block is not None, "no project-structure tree found"
    stack: dict[int, str] = {}
    paths: list[tuple[str, str]] = []
    for line in block.group(1).splitlines():
        match = _TREE_ENTRY.match(line)
        if match is None:
            continue
        depth = len(match.group("indent")) // 4
        stack[depth] = match.group("name").rstrip("/")
        paths.append(("/".join(stack[level] for level in range(depth + 1)), line))
    return paths


@pytest.mark.parametrize("path", [README, ARCHITECTURE], ids=_doc_id)
def test_project_structure_lists_only_paths_that_exist(path: Path) -> None:
    entries = _tree_paths(path.read_text())
    assert len(entries) >= 10, f"parsed only {len(entries)} tree entries; the parser is broken"
    missing = [
        entry
        for entry, line in entries
        if "git-ignored" not in line and not (REPO_ROOT / entry).exists()
    ]
    assert not missing, f"{_doc_id(path)} lists paths that do not exist: {missing}"


def _documented_modules() -> list[str]:
    """Every ``gdg`` module a structure tree is expected to name.

    ``__init__.py`` files carry no behaviour worth advertising, and a
    leading-underscore module is private by convention, so neither is required.
    Everything else is public surface: if it is not in the tree, a reader has no
    way to learn it exists.
    """
    modules = [
        str(source.relative_to(REPO_ROOT))
        for source in sorted((REPO_ROOT / "gdg").rglob("*.py"))
        if source.name != "__init__.py" and not source.name.startswith("_")
    ]
    assert len(modules) >= 20, f"found only {len(modules)} gdg modules; the glob is broken"
    return modules


@pytest.mark.parametrize("path", [README, ARCHITECTURE], ids=_doc_id)
def test_project_structure_lists_every_module(path: Path) -> None:
    """The reverse direction, which the check above cannot see.

    ``test_project_structure_lists_only_paths_that_exist`` verifies that every
    path *written down* exists. That is one-directional: a module absent from
    the tree is invisible to it, and three were. README omitted ``gdg/cli.py``,
    and both trees omitted ``gdg/bench/generate.py``, ``gdg/bench/verify.py``
    and ``gdg/bench/export_hf.py`` - the last of which had been added only one
    commit earlier, which is exactly how a tree rots.

    Directories are not treated as covering their contents. Collapsing
    ``render/`` to a single line would re-open the same hole one level down,
    so the renderers are enumerated too.
    """
    listed = {entry for entry, _ in _tree_paths(path.read_text())}
    undocumented = [module for module in _documented_modules() if module not in listed]
    assert not undocumented, (
        f"{_doc_id(path)} project-structure tree omits {undocumented}; every public gdg "
        f"module belongs in it"
    )


def test_readme_documents_the_cli_not_a_module_path() -> None:
    text = README.read_text()
    for command in ["gdg groups", "gdg generate", "gdg verify"]:
        assert command in text, f"README does not document `{command}`"


# ---------------------------------------------------------------------------
# Dataset versioning and the v1 erratum
# ---------------------------------------------------------------------------


def test_readme_documents_dataset_versioning() -> None:
    text = README.read_text()
    lowered = text.lower()
    assert "## dataset versions" in lowered, "README has no dataset-versions section"
    assert "frozen" in lowered, "README does not say v1 is frozen"
    assert "v1" in lowered and "v2" in lowered
    assert "878908af" in text, "README does not pin v1's Hub revision"
    assert "the published dataset" in lowered, "README does not say v2 is what is published"
    assert "reproducible per item" in lowered, "README does not describe how v2 is produced"


# The values below are what v1 ACTUALLY CONTAINS. They are fixed historical
# facts about the published data, not properties of the current code, so they
# are literals on purpose. Do not "correct" them to the registry values now
# that the generators are fixed: the discrepancy is the whole point.
V1_ACTUAL = {
    "psl2_4": (10, "solvablegroup"),
    "psl2_8": (18, "solvablegroup"),
    "psl2_9": (60, "A5"),
    "psl3_4": (168, "PSL(2,7)"),
}
V1_INTENDED = {
    "psl2_4": "PSL(2,4)",
    "psl2_8": "PSL(2,8)",
    "psl2_9": "PSL(2,9)",
    "psl3_4": "PSL(3,4)",
}

_ERRATUM_HEADING = re.compile(r"(?im)^#{2,4} .*\b(errata|known defect)\b")


def _cells(row: str) -> list[str]:
    return [cell.strip() for cell in row.strip().strip("|").split("|")]


def _erratum_row(text: str, name: str) -> list[str]:
    rows = [line for line in text.splitlines() if name in line and "|" in line]
    assert rows, f"no erratum row for {name}"
    cells = _cells(rows[0])
    assert len(cells) >= 3, f"erratum row for {name} does not have three columns: {rows[0]}"
    return cells


@pytest.mark.parametrize("path", DOCS, ids=_doc_id)
def test_documents_the_v1_psl_erratum(path: Path) -> None:
    """The single most consequential thing a current v1 user needs to know.

    Both columns are checked separately. Asserting only the intended order lets
    the "as published" column say anything at all, and the two columns share
    digits (60 is a substring of 360), so each match is anchored on ``order``.
    """
    text = path.read_text()
    lowered = _collapse(text).lower()
    assert _ERRATUM_HEADING.search(text), f"{_doc_id(path)} has no erratum section"

    for name, (actual_order, actual_name) in V1_ACTUAL.items():
        _, intended, published = _erratum_row(text, name)[:3]
        intended_order = REGISTRY[name].order
        assert intended_order != actual_order, "the erratum no longer describes a discrepancy"

        assert re.search(rf"order\s*{intended_order}\b", intended), (
            f"{_doc_id(path)}: {name} should-be column omits its true order "
            f"{intended_order}: {intended!r}"
        )
        assert V1_INTENDED[name] in _despace(_plain(intended)), (
            f"{_doc_id(path)}: {name} should-be column does not name {V1_INTENDED[name]}: "
            f"{intended!r}"
        )
        assert re.search(rf"order\s*{actual_order}\b", published), (
            f"{_doc_id(path)}: {name} as-published column omits the order it really has "
            f"({actual_order}): {published!r}"
        )
        assert actual_name in _despace(_plain(published)), (
            f"{_doc_id(path)}: {name} as-published column does not identify it as "
            f"{actual_name}: {published!r}"
        )

    assert "solvable groups filed under nc" in lowered, (
        f"{_doc_id(path)} does not say two of the four are solvable groups labelled NC1"
    )
    assert str(REGISTRY["psl2_7"].order) in text, f"{_doc_id(path)} erratum omits PSL(2,7)'s order"


# The v1 quaternion defect is a NAME discrepancy at an unchanged order: the
# published q8/q16/q32 tables satisfy b^2 = 1 and are the dihedral groups
# D4/D8/D16 in their regular representations (2^(k-1) + 1 involutions each,
# where Q_{2^k} must have exactly one). The order-based guard used for the PSL
# rows cannot express this, so these rows are checked by group NAME on both
# columns, anchored on the involution language that separates the two families.
V1_QUATERNION_ACTUAL = {
    "q8": ("D4", "five involutions"),
    "q16": ("D8", "nine involutions"),
    "q32": ("D16", "seventeen involutions"),
}
V1_QUATERNION_INTENDED = {"q8": "Q8", "q16": "Q16", "q32": "Q32"}


@pytest.mark.parametrize("path", DOCS, ids=_doc_id)
def test_documents_the_v1_quaternion_erratum(path: Path) -> None:
    """v1 published q8/q16/q32 are dihedral; a v1 user has to be told.

    Both columns are checked separately, like the PSL erratum above. The
    intended column must name the quaternion group and its true order; the
    as-published column must name the dihedral group it actually contains and
    its involution count, because the involution count is the invariant that
    distinguishes them (the orders are deliberately equal).
    """
    text = path.read_text()
    assert _ERRATUM_HEADING.search(text), f"{_doc_id(path)} has no erratum section"

    for name, (actual_name, involutions) in V1_QUATERNION_ACTUAL.items():
        _, intended, published = _erratum_row(text, name)[:3]
        intended_order = REGISTRY[name].order

        assert re.search(rf"order\s*{intended_order}\b", intended), (
            f"{_doc_id(path)}: {name} should-be column omits its order "
            f"{intended_order}: {intended!r}"
        )
        assert V1_QUATERNION_INTENDED[name] in _despace(_plain(intended)), (
            f"{_doc_id(path)}: {name} should-be column does not name "
            f"{V1_QUATERNION_INTENDED[name]}: {intended!r}"
        )
        assert "exactly one involution" in intended, (
            f"{_doc_id(path)}: {name} should-be column omits the discriminating "
            f"invariant (exactly one involution): {intended!r}"
        )
        assert re.search(rf"\b{actual_name}\b", _plain(published)), (
            f"{_doc_id(path)}: {name} as-published column does not identify it as "
            f"{actual_name}: {published!r}"
        )
        assert involutions in published, (
            f"{_doc_id(path)}: {name} as-published column omits its involution count "
            f"({involutions}): {published!r}"
        )

    lowered = _collapse(text).lower()
    assert "void by design" in lowered, (
        f"{_doc_id(path)} does not say v1 quaternion targets are void by design"
    )


def _lists_the_nc1_psl_family(line: str) -> bool:
    """True for an inventory line enumerating the non-solvable PSL(3, .) groups."""
    bare = line.replace("\\text{", "").replace("{", "").replace("}", "").replace("$", "")
    bare = bare.replace(" ", "")
    return "PSL(3,5)" in bare or "PSL(3,q)" in bare


@pytest.mark.parametrize("path", DOCS, ids=_doc_id)
def test_nc1_psl_inventory_points_at_the_erratum(path: Path) -> None:
    """A reader browsing the NC1 inventory must be sent to the erratum.

    The inventory is where someone picks groups for a TC0-versus-NC1 run, and
    four of the ten PSL entries are unusable in v1.
    """
    entries = [line for line in path.read_text().splitlines() if _lists_the_nc1_psl_family(line)]
    assert entries, f"{_doc_id(path)} has no NC1 PSL inventory entry"
    for line in entries:
        assert re.search(r"errat|defect", line, re.IGNORECASE), (
            f"{_doc_id(path)} lists the NC1 PSL groups without pointing at the erratum: {line}"
        )

    assert "Simple groups (PSL(2,4) ≅ A5)" not in path.read_text(), (
        f"{_doc_id(path)} still claims PSL(2,4) is A5; as published it is a group of order 10"
    )
