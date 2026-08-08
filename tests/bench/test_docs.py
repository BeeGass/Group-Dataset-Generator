"""Guards against the documentation defects that motivated this work.

The assertions here are grounded in something checkable rather than in a
hardcoded expectation: the composition convention is verified against
``gdg.bench.compose``, the complexity-class counts against
``gdg.bench.registry``, and the project-structure tree against the filesystem.
A substring check like ``"72" in text`` would pass on any document containing
the digits 72 anywhere, so the checks below extract the specific claim and
compare it against the code.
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

DOCS = [README, HF_README]
ALL_DOCS = [README, HF_README, ARCHITECTURE]


def _doc_id(path: Path) -> str:
    return str(path.relative_to(REPO_ROOT))


def _despace(text: str) -> str:
    """Drop every space so table cells can be compared without formatting noise."""
    return re.sub(r"\s+", "", text)


def _normalize_math(text: str) -> str:
    r"""Render LaTeX thin spaces and delimiters as plain text.

    ``$(0\,1\,2)$`` and ``(0 1 2)`` are the same claim written for two
    renderers; the tests should not care which one a given file uses.
    """
    return text.replace(r"\,", " ").replace("$", "")


# ---------------------------------------------------------------------------
# Composition convention
# ---------------------------------------------------------------------------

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


@pytest.mark.parametrize("path", DOCS, ids=_doc_id)
def test_states_the_correct_convention(path: Path) -> None:
    text = path.read_text().lower()
    assert "last element listed acts on the point first" in text, (
        f"{_doc_id(path)} does not state which end of the sequence acts first"
    )


def test_documented_convention_is_the_one_the_code_implements() -> None:
    """The docs claim the last element acts first. Confirm that is still true.

    If ``compose_sequence`` ever flips, this fails alongside the doc tests
    rather than leaving the documentation quietly wrong again.
    """
    a = np.array([1, 2, 0])
    b = np.array([1, 0, 2])
    # result(x) = a(b(x)): b(0) = 1, then a(1) = 2.
    assert compose_sequence([a, b], 3).tolist()[0] == 2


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
    assert matches, f"README documents no worked-example entry for {key}"
    return matches[0]


def test_readme_worked_example_agrees_with_the_implementation() -> None:
    """The S_3 example must state what the code actually computes.

    a = [1,2,0] = (0 1 2) and b = [1,0,2] = (0 1). The two orders differ, so
    the example distinguishes this convention from its reverse; a README that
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

    text = _normalize_math(README.read_text())
    for key, perm in expected.items():
        row = _despace(_worked_example_row(text, key))
        array = "[" + ",".join(str(v) for v in perm) + "]"
        assert array in row, f"README row for {key} does not state {array}: {row}"
        assert _cycle_notation(perm) in row, (
            f"README row for {key} does not state {_cycle_notation(perm)}: {row}"
        )

    despaced = _despace(text)
    assert "a=[1,2,0]=(012)" in despaced, "README does not define a as [1,2,0] = (0 1 2)"
    assert "b=[1,0,2]=(01)" in despaced, "README does not define b as [1,0,2] = (0 1)"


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
    assert "generated on demand" in lowered, "README does not describe how v2 is produced"


DEFECTIVE_V1_GROUPS = {
    "psl2_4": "psl2_4 builds a solvable group of order 10",
    "psl2_8": "psl2_8 builds a solvable group of order 18",
    "psl2_9": "psl2_9 builds A5",
    "psl3_4": "psl3_4 builds PSL(2,7)",
}


def test_readme_documents_the_v1_psl_erratum() -> None:
    """The single most consequential thing a current v1 user needs to know."""
    text = README.read_text()
    lowered = text.lower()
    assert "known defect in v1" in lowered, "README does not flag the v1 PSL defect"

    for name in DEFECTIVE_V1_GROUPS:
        rows = [line for line in text.splitlines() if name in line and "|" in line]
        assert rows, f"README has no erratum row for {name}"
        row = _despace(_normalize_math(rows[0]))
        order = REGISTRY[name].order
        assert str(order) in row, f"erratum row for {name} omits its true order {order}: {row}"

    # Two of the four are solvable groups filed under NC1, which is what makes
    # any v1 TC0-versus-NC1 comparison unsound.
    assert "solvable groups filed under nc¹" in lowered or "solvable groups filed under nc1" in (
        lowered
    ), "README does not say two of the four are solvable groups labelled NC1"
    assert str(REGISTRY["psl2_7"].order) in text, "erratum omits the order of PSL(2,7)"
