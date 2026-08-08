"""The handover pack must be present, documented, and never self-executing.

Every artifact in ``scripts/hf_handover`` is *prepared* work: it describes
changes to the published ``BeeGass/Group-Theory-Collection`` dataset that a
human runs later, deliberately. Two of those changes are destructive and
irreversible in practice, so the tests below treat "refuses to act by default"
as a correctness property, not a nicety. ``test_scripts_dry_run_by_default``
actually executes each script with no arguments and asserts it exits without
reaching its ``hf`` calls.
"""

import stat
import subprocess
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
PACK = _REPO_ROOT / "scripts" / "hf_handover"
SCRIPTS = ["dedupe_tc0_nc1.sh", "delete_loading_script.sh"]

# The seven configs whose data does not match the group their name claims:
# four PSL configs holding proper subgroups, and the three quaternion configs,
# which hold dihedral groups (the generator dropped the b^2 = a^(2^(k-2))
# twist until 2026-08).
DEFECTIVE_CONFIGS = ["psl2_4", "psl2_8", "psl2_9", "psl3_4", "q8", "q16", "q32"]


def _card() -> str:
    return (PACK / "dataset_card.md").read_text()


def _unwrapped(path: Path) -> str:
    """Collapse whitespace so prose assertions survive line wrapping."""
    return " ".join(path.read_text().split())


def test_pack_exists_with_all_artifacts() -> None:
    for name in ["README.md", "dataset_card.md", *SCRIPTS]:
        assert (PACK / name).exists(), name


@pytest.mark.parametrize("name", SCRIPTS)
def test_scripts_require_explicit_confirmation(name: str) -> None:
    text = (PACK / name).read_text()
    assert "set -euo pipefail" in text
    assert "--confirm" in text, "must refuse to run without an explicit flag"
    assert "--dry-run" in text or "dry_run" in text


@pytest.mark.parametrize("name", SCRIPTS)
def test_scripts_are_executable(name: str) -> None:
    assert (PACK / name).stat().st_mode & stat.S_IXUSR


@pytest.mark.parametrize("name", SCRIPTS)
def test_scripts_dry_run_by_default(name: str) -> None:
    """No arguments must mean no action: print the plan and exit 0."""
    result = subprocess.run(
        [str(PACK / name)], capture_output=True, text=True, timeout=30, check=False
    )
    assert result.returncode == 0, result.stderr
    assert "DRY RUN" in result.stdout


def test_dedupe_dry_run_states_the_precondition() -> None:
    """The precondition has to be in the *output*, not just a header comment.

    A header comment is read by whoever edits the script; the dry-run text is
    read by whoever is about to type ``--confirm``. Those are different people
    at different moments, and only the second one can still stop. The v2
    upload satisfied the precondition (its metadata carries
    ``complexity_class``), so the text now instructs verification rather than
    declaring the precondition unmet - and must still warn that v1 metadata
    lacks the field.
    """
    result = subprocess.run(
        [str(PACK / "dedupe_tc0_nc1.sh")], capture_output=True, text=True, timeout=30, check=False
    )
    assert result.returncode == 0, result.stderr
    out = " ".join(result.stdout.split())
    assert "complexity_class" in out
    assert "PRECONDITION" in out
    assert "Verify before confirming" in out
    assert "878908af" in out, "must say which revision lacks the field"
    # It must precede the byte counts, not trail them as a footnote.
    assert out.index("PRECONDITION") < out.index("16.99 GB")


@pytest.mark.parametrize("name", SCRIPTS)
def test_scripts_gate_every_hub_call_behind_the_guard(name: str) -> None:
    """Every ``hf`` invocation must sit after the confirmation guard.

    A dry run that still reached a delete would be worse than no guard at all,
    because the printed reassurance would be false.
    """
    lines = (PACK / name).read_text().splitlines()
    guard = next(i for i, line in enumerate(lines) if 'CONFIRM" -ne 1' in line)
    hub_calls = [i for i, line in enumerate(lines) if line.strip().startswith("hf ")]
    assert hub_calls, "script should actually do something once confirmed"
    assert all(i > guard for i in hub_calls)


def test_card_states_the_correct_convention() -> None:
    # Unwrapped, so a line break cannot hide a banned phrase from the negatives.
    text = _unwrapped(PACK / "dataset_card.md")
    assert "last element listed acts on the point first" in text.lower()
    assert "p₃ ∘ p₂ ∘ p₁" not in text
    assert "right-to-left convention" not in text


def test_card_documents_permutation_map_access() -> None:
    text = _card()
    assert "hf_hub_download" in text
    assert "metadata.json" in text


def test_card_uses_the_correct_class_counts() -> None:
    text = _card()
    assert "72" in text and "22" in text


def test_card_drops_the_wrong_class_counts() -> None:
    """58/36 was the headline figure; the enumerated tables always said 72/22."""
    text = _card()
    assert "58 solvable" not in text
    assert "36 non-solvable" not in text
    assert "- 58 Groups" not in text
    assert "- 36 Groups" not in text


def test_card_carries_the_psl_erratum() -> None:
    text = _unwrapped(PACK / "dataset_card.md")
    assert "Erratum" in text
    for config in DEFECTIVE_CONFIGS:
        assert config in text, config
    # The operative instruction, not just the observation.
    assert "exclude these four" in text.lower()


def test_card_carries_the_quaternion_erratum() -> None:
    """The card must tell v1 users the quaternion configs are dihedral."""
    text = _unwrapped(PACK / "dataset_card.md")
    for dihedral in ["D4", "D8", "D16"]:
        assert dihedral in text, f"card never names {dihedral}"
    assert "exactly one involution" in text.lower()
    assert "87 of the 94" in text, "card must state the corrected correct-config count"


def test_card_flags_the_trees_the_pack_later_deletes() -> None:
    """The pack uploads this card before deleting ``TC0/`` and ``NC1/``.

    So the card must be correct at both points in that sequence: it still
    documents the trees (they exist when the card lands) but warns that they
    are going away, rather than silently outliving them.
    """
    text = _unwrapped(PACK / "dataset_card.md")
    assert "TC0/" in text and "NC1/" in text, "still present, so still documented"
    assert "slated for removal" in text.lower()
    # The concrete consequence, next to the call that breaks. The old first
    # disjunct here never matched any card revision, degrading the guard to
    # "the phrase appears somewhere"; anchor the actual sentence instead.
    assert 'data_dir="NC1/..."` stop working' in text


def test_card_preserves_the_yaml_front_matter() -> None:
    """The 94 ``configs:`` entries are what makes ``load_dataset`` work."""
    text = _card()
    assert text.startswith("---\n")
    assert text.count("\n- config_name: ") == 94


def test_readme_warns_about_the_documented_data_dir_pattern() -> None:
    text = (PACK / "README.md").read_text()
    assert "TC0" in text
    assert "data_dir" in text


def test_readme_records_that_nothing_was_run() -> None:
    text = _unwrapped(PACK / "README.md")
    assert "--confirm" in text
    assert "Nothing here has been run." in text
