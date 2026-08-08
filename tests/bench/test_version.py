"""Tests that the package reports exactly one version.

This guards a defect that shipped: ``pyproject.toml`` declared ``0.1.0`` while
``gdg/__init__.py`` declared a literal ``0.2.0``. Because
:func:`gdg.bench.generate.generate_tasks` stamps a manifest from the
*distribution* metadata, every task file ever generated recorded ``"0.1.0"`` -
the wrong value, silently, in the one field whose purpose is telling a consumer
which package produced the file.

``tests/bench/test_generate.py::test_manifest_records_the_package_version``
could not have caught it: it compares the manifest against
``importlib.metadata.version(...)``, which is the same source the manifest is
stamped from, so both sides moved together and the literal was never consulted.
The assertion below is the missing one - it ties the manifest to the package's
*public* ``__version__``, which is what a reader of the file would compare
against.
"""

from __future__ import annotations

import ast
from importlib.metadata import version
from pathlib import Path

import gdg
from gdg.bench import registry
from gdg.bench.generate import generate_tasks

_DISTRIBUTION = "Group-Dataset-Generator"


def test_package_version_comes_from_distribution_metadata() -> None:
    """``__version__`` is derived, so it cannot drift from the installed dist."""
    assert gdg.__version__ == version(_DISTRIBUTION)


def test_generated_manifests_record_the_package_version() -> None:
    """The assertion that would have caught the skew.

    Under the old code this compared ``"0.1.0"`` against ``"0.2.0"`` and failed.
    """
    manifest, _ = generate_tasks(registry.get("s3"), lengths=(2,), n=1, seed=0)
    assert manifest.gdg_version == gdg.__version__


def test_the_release_version_is_not_written_down_twice() -> None:
    """The single-source property itself, not just today's agreement.

    Equality alone would pass again the moment someone reintroduced a literal
    that happened to match the current release; this fails as soon as the
    release version appears as a string constant in the source.

    The AST is searched rather than the raw text, so the comment explaining the
    original skew may name the versions involved. The ``0.0.0+unknown``
    fallback is a string constant too, but it is a sentinel for "not
    installed" rather than a release, so it never equals the installed version
    and is not caught.
    """
    assert gdg.__file__ is not None, "gdg.__file__ is unset"
    tree = ast.parse(Path(gdg.__file__).read_text(encoding="utf-8"))
    literals = {
        node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant) and isinstance(node.value, str)
    }
    installed = version(_DISTRIBUTION)
    assert installed not in literals, (
        f"gdg/__init__.py hardcodes the release version {installed!r}; derive __version__ "
        f"from importlib.metadata instead, so pyproject.toml stays the only source"
    )
