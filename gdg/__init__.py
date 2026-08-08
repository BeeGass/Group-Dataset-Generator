"""Group Dataset Generator: permutation-group composition datasets and benchmark."""

from importlib.metadata import PackageNotFoundError, version

from gdg.bench.protocols import GroupGenerator

__all__ = ["GroupGenerator"]

# Derived, never written down twice. A literal here once read "0.2.0" while
# pyproject.toml said "0.1.0"; because gdg.bench.generate stamps manifests from
# the distribution metadata, every task file ever produced recorded the wrong
# version in the one field whose purpose is naming its producer. Reading the
# same source both places makes that divergence unrepresentable rather than
# merely fixed.
try:
    __version__ = version("Group-Dataset-Generator")
except PackageNotFoundError:  # source checkout with no install
    __version__ = "0.0.0+unknown"
