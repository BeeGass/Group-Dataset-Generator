#!/usr/bin/env bash
# Delete the dead loading script from the published dataset.
#
# permutation-groups.py points at a different repository
# (BeeGass/permutation-groups), never exposes permutation_map, and is ignored
# because the card defines configs:. Verified: datasets 5.0.1 loads the dataset
# without it.
set -euo pipefail

REPO="BeeGass/Group-Theory-Collection"
CONFIRM=0

for arg in "$@"; do
  case "$arg" in
    --confirm) CONFIRM=1 ;;
    --dry-run) CONFIRM=0 ;;
    *) echo "unknown argument: $arg" >&2; exit 2 ;;
  esac
done

if [[ "$CONFIRM" -ne 1 ]]; then
  echo "DRY RUN. Would delete permutation-groups.py from ${REPO}."
  echo "Re-run with --confirm to proceed."
  exit 0
fi

hf repo delete-files "$REPO" "permutation-groups.py" --repo-type dataset
echo "Deleted permutation-groups.py from ${REPO}."
