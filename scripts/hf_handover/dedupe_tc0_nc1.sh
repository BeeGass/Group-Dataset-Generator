#!/usr/bin/env bash
# Delete the duplicated TC0/ and NC1/ trees from the published dataset.
#
# data/ was measured to be the exact set-union of TC0/ and NC1/ with no
# overlap, so this removes 16.99 GB of 33.99 GB without losing any data.
#
# BREAKING: load_dataset(..., data_dir="TC0/c10") stops working. Give notice.
#
# PRECONDITION: the published metadata.json files do not yet carry a
# complexity_class field, so deleting these trees currently leaves no in-repo
# way to filter by complexity class. See README.md in this directory before
# running with --confirm.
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
  cat <<'EOF'
DRY RUN. This would delete, from BeeGass/Group-Theory-Collection:

  TC0/   576 files
  NC1/   176 files
  -----------------
  752 files, 16.99 GB

data/ holds an identical copy of every one of those paths, and the card's
configs: block only ever references data/, so load_dataset(name=...) is
unaffected. load_dataset(data_dir="TC0/...") breaks permanently.

Re-run with --confirm to proceed.
EOF
  exit 0
fi

echo "Deleting TC0/ and NC1/ from ${REPO}..."
hf repo delete-files "$REPO" "TC0/*" --repo-type dataset
hf repo delete-files "$REPO" "NC1/*" --repo-type dataset
echo "Done. Verify with: hf repo files ${REPO} --repo-type dataset | wc -l"
echo "Expect 756 files remaining (752 under data/, plus 4 at the root)."
