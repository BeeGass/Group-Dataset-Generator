#!/usr/bin/env bash
# Delete the duplicated TC0/ and NC1/ trees from the published dataset.
#
# data/ was measured to be the exact set-union of TC0/ and NC1/ with no
# overlap, so this removes 16.99 GB of 33.99 GB without losing any data.
#
# BREAKING: load_dataset(..., data_dir="TC0/c10") stops working. Give notice.
#
# PRECONDITION: the published metadata.json files do not yet carry a
# complexity_class field, so deleting these trees currently leaves no
# machine-readable way to filter by complexity class. This is restated in the
# dry-run output, because that is what someone actually reads before typing
# --confirm. See README.md in this directory.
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
DRY RUN. Nothing has been changed.

  ##################################################################
  ##  PRECONDITION NOT MET - do not run this with --confirm yet.  ##
  ##################################################################

The published metadata.json files do NOT carry a complexity_class field. They
ship group_degree, group_order, group_parameters, group_type, min_seq_length,
max_seq_length, num_train_samples, num_test_samples and permutation_map, and
nothing else.

Today the TC0/ and NC1/ prefixes are the only thing in the data that records
which complexity class a group belongs to. Deleting them therefore removes the
ability to filter the dataset by complexity class, with nothing in the data
replacing it.

Run this only after the dataset has been regenerated and re-uploaded with
complexity_class in each metadata.json - or after you have decided, knowingly,
that consumers may take the class mapping out of band from the generator repo
(gdg.bench.registry) or from the card's Group Inventory tables. See README.md
in this directory. Give downstream users notice either way.

------------------------------------------------------------------

This would delete, from BeeGass/Group-Theory-Collection:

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
