# HuggingFace handover pack

Prepared changes for `BeeGass/Group-Theory-Collection`. **Nothing here has been
run.** Each script refuses to act without `--confirm`, and no step in preparing
this pack made a write request against the Hub.

Measured against the live repo on 2026-08-07:

| Fact | Value |
|---|---|
| Total files | 1508 |
| `data/` | 752 files, 16.99 GB |
| `TC0/` + `NC1/` | 576 + 176 files, 16.99 GB |
| Relationship | `data/` is the exact set-union; `TC0 ∩ NC1` is empty |
| Repo total | 33.99 GB |

The file counts corroborate the class split independently: every group directory
holds 8 files, and 576/8 = 72 solvable groups, 176/8 = 22 non-solvable, 752/8 =
94 total. That is the 72/22 the card's enumerated tables have always implied,
not the 58/36 its headings claimed.

## Order of operations

1. **`dataset_card.md`** — replace the repo's `README.md`. Fixes the composition
   order, which is currently stated backwards at lines 1928 and 1936-1939 of the
   live card, corrects the TC0/NC1 counts from 58/36 to 72/22, corrects the
   train/test description, adds an erratum for four defective PSL configs, and
   adds a section showing how to reach `permutation_map`. Do this first: it is
   purely corrective and breaks nothing.

   ```bash
   hf upload BeeGass/Group-Theory-Collection \
       scripts/hf_handover/dataset_card.md README.md --repo-type dataset
   ```

   The file is the live card with the YAML front matter byte-identical, so all
   94 `config_name` entries and their `data/*` globs are preserved.

2. **`delete_loading_script.sh`** — removes `permutation-groups.py`. It is dead:
   it points at a different repository (`BeeGass/permutation-groups`), never
   exposes `permutation_map`, and `datasets` 5.0.1 loads the dataset through the
   card's `configs:` block without it.

3. **`dedupe_tc0_nc1.sh`** — removes the `TC0/` and `NC1/` trees, reclaiming
   16.99 GB.

   **Breaking change, and it has an unmet precondition — read this before
   running it.** `load_dataset(..., data_dir="TC0/c10")` is documented at
   `README.md:102` of the generator repo and in the dataset card. Anyone
   following that will break.

   The intended replacement route is a `complexity_class` field in each
   `metadata.json`. **The published v1 data does not carry that field yet** —
   the metadata files currently ship `group_degree`, `group_order`,
   `group_parameters`, `group_type`, `min_seq_length`, `max_seq_length`,
   `num_train_samples`, `num_test_samples` and `permutation_map`, and nothing
   else. Until the dataset is regenerated and re-uploaded with that field, the
   `TC0/`/`NC1/` prefix this script deletes is the only thing *in the data* that
   records a group's class. The card's Group Inventory tables still enumerate
   membership, but as prose a consumer would have to transcribe by hand, so
   deleting the trees leaves no machine-readable route.

   So run step 3 only when one of these holds:

   - the dataset has been regenerated with `complexity_class` in
     `metadata.json`, or
   - you accept that consumers must get the class mapping out of band, from
     `gdg.bench.registry.select(complexity_class=...)` in the generator repo.

   Either way, give notice first. The 16.99 GB is not worth surprising a
   downstream user twice.

## Undo

Card and loading script: re-upload from git history. The `TC0/`/`NC1/` deletion
is recoverable from the repo's commit history on the Hub, but only until it is
garbage-collected — treat it as one-way.

## What was verified, and how

All of the following were checked locally against the cached snapshot and the
published `metadata.json` files, with no write request to the Hub:

- **Composition convention.** Recomputing 300 test rows for each of the 17
  groups whose data is cached locally: the convention the new card documents
  matches 300/300 in every group. The old wording matched 3/300 for `s5`,
  6/300 for `a5` and 0/300 for `m11`.
- **The four defective PSL configs.** Read straight out of their published
  `metadata.json`: `psl2_4` has `group_order` 10, `psl2_8` has 18, `psl2_9` has
  60, `psl3_4` has 168 — against claimed orders of 60, 504, 360 and 20160. Their
  `group_parameters` all have `n > 1`, and every config with `n = 1` has the
  correct order, which is what pins the cause to the prime-field construction.
- **Split sizes.** Every published `metadata.json` reports 100000 train and
  20000 test, so the card's "80/20 ratio" was wrong in both numbers.
