# Follow-ups from the generatable-benchmark work

Triaged during the final whole-branch review of `feat/generatable-benchmark`
(58 commits, merged to `main` 2026-08-08). Of 32 findings deferred during the
run: 5 were already fixed in later tasks, 1 was fixed in the final wave, 13 were
accepted as-is, and the following remain.

None is a correctness defect in generated data. All five load-bearing claims were
verified against the real published dataset at merge time.

## Blocking the next phase

**Regenerate and re-upload four PSL groups.** `psl2_4`, `psl2_8`, `psl2_9` and
`psl3_4` now build the groups their names claim; their v1 published data contains
a proper subgroup and is void. `scripts/hf_handover/dataset_card.md` documents
this as an erratum. Anyone running a TC0-versus-NC1 comparison on v1 must exclude
them — two are solvable groups filed under NC1, and `psl2_4` acts on 5 points, so
it falls in the degree-matched cohort against `S_5` and `A_5`.

**`gdg/bench/export_hf.py` materialises a whole split.** Roughly 400 MB of Python
strings for `s9`'s 100 000-row train split, so a full 94-group regeneration takes
hours. A sharded writer is wanted before the regeneration above. Metadata is
written last, so a partial save leaves no metadata.

**`dedupe_tc0_nc1.sh` has an unmet precondition.** Published v1 `metadata.json`
does not carry `complexity_class`, so deleting the `TC0/` and `NC1/` trees removes
the only in-repo way to filter by complexity class with nothing replacing it. The
script refuses to run without `--confirm` and states this in its dry-run output.
Do not run it until the dataset is regenerated with that field.

## Before the eval phase

**`parse_answer` scoring leniency in `gdg/bench/render/inline.py`.** Two cases:
`arrays[-1]` preference means `"Given [0, 2, 1] . [1, 0, 2], the product is 1 2 0."`
scores the echoed factor rather than the stated product; and `_INT_PATTERN` is
ASCII-only and sign-tolerant, so `[+0, 1, 2]` and `[-0, 1, 2]` with U+2212 are both
credited as the identity. This is the shipped scoring definition and must be fixed
before any runner consumes it.

**Answer-field validation is unowned.** `verify_file` checks `target` but not
`answer`. Validating `answer` needs a renderer `parse_answer` round-trip, which is
a scoring decision belonging to whichever component owns evaluation.

**The cycle parser is strict.** `"The answer is (0 1)"` returns `None`. Consistent
with the other renderers, but a runner must extract the answer span before calling
`parse_answer`.

## Test and tooling debt

- **No CI.** Both type checkers and the linter run only when invoked by hand.
  Several guarantees rest on `ty` alone — notably the `list[GroupGenerator]`
  annotation that pins Protocol conformance.
- **Two proven-vacuous assertions.** `tests/bench/test_registry.py:333-335`
  cannot fail (the registry is built as `{spec.name: spec}`, so the key is derived
  from the value it checks); `:284` asserts two test constants against each other.
- **A dead assertion branch** at `tests/bench/test_handover.py:143` — the first
  disjunct never matches, degrading the guard to "this phrase appears somewhere in
  a 53 KB file".
- **`compose.py`'s worked example never runs.** The default `addopts` lacks
  `--doctest-modules`, so the normative convention's doctest is only exercised by
  an explicit invocation.
- **`tests/generators/test_mathieu.py::test_group_closure` is weak** — its two
  "different composition conventions" are the same operation, and it asserts
  `errors == 0 or errors2 == 0`.
- **`tests/test_base_individual.py` split-ratio tolerance** permits 0.75-0.85
  while its docstring names 100 000/20 000 exactly; an exact length check is
  available.
- **A misplaced test.** `tests/bench/test_export_hf.py` contains a `generate` test
  whose novel half belongs in `test_generate.py`.
- **`examples/` has 6 ruff errors** and one unformatted file, outside the enforced
  path list.
- **`docs/ARCHITECTURE.md` now contains an ASCII composition chain** that the
  formula test deliberately excludes; add it to that test's document list.
- **`verify_against_registry` reads the file twice**, a small TOCTOU window.

## Known limitation, accepted

`gdg/bench/sampling.py` documents that `|` cannot appear in a group name. True for
the 94 registered names, unenforced for caller-supplied values. No collision is
reachable today because lengths are integers.


## Addendum, 2026-08-08 audit (post-merge verification pass)

An independent audit of `main` at `1843733` re-verified this document's claims
and corrected the record. Dispositions below; the audit's own findings and
fixes landed as the commit range beginning `f708cfa`.

### Corrections to entries above

- **"None is a correctness defect in generated data" was FALSE.** The
  quaternion generator dropped the `b^2 = a^(2^(k-2))` relation, so `q8`,
  `q16`, `q32` enumerated D4/D8/D16 (regular representations) in the code and
  in the published v1 data — the same wrong-group class as the four PSL
  configs, undetected because no quaternion test computed a single element
  order. Fixed (`fix(generators)!`), tables golden-pinned, errata added beside
  the PSL ones. The blocking regeneration item is therefore SEVEN configs,
  not four.
- **"export_hf ... sharded writer wanted" is REFUTED by measurement.** A real
  `export-hf --group all` at 100000/20000 completed in 19m09s with peak RSS
  2.46 GB (17.17 GB output, 752 files). The "roughly 400 MB of strings" and
  "takes hours" figures do not reproduce. A sharded writer becomes relevant
  only at ~5-10x the published row counts; per-row seeding keeps it
  bit-compatible if ever added. Downgraded from Blocking.
- **The `verify_against_registry` entry was under-scoped twice.** The window
  was three reads, not two; and the bigger defect was static: the flag
  compared only the file's CLAIMED `table_sha256` string, never the carried
  elements, so a consistently relabelled file passed with no race. Both fixed
  (single-snapshot read via `read_tasks_text`, per-index element comparison).
- **`_INT_PATTERN` was never "ASCII-only".** `\d` matches Unicode Nd, so
  Arabic-Indic digits parsed. Moot now: the inline parser requires clean
  integer-array bodies and standalone integers (see below).

### Fixed since (was "Before the eval phase" / new findings)

- `parse_answer` scoring leniency: fixed and extended. Bracket bodies must be
  clean integer arrays (`[+0, 1, 2]`, `[\u22120, 1, 2]`, `[0.1, 2]`,
  `[0 then 1 then 2]`, `[0; 1; 2]` all score None now); the answer is the
  last candidate that spells a permutation, so `"Given [a] . [b], the product
  is 1 2 0."` scores the stated product, not the echoed factor; the cycle
  parser rejects leading-zero points (`"(01 2)"`).
- `item_seed` derivation was value-unpinned: a hash-function swap survived
  all 407 bench tests. Golden seed values, first PCG64 draws, and one full
  exported row are now pinned.
- Every Hub-backed suite followed the dataset repo HEAD; all four are pinned
  to the v1 revision `878908af` so a v2 upload cannot silently swap their
  ground truth.
- `find_irreducible_poly` accepted composite polynomials for degree >= 4 (no
  registry group reachable; blocked extension to psl2_16/32/81). Now decided
  by trial division; F_16's polynomial pinned unchanged. `Polynomial.__eq__`
  compared `self.p` to itself; fixed.
- Generator library code printed progress noise into CLI stdout (psl) and
  drew tqdm bars (mathieu/frobenius); removed, orderings pinned unchanged,
  tqdm dependency dropped.
- `export-hf` merged new output into non-empty directories; now refused
  without `--force`.
- Legacy `scripts/upload_datasets.sh` and `delete_hf_datasets.sh` NC1 arrays
  listed 19 groups (no psl2_4/psl3_4/psl3_5); corrected and marked legacy.
- The isomorphic-duplicate question got a ruling: `SAME_PERMUTATION_GROUP`
  and `ISOMORPHISM_CLASSES` in the registry, with table-equality tests and a
  completeness scan; cohort consumers must dedupe (psl2_7/psl3_2 and
  a5/psl2_4 double-count otherwise).
- `tests/generators/test_mathieu.py::test_group_closure` (listed above as
  weak): its "two conventions" were one operation and its assertion was a
  satisfiable disjunction; replaced with an honest both-orders closure test.

### Still open, unchanged

- Answer-field validation remains unowned (a scoring decision).
- The cycle parser remains strict about prose around cycles, by design.
- No CI; the vacuous registry asserts, the dead handover assertion branch,
  the doctest addopts gap, the split-ratio tolerance, the misplaced export
  test, `examples/` ruff debt, and the ARCHITECTURE ASCII chain remain as
  triaged. The published Hub loading script `permutation-groups.py` is broken
  and vestigial (`data/{family}_superset/` paths that never existed); delete
  or rewrite it at v2 upload time.
