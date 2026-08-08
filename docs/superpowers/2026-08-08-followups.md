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
