# Design: Generatable Group-Composition Benchmark (Phase 0 + Phase 1)

Date: 2026-08-07
Status: approved, not yet implemented
Scope: correctness fixes (items 1-5) plus the `gdg.bench` core

## 1. Summary

Turn this repository from a one-shot corpus generator into a benchmark that is
generated on demand from a seed and a config, in the manner of RULER and MQAR.
This document covers two phases:

- **Phase 0** - correct the composition-order documentation, harden
  `_find_permutation_index`, remove dead and incorrect test helpers, and prepare
  (but do not push) a handover pack for the published HuggingFace dataset.
- **Phase 1** - build the benchmark core: a declarative group registry,
  deterministic task generation, self-describing task files, a shipped verifier,
  and a prompt-renderer plugin protocol, exposed through a `gdg` CLI.

Runners (`gdg eval`), reporting (`gdg report`), and the frozen-split versioning
work are deferred to later phases with their own specs.

## 2. Background: verified findings

Every claim below was reproduced empirically on 2026-08-07 against this repo at
`28d0772` and the live dataset `BeeGass/Group-Theory-Collection`. These are the
motivating facts, not assumptions.

### 2.1 The documented composition order is backwards

Recomputing published targets from each group's `permutation_map`:

| group | code order (`result = result[p_i]`) | documented order (`p_n . … . p_1`) |
|---|---|---|
| `s5` | 300/300 | 3/300 |
| `a5` | 300/300 | 6/300 |
| `m11` | 300/300 | 0/300 |
| `c5` (abelian control) | 300/300 | 300/300 |

The abelian control matching both orders confirms the test discriminates only
where it should. The data is authoritative; the prose is wrong.

The error appears in four places, three of them shipped:

- `README.md:116`
- `docs/HF_README.md:712`
- `docs/HF_README.md:719-722`
- the live HF dataset card, lines 1928 and 1936-1939

Both halves of the claim are wrong: the formula (`p_3 . p_2 . p_1`) and the
operational gloss ("First apply p_1, then p_2, then p_3").

### 2.2 Generation is not reproducible

`BaseGroupGenerator.__init__` calls the global `np.random.seed(seed)`.
`generate_all.py` constructs one generator per family and loops over degrees, so
the RNG stream continues across groups. Measured:

```
S5 rows via `generate_all.py s5`        ['92 14 106 71 60 20 102', …]
S5 rows via `generate_all.py all`       ['77 80 35 49 103 3',      …]
```

An unrelated `np.random.rand(1)` call between construction and use also changes
the output. The published split therefore cannot be regenerated except by
replaying the exact invocation, and the prompt's constraint that the current
seeding "already makes generation reproducible" is false.

This does not invalidate any published target. Targets are correct compositions
of whatever inputs were drawn; only *which* inputs were drawn is order-dependent.

### 2.3 The linear fallback in `_find_permutation_index` is unreachable

`tuple(perm) in self._perm_to_idx` and `np.array_equal` agree on every input
tested, including int64/int32/float dtype variation, absent elements, and
mismatched lengths. The scan cannot succeed where the dict lookup fails; it can
only fall through to `raise ValueError`. It is dead code, not a slow path.

### 2.4 Nothing currently verifies published targets

`tests/test_base_individual.py::test_composition_correctness` calls
`load_metadata()`, which returns `None` unless a local `./datasets` directory
exists. That directory is gitignored and absent, so the test hits `continue` and
passes without checking anything.

Separately, `tests/test_data_correctness.py::verify_composition` implements the
*documented* (wrong) order under a comment claiming the opposite, but is never
called. A dead, incorrect checker is why the documentation error survived.

### 2.5 The published repo stores the corpus twice

1508 files: `data/` 752, `TC0/` 576, `NC1/` 176. As relative-path sets,
`data == TC0 union NC1` exactly, with `TC0 intersect NC1` empty. Measured sizes:
33.99 GB total, 16.99 GB under `data/`, 16.99 GB duplicated.

### 2.6 `permutation_map` is unreachable via `load_dataset`

The card's `configs:` block exposes only `data/<group>/{train,test}/*.arrow` and
six columns. The 48 KB card never mentions `metadata.json`, `permutation_map`, or
`hf_hub_download`. A consumer calling `load_dataset` cannot decode a single
element index.

### 2.7 The root loading script is dead

`permutation-groups.py` sits at the repo root, points at a different repository
(`BeeGass/permutation-groups`), and never exposes `permutation_map`. `datasets`
5.0.1 loads the dataset through `configs:` without it.

### 2.8 Published split sizes differ from the brief

The task brief describes "20k train / 20k test rows each". Measured directly
from the Arrow files, every split is **100 000 train / 20 000 test**, matching
`generate_all.py`'s defaults. Verified for `s5`, `a5`, and `c5`. Total published
corpus is therefore 94 x 120 000 = 11.28 M rows, not 3.76 M. This matters only
for cost estimates around regeneration, but the corrected figure is used
throughout this document.

### 2.9 The documented TC0/NC1 split is wrong

`README.md` claims "TC0 (Solvable) - 58 Groups" and "NC1 (Non-Solvable) - 36
Groups", repeated in the section headings at lines 128 and 139 and mirrored in
`docs/HF_README.md` and the live card. But the README's own enumeration sums to
72 and 22, and `generate_all.py` agrees: `len(TC0_GROUPS) == 72`,
`len(NC1_GROUPS) == 22`. The totals coincide at 94, which is why this survived.

72/22 is also the mathematically correct split. Every group in `TC0_GROUPS` is
genuinely solvable (cyclic and elementary abelian are abelian; dihedral,
`S_3`, `S_4`, `A_3`, `A_4`, `F_20`, `F_21` are solvable; `Q_8`/`Q_16`/`Q_32` are
2-groups hence nilpotent; `PSL(2,2) = S_3` and `PSL(2,3) = A_4`). Every group in
`NC1_GROUPS` is genuinely non-solvable. So the headline numbers are wrong and the
lists are right.

This matters beyond cosmetics: the headline plot is accuracy split by complexity
class, and a reader checking group counts against the class sizes would find
they disagree.

### 2.10 `get_valid_parameters()` does not cover the published groups

The generators' `get_valid_parameters()` returns parameter sets that diverge
from what was actually published: cyclic offers 13 degrees but 29 are published
(missing `c2`, `c11`, `c13`, `c14`, `c16`-`c19`, `c21`-`c24`, `c26`-`c29`), and
dihedral offers 11 of 18. Conversely it offers `m22`/`m23`/`m24` and
`f42`/`f55`/`f56`, which were never published.

The authoritative group list is `generate_all.py`'s `TC0_GROUPS | NC1_GROUPS`,
which was verified to match the 94 published directory names exactly, with no
difference in either direction. The registry is therefore authored from that
list, and `get_valid_parameters()` is deleted rather than repaired - the registry
subsumes it.

## 3. The composition convention (normative)

This section is the single authoritative statement. All code and prose must
agree with it.

For an input sequence `[p_1, p_2, ..., p_n]`, the target is

```
result = p_1 . p_2 . ... . p_n
```

read with the standard function-composition meaning, so that

```
result(x) = p_1(p_2(...p_n(x)...))
```

**The last element listed acts on the point first.** In array terms, with
permutations stored in one-line notation (`p[i]` is the image of `i`):

```python
result = numpy.arange(degree)
for p in perms:
    result = result[p]
```

### Worked example (hand-checkable, verified)

In `S_3`, with `a = [1, 2, 0] = (0 1 2)` and `b = [1, 0, 2] = (0 1)`:

```
compose([a, b]) = [2, 1, 0] = (0 2)
compose([b, a]) = [0, 2, 1] = (1 2)
```

The two differ, so this example distinguishes the conventions. Checking the
first: `b(0) = 1`, then `a(1) = 2`, giving `result(0) = 2`, which matches
`[2, 1, 0][0] = 2`. So `result(x) = a(b(x))` - `b`, listed last, acted first.

This example goes verbatim into `README.md` and the dataset card so a reader can
confirm the convention by hand.

## 4. Scope

### In scope

- Phase 0 fixes 1-5, including the corrected prose in `README.md` and
  `docs/HF_README.md`.
- A prepared-but-unpushed handover pack for the HF repo.
- The `gdg.bench` core: registry, composition, sampling, task format, renderers,
  verifier.
- CLI subcommands `groups`, `generate`, `verify`, `export-hf`.
- Modernizing `gdg/generators/*` to the typed style without changing enumeration
  logic.

### Out of scope (later phases, separate specs)

- `gdg eval` for either runner.
- `gdg report` and the accuracy-vs-length curve.
- Executing any mutation against the HF repo.
- Regenerating or re-uploading the published corpus.

## 5. Decisions and rationale

| Decision | Choice | Rationale |
|---|---|---|
| Composition authority | Data is correct; fix the prose | Code, the live test, and 11.28M published rows agree; only prose dissents. Regenerating would invalidate every published target for a documentation bug. |
| Legacy pipeline | Rewrite it; keep the generators | The legacy path is not a reproduction path (2.2), so preserving it protects nothing. Element enumeration for 94 groups is validated mathematics and is kept. |
| Corpus dump | A serializer on the core, not a parallel pipeline | One sampler, one composer, one place documenting the convention. Makes data/doc divergence structurally impossible rather than fixed once. |
| Task self-description | Manifest header carrying referenced elements + table hash | Tables run 320 B to 120 MB, so full embedding is infeasible. The referenced subset is bounded by `n x (length+1) x degree` and needs no software to check. |
| Seeding | Per-item `PCG64` via `blake2b(schema, group, length, index, seed)` | Order-independent, shardable, resumable. Directly fixes 2.2. |
| LLM renderer default | Cycle notation, with inline one-line selectable | User decision. Encoding cannot move the problem across TC0/NC1 (all encodings of a fixed finite group are interconvertible by constant-depth circuits), so validity holds; the cost is token-width variance, mitigated per section 8.3. |
| CLI framework | argparse | No new dependency; subcommands are simple. |
| Config objects | Frozen dataclasses | Avoids introducing Pydantic for a handful of value types. |
| Renderer extensibility | `typing.Protocol` + module-level registry | Entry points are unnecessary until a third party ships a renderer. |
| Error handling | Exceptions caught at the CLI boundary | Deliberate deviation from the global `Result[T, E]` rule: this repo has no such infrastructure, and the failure modes are CLI-shaped. New code is otherwise fully annotated under `mypy --strict`. |

## 6. Architecture

```
GroupSpec (declarative registry)
        |
        v
   elements: list[np.ndarray]         <- existing generators, unchanged logic
        |
        v
   sampler (per-item PCG64)
        |
        v
   compose_sequence()                 <- the single definition of the convention
        |
        +-----------------------+------------------------------+
        v                       v
   tasks.jsonl              HF DatasetDict
   (`gdg generate`)         (`gdg export-hf`)
```

### Module layout

```
gdg/
  bench/
    __init__.py
    registry.py     GroupSpec + REGISTRY + cohort queries
    compose.py      compose_sequence(), identity(); the normative convention
    groups.py       GroupSpec -> elements; adapts gdg/generators/*
    sampling.py     deterministic per-item RNG derivation
    task.py         Manifest, Task; JSONL reader/writer
    generate.py     sweep generation
    verify.py       shipped verifier
    errors.py       exception hierarchy
    render/
      __init__.py   Renderer Protocol, register_renderer, get_renderer
      cycle.py      default
      inline.py     one-line arrays
      index.py      raw indices (train-from-scratch)
  generators/       kept; modernized to typed style, logic unchanged
  base_generator.py reduced to an element-enumeration ABC
  cli.py            argparse dispatch
```

## 7. Component specifications

### 7.1 `registry.py`

```python
@dataclass(frozen=True)
class GroupSpec:
    name: str                      # "s5"
    family: str                    # "symmetric"
    params: Mapping[str, int]      # {"n": 5}
    degree: int                    # points acted on
    order: int                     # |G|
    solvable: bool

    @property
    def complexity_class(self) -> str:
        return "tc0" if self.solvable else "nc1"
```

`REGISTRY: Mapping[str, GroupSpec]` covers all 94 groups.

`order` and `degree` are declared by closed-form formula per family. They are
**not** transcribed by hand from memory; a test asserts formula equals
constructed-group equals published `metadata.json` for all 94 groups (8.2).

Query helpers:

- `get(name) -> GroupSpec`, raising `UnknownGroupError` with near-miss
  suggestions.
- `select(*, complexity_class=None, degree=None, family=None) -> list[GroupSpec]`
- `cohorts() -> Mapping[int, Cohort]` where

  ```python
  @dataclass(frozen=True)
  class Cohort:
      degree: int
      solvable: tuple[GroupSpec, ...]
      non_solvable: tuple[GroupSpec, ...]
  ```

  A cohort exists for a degree only when both tuples are non-empty, so every
  cohort supports a TC0-vs-NC1 contrast at fixed prompt width. Membership is
  derived from `REGISTRY` by grouping on `degree`, never hard-coded. Cohorts are
  addressable on the CLI as `degree<N>`, e.g. `--group degree5`.

### 7.2 `compose.py`

```python
def identity(degree: int) -> np.ndarray: ...

def compose_sequence(perms: Sequence[np.ndarray], degree: int) -> np.ndarray:
    """Compose left to right so the last element acts on the point first."""
```

The module docstring states the convention of section 3 and contains the worked
example as a doctest. This is the only implementation of composition in the
package; `base_generator.py` delegates to it.

### 7.3 `groups.py`

`build_elements(spec: GroupSpec) -> list[np.ndarray]` dispatches on
`spec.family` to the existing generator classes, returning elements in a stable
order so that index `i` denotes the same permutation across runs and across
package versions. That ordering is whatever the existing generators already
produce - it is preserved deliberately, because changing it would silently
invalidate every published v1 target. The `table_sha256` of section 7.5 pins it,
and the module docstring records this constraint. Also provides
`element_index_map(elements) -> dict[tuple[int, ...], int]`.

Results are cached per `GroupSpec` within a process; large groups
(`psl3_5` is 372k elements) should be constructed at most once per run.

### 7.4 `sampling.py`

```python
def item_rng(schema: str, group: str, length: int, index: int, seed: int)
        -> np.random.Generator:
    """Derive an independent PCG64 stream for one task."""
```

Digest via `blake2b(..., digest_size=8)` over a delimited string of the inputs.
Per-item rather than per-cell: constructing a `Generator` per task costs
microseconds and buys random access, sharding, and resume. The `schema` term
means a future format change can deliberately move the stream without silently
colliding with v1 output.

No global `np.random` call appears anywhere in `gdg/bench/`.

### 7.5 `task.py`

Task files are JSONL. Line 1 is the manifest; every subsequent line is a task.
`Manifest` and `Task` are frozen dataclasses mirroring these JSON objects
field-for-field, so the on-disk format is the interface and there is no separate
in-memory schema to drift from it.

```jsonl
{"schema":"gdg.tasks/1","group":"s5","family":"symmetric","params":{"n":5},
 "degree":5,"order":120,"solvable":false,"class":"nc1","seed":0,
 "gdg_version":"0.2.0","renderer":"cycle","lengths":[4,8,16,32,64],"n":200,
 "table_sha256":"ab3f…","elements":{"7":[0,2,1,4,3],"30":[1,0,3,4,2]}}
{"id":"s5/len16/0000","length":16,"input":[30,7,52],"target":91,
 "prompt":"Compute (1 2 3)(4 5) · … in S5.","answer":"(1 3)(2 5)"}
```

- `elements` contains exactly the indices appearing in any `input` or `target`
  in the file - no more, no fewer. A test enforces both directions.
- `table_sha256` is `sha256` over the UTF-8 bytes of the full canonical element
  table serialised as `json.dumps(table, separators=(",", ":"))`, where `table`
  is a list of one-line-notation lists in canonical index order. Compact JSON is
  chosen over a packed binary encoding so the hash is reproducible from any
  language without a byte-order convention. This lets a file carrying only a
  subset still be cross-checked against the complete group.
- `id` is stable and derivable from `(group, length, index)`.

`read_tasks(path)` and `write_tasks(path, manifest, tasks)` are streaming, so a
large sweep never needs to be held in memory.

### 7.6 `render/`

```python
class Renderer(Protocol):
    name: str
    def render_prompt(self, task: Task, spec: GroupSpec,
                      elements: Mapping[int, tuple[int, ...]]) -> str: ...
    def render_answer(self, target: int, spec: GroupSpec,
                      elements: Mapping[int, tuple[int, ...]]) -> str: ...
    def parse_answer(self, text: str, spec: GroupSpec,
                     elements: Mapping[int, tuple[int, ...]]) -> int | None: ...
```

`parse_answer` returns an element **index**, which is what makes cycle notation
scorable: parse the string to a permutation, then look it up. `(0 1 2)` and
`(1 2 0)` resolve to the same index, so canonicalization is a consequence of the
interface rather than extra machinery. It returns `None` for unparseable output
rather than raising, so a runner can record a parse failure as a wrong answer
without aborting a sweep.

Implementations:

- `cycle` (**default**) - standard cycle notation, identity rendered `()`.
- `inline` - fixed-width one-line arrays; token count is a clean linear function
  of sequence length.
- `index` - raw indices, matching the published corpus; for train-from-scratch
  consumers where the model learns the labels.

Registration is `@register_renderer("cycle")` into a module-level dict, with
`get_renderer(name)` raising `RendererError` listing available names.

### 7.7 `verify.py`

```python
def verify_file(path: Path) -> VerifyReport:
    """Recompute every target from the manifest's embedded elements."""
```

This makes the self-describing guarantee executable: it uses only the file's own
`elements`, never the network and never a reconstructed group. `VerifyReport`
carries counts of checked, passed, and failed tasks plus the first few failures.

A second entry point, `verify_against_registry(path)`, additionally rebuilds the
group and confirms `table_sha256`, catching a file generated by a different
package version.

### 7.8 `errors.py`

```
GdgError
 |- UnknownGroupError      unknown group name; suggests near matches
 |- GroupNotClosedError    composition escaped the enumerated element set
 |- TaskFileError          malformed or unsupported-schema task file
 |- RendererError          unknown renderer, or a renderer contract violation
```

`GroupNotClosedError` replaces the dead linear scan and carries the group name,
the offending permutation, and the indices whose composition produced it. Its
existence signals a real correctness bug in enumeration, so it must be loud.

### 7.9 `cli.py`

```bash
gdg groups   [--class tc0|nc1] [--degree N] [--family F] [--cohorts]
gdg generate --group s5 --lengths 4,8,16,32,64 --n 200 --seed 0 \
             --renderer cycle --out tasks.jsonl
gdg verify   tasks.jsonl [--against-registry]
gdg export-hf --group s5 --train 100000 --test 20000 --seed 0 --out data/s5
```

`--group` accepts a name, a class (`tc0`/`nc1`), a cohort (`degree5`), or `all`.
`--seed` defaults to 0 and is always written to the manifest, so a task file
records the seed that produced it whether or not the flag was passed.
Exceptions are caught at this boundary and rendered as a one-line message plus a
non-zero exit code.

`export-hf` writes the same six-column layout as the published corpus, plus a
`metadata.json` using compact JSON separators. The published files use
`indent=2`, which puts every integer on its own line and accounts for most of
their 200 MB total; compact encoding is roughly a third of the size with no
information loss.

## 8. Testing

Tests are written before the implementation they cover.

### 8.1 Convention

`compose_sequence` reproduces the section 3 worked example, including the
asymmetry `compose([a,b]) != compose([b,a])`, plus a property test that for
random sequences and every point `x`,

```
compose_sequence(seq, d)[x] == seq[0](seq[1](...seq[-1](x)...))
```

evaluated by folding from the right.

A note for whoever writes these: the obvious-looking property
`compose([p_1, ..., p_n] + [p_n^-1, ..., p_1^-1]) == identity` is **not**
usable. It was measured to hold 200/200 under both the section 3 convention and
the reversed one, because that sequence is self-inverting either way. It would
pass against the very bug this spec exists to prevent. Use the right-fold
property above, which was measured to discriminate.

### 8.2 Registry agreement

For all 94 groups, assert `formula order/degree == constructed group's
order/degree == published metadata.json`. The published-metadata leg is marked
`slow` and network-gated; the first two legs run offline. This is the test that
makes hand-written registry constants safe.

### 8.3 Published-split regression

Recompute targets from `permutation_map` for `s5` and `a5` against published
rows and require 300/300, matching the pre-change measurement in 2.1. This is
the before-and-after check the task asked for, and it must pass unchanged after
the rewrite.

### 8.4 Determinism

- Same seed, same call: identical bytes.
- Same seed, **different generation order** (generate `s3` first, or generate
  lengths in a different sequence): identical bytes. This is the property the
  old scheme failed and is the regression guard for 2.2.
- Generating a single item by index equals that item within a full sweep.

### 8.5 Renderers

For each of the three renderers, across a sample spanning small and large
groups: `parse_answer(render_answer(i)) == i`, and prompts contain every input
element. Cycle notation additionally round-trips non-canonical spellings.

### 8.6 Self-description

Every index appearing in any `input` or `target` is present in the manifest's
`elements`, and no unreferenced index is included. `verify_file` passes on
generated output using only the file.

### 8.7 Failure modes

- A deliberately non-closed element set raises `GroupNotClosedError` with the
  offending indices.
- Unknown group name raises `UnknownGroupError` with a suggestion.
- A task file with an unknown `schema` raises `TaskFileError`.

### 8.8 Token-width instrumentation

Because cycle notation is the default and its width varies per element, every
task record carries a `prompt_chars` field holding its rendered prompt length.
The distribution is therefore recoverable from any task file without
recomputation. A later runner adds tokenizer-specific counts on top. This keeps
the known confound visible in the data rather than hidden in the length axis.

## 9. Deletions and migrations

| Path | Action |
|---|---|
| `gdg/generate_all.py` | Delete; replaced by the registry and `cli.py` |
| `BaseGroupGenerator.generate_dataset` | Delete; replaced by `generate.py` + `export-hf` |
| `BaseGroupGenerator.__init__` global seeding | Delete; replaced by `sampling.py` |
| `BaseGroupGenerator._find_permutation_index` linear scan | Replace with `GroupNotClosedError` |
| `BaseGroupGenerator._compute_composition` | Delegate to `compose.py` |
| `tests/test_data_correctness.py::verify_composition` | Delete (dead and incorrect) |
| `tests/test_base_individual.py::test_composition_correctness` | Rewrite to fetch metadata rather than silently skip |
| `gdg/generators/*` `get_valid_parameters()` | Delete; superseded by the registry (2.10) |
| `gdg/generators/*` `main()` | Delete; they call the removed `generate_dataset`, and `cli.py` replaces them |
| `gdg/generators/*` (remainder) | Keep logic; add annotations and Google docstrings |
| `README.md:116` | Rewrite to section 3, with the worked example |
| `README.md:14,25,128,139` | Correct 58/36 to 72/22 (2.9) |
| `docs/HF_README.md:712,719-722` | Same as `README.md:116` |
| `docs/HF_README.md` class counts | Correct 58/36 to 72/22 |

## 10. HF handover pack (prepared, not executed)

Written under `scripts/hf_handover/`, with nothing run against the live repo:

1. `dataset_card.md` - the corrected card: composition convention per section 3,
   plus a prominent section with copy-pasteable code for fetching
   `metadata.json` alongside a split, addressing 2.6 for the existing v1 data.
2. `dedupe_tc0_nc1.sh` - deletes the `TC0/` and `NC1/` trees, reclaiming the
   measured 16.99 GB. Includes the caveat that
   `load_dataset(..., data_dir="TC0/c10")` is documented at `README.md:102` and
   would break, so consumers need notice.
3. `delete_loading_script.sh` - removes `permutation-groups.py` (2.7).
4. `README.md` - what each script does, in what order, and how to undo it.

## 11. Versioning

The published corpus becomes **v1, frozen as published**: immutable, citable, and
explicitly documented as not bit-reproducible from source, because 2.2 shows it
never was. Output from the new core is **v2**, reproducible per item from
`(group, length, index, seed)`. The `schema` field in the manifest carries the
task-format version independently of the dataset version.

## 12. Deferred

- `gdg eval` for train-from-scratch and for prompted LLMs (two runners over this
  core).
- `gdg report`: accuracy vs length split by complexity class, and an effective
  composition depth threshold analogous to RULER's effective context length.
- Regenerating and uploading a v2 corpus.
- Executing the handover pack.
