# Architecture Overview

## Project Structure

```
Group-Dataset-Generator/
├── gdg/                            # Core package (Group Dataset Generator)
│   ├── bench/                      # Benchmark engine
│   │   ├── compose.py              # Sequence composition and identity
│   │   ├── errors.py               # Error hierarchy
│   │   ├── export_hf.py            # HuggingFace corpus export
│   │   ├── generate.py             # Deterministic sweep generation
│   │   ├── groups.py               # Element construction from a GroupSpec
│   │   ├── protocols.py            # Structural interfaces
│   │   ├── registry.py             # Declarative spec for all 94 groups
│   │   ├── render/                 # Sequence renderers
│   │   │   ├── cycle.py            # Cycle notation (the default)
│   │   │   ├── index.py            # Raw indices, as published in v1
│   │   │   └── inline.py           # Fixed-width one-line arrays
│   │   ├── sampling.py             # Per-item deterministic RNG derivation
│   │   ├── table.py                # Cached group table
│   │   ├── task.py                 # Self-describing JSONL task files
│   │   └── verify.py               # Independent recomputation of a task file
│   ├── cli.py                      # Command-line entry point (the gdg command)
│   └── generators/                 # Element generators, one per family
│       ├── alternating.py          # Alternating groups (A3-A9)
│       ├── cyclic.py               # Cyclic groups (C2-C30)
│       ├── dihedral.py             # Dihedral groups (D3-D20)
│       ├── elementary_abelian.py   # Elementary abelian groups (Z_p^k)
│       ├── frobenius.py            # Frobenius groups (F20, F21)
│       ├── klein.py                # Klein four-group (V4)
│       ├── mathieu.py              # Mathieu groups (M11, M12)
│       ├── psl.py                  # Projective special linear groups
│       ├── quaternion.py           # Quaternion groups (Q8, Q16, Q32)
│       └── symmetric.py            # Symmetric groups (S3-S9)
│
├── tests/                          # Test suite
│   ├── bench/                      # Benchmark engine tests
│   ├── generators/                 # Per-family generator tests
│   ├── test_base_individual.py     # Shared per-group assertions
│   ├── test_data_correctness.py    # Published-data validation
│   └── test_hf_streaming.py        # HuggingFace streaming tests
│
├── scripts/                        # Utility scripts
│   ├── build_group_table.py        # Regenerate the cached group table
│   ├── delete_hf_datasets.sh       # Delete from HuggingFace
│   ├── upload_datasets.sh          # Upload to HuggingFace
│   └── upload_datasets_optimized.sh
│
├── examples/                       # Usage examples
│   ├── local_examples.py           # Local loading examples
│   └── streaming_examples.py       # HuggingFace streaming examples
│
├── docs/                           # Documentation
│   ├── ARCHITECTURE.md             # This file
│   ├── CONTRIBUTING.md             # Contribution guide
│   └── HF_README.md                # HuggingFace dataset card
│
└── datasets/                       # Generated datasets (git-ignored)
```

## Key Components

### Registry

`gdg/bench/registry.py` holds one `GroupSpec` per published group: its family,
its construction parameters, and whether it is solvable. Degree and order are
derived from the spec rather than stored, so they cannot drift from the group
that is actually built. Selectors resolve names, families, complexity classes
and degree cohorts against this single source of truth.

### Group generators

Each module in `gdg/generators/` conforms to the `GroupGenerator` Protocol in
`gdg/bench/protocols.py`. Conformance is structural, not by inheritance: a
generator is any object exposing the module-level functions the Protocol
declares. `gdg/bench/groups.py` turns a `GroupSpec` into the group's elements by
dispatching on the spec's family.

### Composition

`gdg/bench/compose.py` composes a sequence of permutations in one-line notation.
For an input sequence `[p_1, ..., p_n]` the result is `p_1 . p_2 . ... . p_n`,
meaning `result(x) = p_1(p_2(...p_n(x)...))`: the last element listed acts on the
point first. See the worked example in the top-level README.

### Sampling

`gdg/bench/sampling.py` derives an independent RNG per item from
`(group, length, index, seed)`. Items are therefore reproducible individually
and do not depend on generation order or on global numpy state.

### Data format

Each published dataset row contains:
- `input_sequence`: Space-separated permutation IDs
- `target`: Result of composing all permutations in the sequence
- `sequence_length`: Number of permutations in the sequence
- `group_degree`: Size of the permutation (e.g. S7 has degree 7)
- `group_order`: Total number of elements in the group
- `group_type`: Name of the group family

Generated task files use the self-describing JSONL format in
`gdg/bench/task.py`, whose `schema` field versions the format independently of
the dataset.

## Design Principles

1. **Modularity**: Each group family has its own generator
2. **Structural typing**: Interfaces are Protocols, not base classes
3. **Efficiency**: Uses numpy arrays for fast computation
4. **Scalability**: Supports groups up to ~10^5 elements
5. **Reproducibility**: Per-item seeding, independent of generation order

## Testing Strategy

- **Unit Tests**: Each generator and each engine module has its own tests
- **Data Validation**: Recomputed targets are checked against the published data
- **Documentation Tests**: `tests/bench/test_docs.py` checks the claims in the
  docs against the code and the filesystem
- **HuggingFace Tests**: Verifies streaming functionality (marked `network`)
