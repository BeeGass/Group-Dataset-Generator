# Group Theory Dataset Generator

A comprehensive Python framework for generating permutation composition datasets across 94 mathematical groups, organized by computational complexity classes (TC⁰/NC¹).


**Dataset Repository**: [BeeGass/Group-Theory-Collection](https://huggingface.co/datasets/BeeGass/Group-Theory-Collection)

## Overview

This project generates datasets for studying the computational boundaries between solvable (TC⁰) and non-solvable (NC¹) groups, providing:

### Dataset Composition: 94 Groups Across 10 Families

**TC⁰ (Solvable) - 72 Groups:**

> The split is 72 solvable / 22 non-solvable. Earlier revisions of this file
> said 58 / 36, which contradicted both the enumerated lists below and the code.

- **Symmetric Groups**: $S_3$, $S_4$
- **Alternating Groups**: $A_3$, $A_4$
- **Cyclic Groups**: $C_2$ through $C_{30}$ (29 groups)
- **Dihedral Groups**: $D_3$ through $D_{20}$ (18 groups)
- **Klein Four-Group**: $V_4$ (isomorphic to $\mathbb{Z}_2^2$)
- **Quaternion Groups**: $Q_8$, $Q_{16}$, $Q_{32}$ — defective in the published v1 data, see [Known defect in v1](#known-defect-in-v1-three-quaternion-configs)
- **Elementary Abelian**: $\mathbb{Z}_2^k$ for $k \in \{1,2,3,4,5\}$, $\mathbb{Z}_3^k$ for $k \in \{1,2,3,4\}$, $\mathbb{Z}_5^k$ for $k \in \{1,2,3,4\}$ (13 groups)
- **Frobenius Groups**: $F_{20}$, $F_{21}$
- **Projective Special Linear**: $\text{PSL}(2,2)$, $\text{PSL}(2,3)$

**NC¹ (Non-Solvable) - 22 Groups:**
- **Symmetric Groups**: $S_5$ through $S_9$
- **Alternating Groups**: $A_5$ through $A_9$
- **Projective Special Linear**: $\text{PSL}(2,4)$, $\text{PSL}(2,5)$, $\text{PSL}(2,7)$, $\text{PSL}(2,8)$, $\text{PSL}(2,9)$, $\text{PSL}(2,11)$, $\text{PSL}(3,2)$, $\text{PSL}(3,3)$, $\text{PSL}(3,4)$, $\text{PSL}(3,5)$ — four are defective in the published v1 data, see [Known defect in v1](#known-defect-in-v1-four-psl-groups)
- **Mathieu Groups**: $M_{11}$, $M_{12}$

All datasets contain variable sequence lengths (uniformly distributed between 3 and 1024 permutations), suitable for studying state-space models and transformer architectures across different context lengths.

## Features

- Fast dataset generation using parallel processing
- Direct upload to HuggingFace Hub
- Configurable sequence lengths and dataset sizes
- Comprehensive test suite
- Multiple dataset loading options

## Installation

```bash
# Clone the repository
git clone https://github.com/BeeGass/Group-Dataset-Generator.git
cd Group-Dataset-Generator

# Install dependencies using uv (recommended)
uv pip install -e .

# Or using pip
pip install -e .
```

## Quick Start

### Generate a benchmark sweep

```bash
gdg groups --cohorts                      # degree-matched TC0/NC1 cohorts
gdg generate --group s5 --lengths 4,8,16,32,64 --n 200 --seed 0 --out tasks.jsonl
gdg verify tasks.jsonl                    # recompute every target
gdg export-hf --group s5 --out data/s5    # corpus dump layout
```

Generation is deterministic given `--seed`, needs no network, and does not
depend on generation order.

### Load Datasets from HuggingFace

```python
from datasets import load_dataset

# Load specific group datasets
s5_dataset = load_dataset("BeeGass/Group-Theory-Collection", name="s5")
a4_dataset = load_dataset("BeeGass/Group-Theory-Collection", name="a4")
m11_dataset = load_dataset("BeeGass/Group-Theory-Collection", name="m11")

# Access train/test splits
train_data = s5_dataset["train"]
test_data = s5_dataset["test"]

# Example data point (sequences have variable lengths)
print(train_data[0])
# {
#     'input_sequence': '23 45 12 ... (variable number of permutation IDs)',
#     'target': '67',
#     'sequence_length': 512,  # Varies from 3 to 1024
#     'group_degree': 5,
#     'group_order': 120,
#     'group_type': 'symmetric'
# }

# Load datasets from complexity class directories
tc0_cyclic = load_dataset("BeeGass/Group-Theory-Collection", data_dir="TC0/c10")
nc1_symmetric = load_dataset("BeeGass/Group-Theory-Collection", data_dir="NC1/s7")
```

## Dataset Structure

Each dataset contains:
- `input_sequence`: Space-separated permutation IDs (variable length)
- `target`: The ID of the resulting permutation after composition
- `sequence_length`: Number of permutations in the sequence (3 to 1024)
- `group_degree`: Number of elements the group acts on
- `group_order`: Total number of elements in the group
- `group_type`: Type of mathematical group

## Composition Convention

For an input sequence $[p_1, p_2, \ldots, p_n]$ the target is

$$\text{result} = p_1 \circ p_2 \circ \cdots \circ p_n, \qquad \text{result}(x) = p_1(p_2(\ldots p_n(x)\ldots))$$

**The last element listed acts on the point first.** Permutations are stored in
one-line notation, so `p[i]` is the image of `i`, and the composition is

```python
result = np.arange(degree)
for p in perms:
    result = result[p]
```

### Worked example

In $S_3$, take $a = [1,2,0] = (0\,1\,2)$ and $b = [1,0,2] = (0\,1)$:

| sequence | result | cycle notation |
|---|---|---|
| `[a, b]` | `[2, 1, 0]` | $(0\,2)$ |
| `[b, a]` | `[0, 2, 1]` | $(1\,2)$ |

The two differ, so this example distinguishes the convention from its reverse.
Checking the first: $b(0) = 1$, then $a(1) = 2$, so $\text{result}(0) = 2$ —
matching `[2,1,0][0] = 2`. The element listed last, $b$, acted first.

## Dataset versions

**v1 — frozen at Hub revision `878908af`.** The original 94 groups, 100 000
train / 20 000 test rows each. Immutable and citable by revision. It is *not*
bit-reproducible from source: generation used a global RNG seed, so output
depended on which groups were generated first in the same process. Seven of
its configs hold the wrong group (see the defect sections below).

**v2 — the published dataset.** Regenerated with `gdg export-hf` at master
seed 0: reproducible per item from `(group, length, index, seed)`, independent
of generation order and of global numpy state. Fixes all seven defective
configs, adds `complexity_class` to every `metadata.json`, writes compact
metadata, and drops the duplicated `TC0/`/`NC1/` trees (filter on
`complexity_class` instead). The task-file `schema` field versions the format
separately from the dataset.

Targets are unchanged between v1 and v2 for 87 of the 94 groups; only the
sampling scheme differs. The seven exceptions — four PSL configs and the three
quaternion configs — are documented in the sections below.

### Known defect in v1: four PSL groups

`psl2_4`, `psl2_8`, `psl2_9` and `psl3_4` do **not** contain the group their name
claims. Their generator used elementary matrices with prime-field coefficients,
which over $\mathbb{F}_{p^n}$ with $n > 1$ generate only a proper subgroup:

| group | should be | v1 actually contains |
|---|---|---|
| `psl2_4` | PSL(2,4), order 60 | a solvable group of order 10 |
| `psl2_8` | PSL(2,8), order 504 | a solvable group of order 18 |
| `psl2_9` | PSL(2,9), order 360 | $A_5$, order 60 |
| `psl3_4` | PSL(3,4), order 20160 | PSL(2,7), order 168 |

Two of these are **solvable groups filed under NC¹**, and `psl2_4` acts on 5
points, so it lands in the degree-5 cohort alongside $S_5$ and $A_5$. Any
TC⁰-versus-NC¹ result computed over the v1 NC¹ set is contaminated. `psl2_9` and
`psl3_4` duplicate `a5` and `psl2_7`.

Groups with prime $q$ were never affected and remain valid. If you have used
these four, exclude them and re-run; v2 builds them correctly.

### Known defect in v1: three quaternion configs

`q8`, `q16` and `q32` do **not** contain generalized quaternion groups. The
generator dropped the $b^2 = a^{2^{k-2}}$ relation — every $a^i b$ element it
built squares to the identity — so the enumerated group satisfies the dihedral
presentation instead:

| group | should be | v1 actually contains |
|---|---|---|
| `q8` | Q8, order 8 — exactly one involution | D4, order 8 — five involutions, regular representation |
| `q16` | Q16, order 16 — exactly one involution | D8, order 16 — nine involutions, regular representation |
| `q32` | Q32, order 32 — exactly one involution | D16, order 32 — seventeen involutions, regular representation |

Orders, degrees and targets are internally consistent, and dihedral 2-groups
are solvable, so the TC⁰ label still holds. But every "quaternion" conclusion
drawn from v1 is really about dihedral groups, and the three configs duplicate
`d4`, `d8` and `d16` abstractly (in the regular rather than natural
representation). You can verify from the data alone: count elements $p$ with
$p[p] = \mathrm{id}$ in `q8`'s `permutation_map` — five involutions, where Q8
must have exactly one. v2 builds the true quaternion groups; v1 targets for
these three configs are void by design.

### Isomorphic duplicates in the inventory

Several configs name the same abstract group, and some name the same
permutation group outright. This is deliberate where the actions differ — the
benchmark's prompt width and index space depend on the action, so
$\text{PSL}(2,5)$ on 6 points and $A_5$ on 5 points are distinct datapoints —
but it means per-class aggregates weight abstract groups by how many names
they carry. `gdg.bench.registry` publishes the facts as data:

- `SAME_PERMUTATION_GROUP`: configs that are literally the same subgroup of
  the same symmetric group (`psl3_2` ≡ `psl2_7` index-for-index; `a5` ≡
  `psl2_4` as sets; also `d3`/`s3`/`psl2_2`, `a4`/`psl2_3`, `a3`/`c3`/`z3_1`,
  `v4`/`z2_2`, `c2`/`z2_1`, `c5`/`z5_1`). Only the name, index order and
  sampling stream differ; treat each cluster as one datapoint.
- `ISOMORPHISM_CLASSES`: additionally merges different faithful actions of one
  abstract group (`a5`/`psl2_4`/`psl2_5`; `a6`/`psl2_9`). The 22 non-solvable
  configs realise 18 distinct abstract groups.

Degree-matched cohorts double-count two clusters (`psl2_7`/`psl3_2` at degree
8, `a5`/`psl2_4` at degree 5); dedupe by the tables above before averaging.
The v1 quaternion defect used to add three accidental duplicates
(`q8`/`q16`/`q32` were `d4`/`d8`/`d16` in regular representation); the fixed
generator's true quaternion groups duplicate nothing.

## Dataset Organization

The datasets are organized in three ways on HuggingFace:

1. **`data/`** - All 94 individual group datasets in flat structure
2. **`TC0/`** - 72 solvable groups (TC⁰ complexity class)
3. **`NC1/`** - 22 non-solvable groups (NC¹ complexity class)

### Complete Group Inventory

**TC⁰ Groups (72 total):**
- Cyclic: $C_2$ through $C_{30}$ (29 groups)
- Dihedral: $D_3$ through $D_{20}$ (18 groups)
- Symmetric (solvable): $S_3$, $S_4$
- Alternating (solvable): $A_3$, $A_4$
- Klein: $V_4$ (isomorphic to $\mathbb{Z}_2^2$)
- Quaternion: $Q_8$, $Q_{16}$, $Q_{32}$ — defective in the published v1 data, see [Known defect in v1](#known-defect-in-v1-three-quaternion-configs)
- Elementary Abelian: $\mathbb{Z}_p^k$ for various primes and powers (13 groups)
- Frobenius: $F_{20}$, $F_{21}$
- PSL (solvable): $\text{PSL}(2,2)$, $\text{PSL}(2,3)$

**NC¹ Groups (22 total):**
- Symmetric (non-solvable): $S_5$, $S_6$, $S_7$, $S_8$, $S_9$
- Alternating (non-solvable): $A_5$, $A_6$, $A_7$, $A_8$, $A_9$
- PSL (non-solvable): $\text{PSL}(2,q)$ for $q \in \{4,5,7,8,9,11\}$, $\text{PSL}(3,q)$ for $q \in \{2,3,4,5\}$ — four are defective in the published v1 data, see [Known defect in v1](#known-defect-in-v1-four-psl-groups)
- Mathieu: $M_{11}$, $M_{12}$

## Examples

Run the streaming examples:

```bash
# Test streaming from HuggingFace
uv run python examples/streaming_examples.py
```

## Testing

Run the test suite:

```bash
# Fast suite: no network, no slow paths
uv run pytest -m "not network and not slow"

# A single module
uv run pytest tests/bench/test_compose.py -v
```

## Project Structure

```
Group-Dataset-Generator/
├── gdg/                            # Core package (Group Dataset Generator)
│   ├── bench/                      # Benchmark engine
│   │   ├── compose.py              # Sequence composition
│   │   ├── errors.py               # Error hierarchy
│   │   ├── export_hf.py            # HuggingFace corpus export
│   │   ├── generate.py             # Deterministic sweep generation
│   │   ├── groups.py               # Element construction from a spec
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
│       ├── alternating.py          # Alternating groups (An)
│       ├── cyclic.py               # Cyclic groups (Cn)
│       ├── dihedral.py             # Dihedral groups (Dn)
│       ├── elementary_abelian.py   # Elementary abelian (Zp^k)
│       ├── frobenius.py            # Frobenius groups (Fn)
│       ├── klein.py                # Klein four-group (V4)
│       ├── mathieu.py              # Mathieu groups (M11, M12)
│       ├── psl.py                  # Projective special linear groups
│       ├── quaternion.py           # Quaternion groups (Qn)
│       └── symmetric.py            # Symmetric groups (Sn)
├── scripts/                        # Utility scripts
│   ├── build_group_table.py        # Regenerate the cached group table
│   ├── delete_hf_datasets.sh       # Delete from HuggingFace
│   ├── upload_datasets.sh          # Upload to HuggingFace
│   └── upload_datasets_optimized.sh
├── examples/                       # Usage examples
│   ├── local_examples.py           # Local loading examples
│   └── streaming_examples.py       # Streaming usage examples
├── tests/                          # Test suite
│   ├── bench/                      # Benchmark engine tests
│   └── generators/                 # Per-family generator tests
├── docs/                           # Documentation
│   ├── ARCHITECTURE.md             # Design overview
│   ├── CONTRIBUTING.md             # Contribution guide
│   └── HF_README.md                # HuggingFace dataset card
├── pyproject.toml                  # Project configuration
└── README.md                       # This file
```

## Methodology

1. **Generation**: The framework generates all permutations for a given group and assigns unique identifiers
2. **Composition**: Random sequences of permutations are created with their composed result
3. **Storage**: Data is saved in Arrow format for efficient loading
4. **Distribution**: Datasets are uploaded to HuggingFace for accessibility

## Contributing

Contributions are welcome. Please submit a Pull Request for any proposed changes.

## License

This project is licensed under the MIT License.

## Citation

If you use this dataset in your research, please cite:

```bibtex
@dataset{gass2024groupthoery,
  author = {Bryan Gass},
  title = {Group Theory Collection},
  year = {2024},
  publisher = {Hugging Face},
  url = {https://huggingface.co/datasets/BeeGass/Group-Theory-Collection}
}

@software{gass2024generator,
  author = {Bryan Gass},
  title = {Group Theory Dataset Generator},
  year = {2024},
  url = {https://github.com/BeeGass/Group-Dataset-Generator}
}
```

## Acknowledgments

This project was inspired by the work of [William Merrill](https://github.com/viking-sudo-rm) and his paper ["The Illusion of State in State-Space Models"](https://arxiv.org/abs/2404.08819), which explores the computational properties of state-space models through group theory.

Built with:
- [SymPy](https://www.sympy.org/) for group theory computations
- [HuggingFace Datasets](https://huggingface.co/docs/datasets/) for data handling
- [PyArrow](https://arrow.apache.org/docs/python/) for efficient storage
