# Expressivity roadmap: benchmarking beyond TC0 vs NC1

Status: design memo (2026-08). Prompted by Merrill, Jiang, Li, Lin & Sabharwal,
"Why Are Linear RNNs More Parallelizable?" (ICML 2026, arXiv:2603.03612,
downloaded to ~/Papers/2603.03612.pdf), which sharpens the class ladder this
dataset should eventually cover and - usefully for us - evaluates its theory
on exactly two synthetic probes that gdg does not ship yet.

## 1. What "benchmarking a complexity class" can honestly mean

gdg's existing design generalizes. The current benchmark rests on one schema:

1. Pick a problem **complete for the class under FO / AC0 reductions** - so
   solving it at scale implies (up to those weak reductions) everything in
   the class. Order alone never suffices; completeness is the load-bearing
   property, exactly as the word problem's NC1-completeness (Barrington 1989)
   is load-bearing today.
2. Sample instances **i.i.d. from a seeded generator with difficulty knobs**
   (RULER/MQAR-style), with **exact machine-checkable ground truth**.
3. Interpret results as **scaling curves, not point accuracies**: the class
   story predicts where accuracy-vs-depth curves collapse for architectures
   whose forward pass sits in a smaller class.

Three caveats that must ship with any extension, prominently:

- **Worst-case vs average-case.** Completeness is a worst-case notion; random
  instances of a complete problem can be easy (crypto-hard average-case
  distributions are known only for a few problems). We mitigate with
  adversarial knobs (below) and honesty in the docs; we cannot eliminate it.
- **Proven vs conjectural separations.** PARITY not in AC0 (Ajtai 1983;
  Furst-Saxe-Sipser 1984) and MOD_q not in AC0[p] (Razborov 1987; Smolensky
  1987) are proven; ACC0 vs TC0 is open (best known: NEXP not in ACC0,
  Williams 2011); TC0 vs NC1, NC1 vs L, L vs NL, NC vs P, P vs NP are open.
  A benchmark gap is evidence about architectures, not a complexity proof.
- **Chain of thought changes the class.** The ladder bounds the single
  forward pass of a log-precision model. With t(n) CoT tokens a transformer
  climbs toward TIME(poly) (Merrill & Sabharwal, "The Expressive Power of
  Transformers with Chain of Thought", 2024). So every track needs a
  **no-CoT mode** (direct answer, tiny max_tokens - probes the forward-pass
  class) and a **CoT-budget mode** where the measured quantity is *how the
  required token budget grows with depth*. Our current leaderboard is
  CoT-budgeted at 4096 tokens; a no-CoT track is a one-flag change to the
  runner.

## 2. The unifying construction: iterated products, with the algebra as the knob

Everything from CC0 to GapL is reachable by one format gdg already has -
"compose this sequence of elements" - by swapping what the elements are:

| elements | regime | query | class of the task | completeness |
|---|---|---|---|---|
| abelian group elements | fixed group | product | CC0 / MOD_m counting | MOD_m (Smolensky-separated from MOD_q) |
| solvable group elements | fixed group | product | ACC0 | Barrington-Therien 1988 |
| non-solvable group elements | fixed group | product | **NC1** | Barrington 1989 (shipped: 22 groups) |
| d x d boolean matrices, d fixed | fixed d | product entry | NC1 | cited as standard in arXiv:2603.03612 |
| 3 x 3 integer matrices, entries {-1,0,1} | fixed d = 3 | (0,0) entry = 0? | **ENC1** (C=NC1) | Caussinus-McKenzie-Therien-Vollmer 1998, Cor 3.4 |
| same | fixed d = 3 | (0,0) entry > 0? | **PNC1** | same; via Ben-Or & Cleve 1992 width-3 programs |
| same | fixed d = 3 | entry value | GapNC1-complete | same |
| transformations of [n] (functions, not bijections) | n grows with input | image of a point | **L** | = deterministic pointer chasing; Def 11 of arXiv:2603.03612 is the edge-list rendering |
| n x n boolean matrices | n grows | product entry | **NL** | iterated boolean product = transitive closure = STCON (Immerman 1988 / Szelepcsenyi 1988 for coNL) |
| n x n integer matrices | n grows | entry value | GapL / DET | Cook 1985; Toda; determinant-complete |

The ladder in the paper (their Section 2, with uniformity):
TC0 <= NC1 <= ENC1 <= PNC1 <= L <= NC2 <= ... <= NC <= P, and their Figure 1
assigns architectures to rungs: transformers ~ TC0; permutation-diagonal
LRNNs (Mamba-2-style) ~ NC1; DPLR LRNNs (DeltaNet, RWKV-7) ~ PNC1;
log-precision nonlinear RNNs ~ L; poly-precision nonlinear RNNs ~ P. Their own
experiments train small models on exactly two probes: **IMM** (iterated 3x3
integer matrix multiplication, PNC1) and **DGC** (sorted deterministic graph
connectivity, L). Those two families are therefore the highest-leverage
additions: they let our leaderboard test the paper's architecture predictions
directly (e.g. DeltaNet/RWKV-7 vs Mamba on IMM; everything vs an LSTM on DGC).

## 3. Class-by-class menu

Format sketches assume gdg conventions: per-item seeding from
(schema, family, knobs, index, seed); JSONL tasks with self-describing
manifests; a verifier that recomputes every answer from the file alone.

### AC0 (control tier)
- **Problems**: pointer lookup / key-value recall (MQAR-shaped); word
  problems of aperiodic monoids (Barrington-Therien: aperiodic => AC0).
- **Knobs**: table size, distractor count.
- **Role**: floor/control - every architecture should pass; failures indicate
  formatting problems, not expressivity.

### CC0 / ACC0, graded (quick win - data already computed)
- **Problems**: the shipped 72 solvable groups. The word problem of a fixed
  solvable group is in ACC0 (Barrington-Therien 1988); cyclic groups are pure
  MOD_m counting.
- **Granularity ("ACC^{0..N}" reading)**: grade by **derived length** and
  **nilpotency class**: abelian (length 1: c*, z*, v4) < metabelian
  (length 2: dihedral, quaternion, f20, f21, a4/psl2_3) < length 3 (s4).
  The 2026-08 audit already computed every derived series; exposing
  `derived_length` and `nilpotency_class` as registry/metadata fields is a
  data-only change. Within the abelian rung, MOD_p vs MOD_q (c2/c3/c5 ladders)
  is the one place where *unconditional* lower-bound structure exists
  (Smolensky), which no other rung of the whole roadmap offers.
- **Status**: shipped; needs only the metadata fields + docs.

### TC0-complete tier (small new family)
- **Problems**: iterated addition (sum of n w-bit integers; MAJORITY is the
  special case w=1 answered by the top bit), sorting, and iterated
  multiplication (in uniform TC0 by Hesse 2001 / Hesse-Allender-Barrington
  2002 - the hardest natural member).
- **Knobs**: count n, bit width w, output form (full value / mod m / top bit).
- **Why**: today TC0 is only the *label of the easy side*; a TC0-complete
  family tests whether a model saturates its own class before asking it to
  fail upward. Verifier: exact big-int arithmetic, trivial.

### NC1 (shipped; add one format-diversity alternate)
- **Shipped**: 22 non-solvable word problems.
- **Alternate format**: Boolean Formula Value Problem (Buss 1987,
  NC1-complete under AC0 reductions): serialized balanced formulas, knobs =
  size, depth, basis. Guards against format-specific artifacts in the
  permutation rendering.

### ENC1 / PNC1 / GapNC1 (new family, highest priority)
- **Problem**: IMM - product of n 3x3 integer matrices with entries in
  {-1,0,1}; queries: entry value (GapNC1-complete), "= 0" (ENC1-complete),
  "> 0" (PNC1-complete) - Caussinus et al. 1998 Cor 3.4, exactly as used in
  arXiv:2603.03612 (their Proposition 3, their IMM experiments).
- **Format**: elements rendered as 9-tuples (inline renderer generalizes);
  answer = integer (value query) or yes/no.
- **Knobs**: n (length), dimension d (2 = easier regime, 3 = complete, d > 3
  same class), entry range, query type, optional "mod m" reduction (drops it
  back toward CC0 - a beautiful *within-family* class dial).
- **Verifier**: streaming exact product (entries grow linearly in bits; cap
  or use mod-m variants for bounded output).
- **Why first**: separates the DPLR vs PD LRNN prediction on our leaderboard.

### L (new family, second priority)
- **Problem**: **sorted deterministic graph connectivity** (arXiv:2603.03612
  Def 11): edge list (i_1 -> j_1), ..., (i_n -> j_n), out-degree <= 1, i's
  strictly increasing; query "does s reach t?". L-complete under FO
  reductions (their Prop 2; via Jones 1975 / Cook-McKenzie 1987).
- **Equivalent gdg-native rendering**: iterated composition of *functions*
  on [k] applied to a start point (transformation monoid instead of a group)
  - the sorted-edge form is what their experiments use; both should ship.
- **Alternates**: tree isomorphism (Lindell 1992); undirected reachability
  (Reingold 2005, USTCON in L).
- **Knobs**: node count, true-path length, distractor chains, answer balance.
- **Shortcut risks**: reachability parity of answers, degree statistics -
  balance positives/negatives by construction and match distractor lengths.

### NL (new family)
- **Problems**: directed s-t reachability on arbitrary digraphs (edge list;
  NL-complete under FO); 2-SAT as an alternate.
- **Knobs**: n, edge density (percolation-near-threshold instances are the
  interesting regime), path length, encoding order (sorted vs shuffled edges
  - shuffling is what pushes it past the L trick above).
- **Verifier**: BFS.

### NC^k ladder, k = 1..N (granularity mechanism)
- **Problem**: depth-budgeted **Circuit Value Problem**: a topologically
  sorted fan-in-2 gate list of size poly(n) and depth ~ log^k(n); answer =
  output gate value. Evaluating depth-d circuits takes depth ~d, and CVP
  restricted this way is the canonical NC^k-hard evaluation family
  (uniformity caveats per Greenlaw-Hoover-Ruzzo 1995, whose compendium is
  the reference to cite); unrestricted CVP is P-complete (Ladner 1975).
- **Knobs**: **depth exponent k** (the user-facing NC^{1..N} dial), size,
  basis (monotone / NAND / full), fan-out.
- **Note**: k >= 2 subsumes NL (NL <= AC1 <= NC2), so this one family covers
  the "AC^k/TC^k/NC^k" granularity ask; TC^k variants = same skeleton with
  MAJORITY gates.

### P (new family)
- **Problems**: CVP unrestricted (Ladner 1975), monotone CVP (Goldschlager
  1977), GEN, Horn-SAT. The topologically sorted gate-list rendering is
  sequence-native and streams left to right, matching how arXiv:2603.03612
  builds its P-completeness for poly-precision nonlinear RNNs (Cor 2).
- **Knobs**: size, depth, alternation structure.

### PH levels and NP (exploratory tier - ship with warnings)
- **Sigma_k-SAT** gives a graded polynomial-hierarchy dial PH^{1..N}
  (k = 1 is NP: SAT); **planted k-SAT** near the satisfiability threshold
  (alpha ~ 4.267 for 3-SAT) with the *assignment* (not the bit) as the
  answer keeps verification trivial and label balance moot.
- **Honest framing**: worst-case completeness says nothing about our sampled
  distributions; planted instances can be easy; this tier measures "search
  at scale under verification asymmetry", not class membership. Keep it out
  of headline class claims.

### Counting classes (orthogonal axis)
- **#NC1/GapNC1**: IMM entry value (above). **GapL/DET**: iterated n x n
  integer matrix products / determinant (Cook 1985). **#P**: permanent -
  tiny planted instances only, exploratory.

## 4. Granularity and orthogonal dials, summarized

| dial | classes it grades | mechanism |
|---|---|---|
| derived length / nilpotency class | inside ACC0 | pick groups (data already computed) |
| MOD_p vs MOD_q | inside CC0 | cyclic/elementary-abelian primes (Smolensky: unconditional) |
| matrix query (value / =0 / >0 / mod m) | GapNC1 / ENC1 / PNC1 / CC0 | one IMM family |
| dimension regime (fixed d vs growing n) | NC1-ish vs NL/GapL | same skeleton |
| depth exponent k in CVP | NC^1..NC^N..P | depth budget |
| quantifier alternations | NP..PH^N | Sigma_k-SAT |
| sequence length / path length | within every class | the RULER axis, already shipped |
| CoT budget | protocol, not class | no-CoT vs budgeted tracks; measure tokens-to-solve growth |

## 5. Implementation sketch in gdg (in priority order)

1. **Metadata quick win** (hours): add `derived_length`, `nilpotency_class`
   to the registry/metadata for the 94 groups; document the ACC0 grading.
   Also relabel docs: solvable => "ACC0 (subset of TC0)" - the labels are
   currently coarse on the easy side.
2. **`imm` family** (days): `MatrixProblemSpec(d, entry_range, query, mod)`;
   generator + streaming verifier + inline-style renderer; ENC1/PNC1/GapNC1
   presets; export path mirroring the group corpus (100k/20k splits).
   Leaderboard track: rerun the current roster + DeltaNet/RWKV-7-style local
   models to test the arXiv:2603.03612 prediction empirically.
3. **`dgc` family** (days): sorted deterministic connectivity per their
   Def 11 + the function-composition rendering; balanced positives/negatives.
4. **`cvp` family with depth dial** (a week, incl. instance-shape design
   against shortcuts): covers NC^k granularity + P at the top.
5. **`reach` (NL) and `bfvp` (NC1 alternate)** (days each).
6. **Protocol work** (small): `--max-tokens 16`-style no-CoT track in the
   runner; leaderboard reports both tracks; tokens-to-solve curves for the
   CoT track.
7. **Registry generalization**: `ProblemSpec` protocol over families
   (`group`, `imm`, `dgc`, `cvp`, `reach`, ...), keeping the group registry
   untouched; verify-first design (a family lands only with its
   verify-from-file-alone checker, per this repo's standing rule).

## 6. References

- Ajtai 1983; Furst, Saxe & Sipser 1984 - PARITY not in AC0.
- Razborov 1987; Smolensky 1987 - MOD_p lower bounds; AC0[p] vs MOD_q.
- Barrington 1989 - width-5 branching programs; S5 word problem NC1-complete.
- Barrington & Therien 1988 - programs over monoids: aperiodic = AC0,
  solvable = ACC0, non-solvable = NC1.
- Ben-Or & Cleve 1992 - width-3 registers compute arithmetic formulas.
- Buss 1987 - Boolean formula value problem is NC1-complete.
- Caussinus, McKenzie, Therien & Vollmer 1998 - GapNC1, ENC1 (C=NC1), PNC1;
  3x3 IMM completeness (Cor 3.4).
- Cook 1985 - DET and the complexity of the determinant.
- Jones 1975; Cook & McKenzie 1987 - deterministic connectivity L-complete.
- Lindell 1992 - tree canonization in L.
- Reingold 2005 - USTCON in L.
- Immerman 1988; Szelepcsenyi 1988 - NL = coNL.
- Ladner 1975 - CVP P-complete; Goldschlager 1977 - monotone/planar CVP;
  Greenlaw, Hoover & Ruzzo 1995 - P-completeness compendium.
- Hesse 2001; Hesse, Allender & Barrington 2002 - division and iterated
  multiplication in uniform TC0.
- Williams 2011 - NEXP not in ACC0.
- Merrill & Sabharwal 2023/2024 - log-precision transformers in uniform TC0;
  CoT expressivity; "The Illusion of State in State-Space Models".
- Merrill, Jiang, Li, Lin & Sabharwal 2026 (arXiv:2603.03612) - LRNNs in
  PNC1; PD-LRNNs NC1; DPLR-LRNNs PNC1-complete; log-precision nonlinear RNNs
  L-complete (sorted deterministic graph connectivity); poly-precision
  nonlinear RNNs P-complete; IMM + DGC as empirical probes.
- Liu, Ash, Goel, Krishnamurthy & Zhang 2023 - shortcuts to automata
  (why length generalization, not in-distribution accuracy, is the signal).
