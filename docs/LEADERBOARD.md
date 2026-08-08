# GDG composition leaderboard

Accuracy of open-weight models on the group-composition task, generated and
scored by this repo. The benchmark is fully synthetic and configurable
(RULER/MQAR-style): difficulty is set by the group's complexity class and
order, the sequence-length ladder, and the cell size - see "Protocol" for the
frozen v0 settings and "Reproduce" for exact commands.

## Results (protocol v0)

<!-- LEADERBOARD:BEGIN -->
(populated by scripts/aggregate_leaderboard.py)
<!-- LEADERBOARD:END -->

- **score**: macro-average accuracy over all 25 (group, length) cells.
- **TC0 / NC1**: macro-average over the solvable / non-solvable groups' cells.
- **L50**: largest tested length at which the model still reaches >= 0.5
  accuracy on at least one group of that class - a RULER-style depth summary.
- Per-cell tables and full per-task receipts (every completion, prediction and
  target) ship with the dataset under `leaderboard/v0/` on the Hub.

## Protocol v0 (frozen)

| knob | value |
|---|---|
| groups | c10, d10 (TC0); psl2_9, s5, m11 (NC1) |
| lengths | 2, 4, 8, 16, 32 |
| tasks per cell | 20 (500 per model) |
| master seed | 0 (same tasks for every model, bit-for-bit) |
| renderer | cycle |
| decoding | temperature 0, max_tokens 4096 |
| system prompt | the runner's default (work step by step, end with the answer) |
| scoring | runner extracts the final answer span (last \boxed{...} content or
last cycle-notation span), renderer.parse_answer resolves it to an element
index, exact match against the target; unparseable scores 0 |

The degree-10 triple c10 / d10 / psl2_9 holds prompt width fixed across the
complexity boundary (same 10 point labels; orders 10, 20 and 360), so a
TC0-vs-NC1 gap there is not a formatting artifact. s5 and m11 add order and
width spread. Models see identical prompts in identical order.

## Reproduce

Any OpenAI-compatible endpoint works. Local, fully open stack (llama.cpp):

```bash
llama-server -m model.gguf --port 8089 -c 16384 -ngl 99 --temp 0 -np 4 &
.venv/bin/python scripts/benchmark_llm.py \
    --model my-model --base-url http://127.0.0.1:8089/v1 --api-key-env "" \
    --groups c10,d10,psl2_9,s5,m11 --lengths 2,4,8,16,32 --n 20 --seed 0 \
    --out results/my-model.json
.venv/bin/python scripts/aggregate_leaderboard.py results/*.json
```

Hosted endpoints are the same command with `--base-url` and `--api-key-env`
pointed at the provider. Every run writes per-task receipts (completion text,
prediction, target) into its JSON so scores are auditable.

## Making it harder, longer, larger

Protocol v0 is one point in a difficulty space you control:

- **Harder groups**: sweep the class boundary or push group order - `--groups
  c30,d20,a5,psl3_3,m12` up to s9 (order 362,880) or psl3_5 (order 372,000).
- **Longer sequences**: `--lengths` takes any positive integers; the generator
  is not capped at the corpus's 1024 (a length-8192 m11 sweep generates in
  milliseconds). Depth is the axis where TC0-bounded architectures are
  predicted to fail.
- **Larger cells**: `--n 100` tightens confidence intervals linearly in cost.
- **Formats**: `--renderer inline` (fixed-width arrays) removes cycle
  notation's variable width; `--renderer index` is the from-scratch format.

## Submitting a result

Open a PR or dataset discussion with your result JSON (unmodified runner
output, protocol v0 settings) and the exact model identifier + quantization.
Runs must keep temperature 0, seed 0, and the default system prompt.
