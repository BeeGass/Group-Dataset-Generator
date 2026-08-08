#!/usr/bin/env python
"""Benchmark an OpenAI-compatible chat model on GDG composition tasks.

RULER/MQAR-style protocol: the caller picks the difficulty surface and the
script measures accuracy over the (group, length) grid.

    --groups   which groups to test (state-space size and TC0/NC1 class)
    --lengths  the length ladder (any positive integers - not capped at 1024)
    --n        tasks per (group, length) cell
    --seed     master seed; the same seed generates the same tasks for every
               model, so scores are comparable across runs and machines

Tasks are generated locally by gdg.bench.generate (never downloaded), scored
by the renderer's own parse_answer (an unparseable completion scores wrong,
never crashes the sweep), and written as one JSON file per run.

Example:
    .venv/bin/python scripts/benchmark_llm.py \
        --model openai/gpt-oss-20b \
        --base-url https://router.huggingface.co/v1 \
        --api-key-env HF_TOKEN \
        --out results/gpt-oss-20b.json
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

from gdg.bench import registry
from gdg.bench.generate import generate_tasks
from gdg.bench.render import get_renderer

RETRY_STATUSES = {408, 409, 429, 500, 502, 503, 504}

# Answer-span extraction. The cycle parser is deliberately strict - it parses
# well-formed cycle notation and nothing else, so the runner owns the step of
# pulling that span out of free-form model chatter (see the generator repo's
# follow-ups doc: "a runner must extract the answer span before calling
# parse_answer"). Preference order: content of the LAST \boxed{...}, then the
# LAST thing in the text shaped like cycle notation. LaTeX spacing escapes
# ("(0\ 9\ 8)") are unescaped before matching.
_BOXED = re.compile(r"\\boxed\s*\{([^{}]*)\}")
_CYCLE_SPAN = re.compile(r"(?:\(\s*\d+(?:[\s,]+\d+)*\s*\))+|\(\s*\)")


def extract_answer_span(text: str, renderer_name: str) -> str:
    """Return the substring most plausibly holding the final answer.

    Args:
        text: Full model completion.
        renderer_name: The renderer the tasks were generated with. Only the
            cycle renderer needs extraction; inline and index parsers already
            handle surrounding prose.

    Returns:
        The extracted span, or the original text when nothing better exists.
    """
    if renderer_name != "cycle":
        return text
    boxed = _BOXED.findall(text)
    haystack = (boxed[-1] if boxed else text).replace("\\", " ")
    spans = [match.group(0) for match in _CYCLE_SPAN.finditer(haystack)]
    if spans:
        return spans[-1]
    return haystack if boxed else text


DEFAULT_SYSTEM = (
    "Solve the problem, working step by step if that helps. End your reply "
    "with the final answer in the exact format the question requests."
)


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", required=True, help="model name as the endpoint knows it")
    parser.add_argument(
        "--family",
        default="group",
        help="'group' (default) or a gdg.problems family: imm, dgc, reach, cvp, bfvp",
    )
    parser.add_argument(
        "--sizes",
        default="",
        help="comma-separated primary sizes for a problem family (family mode's --lengths)",
    )
    parser.add_argument(
        "--knob",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="family knob, repeatable, e.g. --knob query=positive --knob d=3",
    )
    parser.add_argument(
        "--base-url", required=True, help="OpenAI-compatible base URL ending in /v1"
    )
    parser.add_argument(
        "--api-key-env",
        default="",
        help="name of the environment variable holding the API key (empty: no auth header)",
    )
    parser.add_argument(
        "--groups", default="c10,d10,psl2_9,s5,m11", help="comma-separated group names"
    )
    parser.add_argument("--lengths", default="2,4,8,16,32", help="comma-separated sequence lengths")
    parser.add_argument("--n", type=int, default=20, help="tasks per (group, length) cell")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--renderer", default="cycle", choices=["cycle", "inline", "index"])
    parser.add_argument(
        "--system", default=DEFAULT_SYSTEM, help="system prompt; pass '' to disable"
    )
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--timeout", type=float, default=240.0)
    parser.add_argument("--retries", type=int, default=5)
    parser.add_argument(
        "--out", default="", help="output JSON path (default: results/<model>.json)"
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="print one prompt and the call count"
    )
    return parser.parse_args(argv)


def _complete(
    session: requests.Session, args: argparse.Namespace, prompt: str
) -> tuple[str, dict[str, int]]:
    """One chat completion with retry; returns (text, token_usage)."""
    messages = ([{"role": "system", "content": args.system}] if args.system else []) + [
        {"role": "user", "content": prompt}
    ]
    headers = {}
    if args.api_key_env:
        headers["Authorization"] = f"Bearer {os.environ[args.api_key_env]}"
    body = {
        "model": args.model,
        "messages": messages,
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
    }
    delay = 2.0
    for attempt in range(args.retries + 1):
        try:
            response = session.post(
                f"{args.base_url.rstrip('/')}/chat/completions",
                json=body,
                headers=headers,
                timeout=args.timeout,
            )
            if response.status_code in RETRY_STATUSES:
                raise requests.HTTPError(f"HTTP {response.status_code}: {response.text[:200]}")
            response.raise_for_status()
            payload = response.json()
            message = payload["choices"][0]["message"]
            text = message.get("content") or message.get("reasoning_content") or ""
            usage = payload.get("usage") or {}
            tokens = {
                "prompt": int(usage.get("prompt_tokens") or 0),
                "completion": int(usage.get("completion_tokens") or 0),
            }
            return text, tokens
        except (requests.RequestException, KeyError, ValueError, IndexError) as exc:
            if attempt == args.retries:
                raise RuntimeError(
                    f"API call failed after {args.retries + 1} attempts: {exc}"
                ) from exc
            time.sleep(delay)
            delay = min(delay * 2, 60.0)
    raise AssertionError("unreachable")


def _group_item(args, name, spec, manifest, renderer, task):
    """Work item for the group family: (cell key, prompt, scorer)."""

    def scorer(text: str) -> tuple[object, bool, bool]:
        span = extract_answer_span(text, args.renderer)
        predicted = renderer.parse_answer(span, spec, manifest.elements)
        return predicted, predicted == task.target, predicted is not None

    return (f"{name}/len{task.length}", task.prompt, scorer)


def _family_item(family, task):
    """Work item for a gdg.problems family: (cell key, prompt, scorer)."""
    reference = family.parse_answer(task.answer)

    def scorer(text: str) -> tuple[object, bool, bool]:
        predicted = family.parse_answer(text)
        return predicted, predicted is not None and predicted == reference, predicted is not None

    return (f"{family.name}/len{task.size}", task.prompt, scorer)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.family == "group":
        group_names = [g.strip() for g in args.groups.split(",") if g.strip()]
        lengths = tuple(int(x) for x in args.lengths.split(","))
        work = []  # (cell name, prompt, scorer) triples
        for name in group_names:
            spec = registry.get(name)
            manifest, tasks = generate_tasks(spec, lengths, args.n, args.seed, args.renderer)
            renderer = get_renderer(manifest.renderer)
            for task in tasks:
                work.append(_group_item(args, name, spec, manifest, renderer, task))
        row_names = group_names
        class_of = {name: ("tc0" if registry.get(name).solvable else "nc1") for name in group_names}
    else:
        from gdg.problems import get_family

        family = get_family(args.family)
        knobs = dict(family.default_knobs())
        for assignment in args.knob:
            key, _, value = assignment.partition("=")
            knobs[key] = int(value) if value.lstrip("-").isdigit() else value
        lengths = tuple(int(x) for x in (args.sizes or args.lengths).split(","))
        tasks = family.generate(list(lengths), args.n, args.seed, knobs)
        work = [_family_item(family, task) for task in tasks]
        row_names = [args.family]
        class_of = {args.family: family.class_label(knobs)}

    if args.dry_run:
        print(work[0][1])
        print(f"\n{len(work)} calls")
        return 0

    session = requests.Session()
    lock = threading.Lock()
    records: list[dict[str, object]] = []
    done = 0

    def run_one(item: tuple) -> None:
        nonlocal done
        cell, prompt, scorer = item
        record: dict[str, object] = {"cell": cell}
        try:
            text, tokens = _complete(session, args, prompt)
            predicted, correct, parsed = scorer(text)
            record.update(
                predicted=predicted,
                correct=bool(correct),
                parsed=bool(parsed),
                tokens=tokens,
                # The receipt: what the model actually said, so any score in a
                # published leaderboard can be audited from the results file.
                text=text[-4000:],
            )
        except RuntimeError as exc:
            record.update(
                predicted=None,
                correct=False,
                parsed=False,
                api_error=str(exc)[:300],
                tokens={"prompt": 0, "completion": 0},
            )
        with lock:
            records.append(record)
            done += 1
            if done % 50 == 0:
                print(f"  {done}/{len(work)}", file=sys.stderr, flush=True)

    started = time.time()
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        list(pool.map(run_one, work))
    elapsed = time.time() - started

    per_cell_rows: dict[str, list[dict[str, object]]] = {}
    for record in records:
        per_cell_rows.setdefault(str(record["cell"]), []).append(record)
    per_cell = {
        cell: sum(bool(r["correct"]) for r in rows) / len(rows)
        for cell, rows in sorted(per_cell_rows.items())
    }

    def mean(values: list[float]) -> float:
        return sum(values) / len(values) if values else float("nan")

    def class_mean(label: str) -> float:
        return mean([acc for key, acc in per_cell.items() if class_of[key.split("/")[0]] == label])

    labels = sorted(set(class_of.values()))
    summary = {
        "model": args.model,
        "base_url": args.base_url,
        "protocol": {
            "family": args.family,
            "groups": row_names,
            "lengths": list(lengths),
            "n": args.n,
            "seed": args.seed,
            "renderer": args.renderer,
            "temperature": args.temperature,
            "max_tokens": args.max_tokens,
            "system": args.system,
        },
        "class_of": class_of,
        "score": mean(list(per_cell.values())),
        "score_tc0": class_mean("tc0"),
        "score_nc1": class_mean("nc1"),
        "score_by_class": {label: class_mean(label) for label in labels},
        "per_cell": per_cell,
        "parse_failures": sum(not r["parsed"] for r in records),
        "api_errors": sum("api_error" in r for r in records),
        "tokens": {
            "prompt": sum(r["tokens"]["prompt"] for r in records),  # type: ignore[index]
            "completion": sum(r["tokens"]["completion"] for r in records),  # type: ignore[index]
        },
        "elapsed_seconds": round(elapsed, 1),
    }

    out = Path(args.out) if args.out else Path("results") / f"{args.model.replace('/', '_')}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"summary": summary, "records": records}, indent=1) + "\n")

    by_class = " | ".join(f"{label} {summary['score_by_class'][label]:.3f}" for label in labels)
    print(f"\nmodel: {args.model}")
    print(
        f"score {summary['score']:.3f} | {by_class} | "
        f"parse-fail {summary['parse_failures']} | api-err {summary['api_errors']} | {elapsed:.0f}s"
    )
    header = "| cell | " + " | ".join(f"len {length}" for length in lengths) + " |"
    print(header)
    print("|" + "---|" * (len(lengths) + 1))
    for name in row_names:
        row = [f"{per_cell.get(f'{name}/len{length}', float('nan')):.2f}" for length in lengths]
        print(f"| {name} ({class_of[name]}) | " + " | ".join(row) + " |")
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
