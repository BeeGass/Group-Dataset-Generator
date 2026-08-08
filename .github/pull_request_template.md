## What this changes

<!-- One paragraph: the problem, and why this is the fix. -->

## How it was verified

<!-- Paste what you ran, not a promise that you ran it. -->

```
uv run pytest tests -m "not network"
uv run ruff check . && uv run ruff format --check .
uv run mypy && uv run ty check gdg/bench gdg/generators tests/bench
```

## Contracts this change does not break

See `docs/CONTRIBUTING.md` for why each of these is a hard contract.

- [ ] No already-published group's element ordering changed - published targets
      are indices into that list.
- [ ] Composition still goes through `compose_sequence`; no second definition of
      the convention was introduced.
- [ ] Any document describing behaviour I changed was updated in the same change
      (`tests/bench/test_docs.py` checks several of these against the code).
- [ ] `gdg/bench/group_table.json` regenerated if a registry entry changed.

## If this is the dev -> main pull request

- [ ] Merge commit, not squash: dev is long-lived, and squashing rewrites the
      history main and dev share.
