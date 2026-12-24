# Ayoai-ARC-AGI-3-Integration

Game loop driver for the ARC-AGI-3 abstract reasoning challenge. Connects to the ARC-AGI-3 API, plays games by sending actions and receiving frame state, tracks scores via scorecards, and records gameplay to JSONL.

## Who Maintains This Repo

Odd Passengers, a game studio, maintains this repo and uses ARC-AGI-3 as a benchmark for agents that run on AyoAI. AyoAI is a separate service, and the studio is one of its customers. Three rules follow for any work here:

- **Public API only.** This code reaches AyoAI through AyoAI's public API and nothing else.
- **Ask, never patch.** When the benchmark needs something AyoAI does not offer, the studio asks AyoAI for a feature any customer could use. Do not change AyoAI to suit this repo, and add nothing to AyoAI that depends on code here.
- **No rename, no move.** The repo keeps its name and stays where it is until the owner decides otherwise, because other tooling fetches it by name.

These are rules for new work. Nothing that already exists is rewritten because of them.

## Verification

**Safety Tier 4 — Non-Lambda** | Test circuit: `syntax-only`

```bash
# Use `python -m pytest`: the bare `pytest` script cannot collect this repo
# (ModuleNotFoundError: structs; see conftest.py).
uv run python -m pytest

# Type checking (excludes tests/)
uv run mypy .

# Lint
uv run ruff check .
```

All three must pass before declaring any change ready. The `Checks` workflow
(`.github/workflows/checks.yml`) runs them again on every pull request and on `main`, on a plain
install and with the `offline` extra.

## Setup

- Python 3.12 (`.python-version`), [uv](https://docs.astral.sh/uv/getting-started/installation/); `uv sync` installs dependencies.
- ARC-AGI-3 API key: set `ARC_API_KEY` in `.env` or the environment. Run with `uv run main.py --game <game_id>`, a full id (`README.md`, Quickstart). An unknown id prints the ids the API knows, without the held-out ones.
- `main.py` plays against `http://localhost:8001` unless `SCHEME`, `HOST` and `PORT` name the ARC API (see `README.md`, Setup). By default AyoAI picks the moves, in a live session; `README.md` lists the options that change who does.

## Constraints

- The `guid` field in `FrameData` must be passed with every action except RESET. The API returns it; subsequent requests must echo it back.
- `GameAction.ACTION6` is the only complex action (requires x, y coordinates 0-63).
- `reasoning` field on `ActionInput` is capped at 16KB and must be JSON-serializable.
- Every way of playing a game defaults to `action_budget.DEFAULT_ACTION_BUDGET` (2000). Only a WIN ends a game. A GAME_OVER ends one attempt at a level, and the loop answers it with RESET and plays on.
- `mypy` strict mode is enabled. It excludes `tests/`, `analysis/`, `environment_files/` and `vendor/`, and `pyproject.toml` lists a per-module baseline of errors that predate 2026-09-24.
- House rules: `HOUSE_RULES.md`. `tests/test_house_rules.py` checks the ones code can check. A held-out game needs `--exam`, and only the exam run passes it. Create a local game with `house_rules.make_game(arc, game)`, never `arc.make()`.
