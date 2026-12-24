# Ayoai ARC-AGI-3 Integration

Plays ARC-AGI-3 games with agents that run on AyoAI, and plays the same games with the local solvers those agents are compared with. A run with `main.py` is recorded unless you turn that off.

## Who Maintains This

This repository is maintained by **Odd Passengers**, a game studio. The studio uses ARC-AGI-3 as a benchmark for agents that run on AyoAI. AyoAI is a separate service, and the rule for this code is that it reaches AyoAI only through AyoAI's public API, as any customer would. That is the rule for new work; existing code is not rewritten because of it.

## Quickstart

**1. Play a game offline, with no key and no network.** This needs [uv](https://docs.astral.sh/uv/) and Python 3.12.

```bash
uv sync --extra offline
uv run --extra offline python offline_run.py --game ls20
```

It plays `ls20` from `environment_files/` through the local solver and prints one JSON line with the action count, FPS, end state and `levels_completed`. Measured on 2026-09-30: 2,001 actions in 2.6 s.

**2. Play against the ARC-AGI-3 API.** Follow [Setup](#setup), then:

```bash
uv run main.py --game <game_id> --random
```

`<game_id>` is a full id: four letters or digits, a dash and eight hex digits. The short name of step 1 is not enough. For an id the API does not know, `main.py` plays nothing and lists the games the API does know, without the sealed exam games ([HOUSE_RULES.md](HOUSE_RULES.md), rule 4). `--random` plays a uniform-random baseline and needs no Ayoai key.

**3. Use a hosted Ayoai mind (memory across games).** Hosted minds are not self-serve yet. Create an account at [ayoai.com/account](https://ayoai.com/account) and email [zak@ayoai.com](mailto:zak@ayoai.com) to try one; we set up the first few by hand. The client reads the key from `AYOAI_API_KEY`. The ARC Prize 2026 scored evaluation runs offline with no internet access, so a hosted mind is for development and research runs, not for a scored Kaggle submission.

## Setup

1. Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then the dependencies with `uv sync`.
2. Get an API key from the [ARC-AGI-3 website](https://three.arcprize.org/).
3. Put the key and the API's address in a file named `.env` in the project root:

```
ARC_API_KEY=your_api_key_here
SCHEME=https
HOST=three.arcprize.org
PORT=443
```

Without the last three, `main.py` looks for the API at `http://localhost:8001`. It reads `.env` from the directory you start it in, and a value there wins over the same variable in your environment.

## Playing through the API

`--game` takes a full game id, as in step 2 of the [Quickstart](#quickstart).

These options decide who picks the moves. The solvers on this machine are baselines to compare AyoAI with.

| Options | Who picks the moves | Name | AyoAI session |
|---|---|---|---|
| none | AyoAI | `ayoai` | yes |
| `--use-solver-v2 --use-port-client` | AyoAI: the session's "vessel". Needs the `offline` extra | `vessel` | yes |
| `--use-solver-v2 --use-port-client --oracle` | `kaggle_salvage/my_agent.py`, on this machine. Needs the `offline` extra | `port` | yes |
| `--use-solver-v2` | `solver_v2/`, on this machine. It asks AyoAI for each episode's goal | `solver-v2` | yes |
| `--use-solver-v0` | `solver_v0/`, on this machine | `solver-v0` | no |
| `--random` | a uniform-random picker, on this machine | `random` | no |
| `--mock-url <url>` | whatever answers at that URL, such as the mock server in `tests/fixtures/` | `mock` | no |

The scorecard is tagged `game_loop` and with that name. The recording's file name has it as `<solver>`, unless `--solver-name` puts another one there. The name shows these options alone. With `--use-solver-v2`, an environment switch such as `SOLVER_V2_THEORY_ARM` lets something else pick moves too (here the theory arm, `design/theory-step.md`), so add a tag that says so. Before [pull request 59](https://github.com/zkysar1/Ayoai-ARC-AGI-3-Integration/pull/59), `main.py` tagged every scorecard `random_picker` instead, whoever picked the moves.

All of them play through the ARC-AGI-3 API and need the setup above. A session also needs an AyoAI key in `AYOAI_API_KEY`.

A game ends when it is won or its action budget is used up (`--max-actions`, 2,000 by default). `GAME_OVER` ends one attempt at a level: the loop answers it with RESET and plays on.

Each run leaves a recording, `<game>.<solver>.<level>.<guid>.recording.jsonl`, and its log, `<game>.<guid>.logs.log`, in the directory named by `RECORDINGS_DIR`, or in the current one. `--no-record` turns both off. `logs.log` holds the last run only. `--tags "experiment,v1.0"` adds more tags to the scorecard, and `uv run main.py --help` lists every option.

## Offline play

`arc-agi` 0.9.9 and `arcengine` 0.9.3 run games locally from `environment_files/`. The Quickstart command plays one dev game through the local solver; `--frame-out <file>` also saves the last frame as JSON. Held-out exam games (`eval/heldout.json`) are refused.

Measured on cc-03 (2026-09-24): ls20, 401 actions in 0.63 s = 640 FPS through the solver, 1853 FPS bare engine; `NOT_FINISHED`, `levels_completed` 0 of `win_levels` 7. Frames carry `levels_completed` and `win_levels`; there is no `score` field.

## Development

Run all three from the repo root before you call a change ready. GitHub runs them again on every pull request and on `main`, on a plain install and with the `offline` extra (`.github/workflows/checks.yml`):

```bash
uv run python -m pytest
uv run mypy .
uv run ruff check .
```

Use `python -m pytest`. The bare `pytest` script cannot collect this repo (`ModuleNotFoundError: structs`; see `conftest.py`). The tests need no key and no network. The ones that need the `offline` extra are skipped without it.

Where `uv` is not installed, the gate is `.venv/bin/python -m pytest -q -p no:cacheprovider`, `.venv/bin/ruff check .` and `.venv/bin/mypy .`.

`uv run python tests/perf/bench_recorded_games.py` shows recorded games to both solvers and both wires, and prints the time per move and a digest of what they chose or sent. Run it before and after a change that should only make a move cheaper: the digests must stay the same.

## What is where

| Path | What it holds |
|---|---|
| `main.py` | Plays games through the ARC-AGI-3 API: the game loop, the scorecard, the choice of who picks the moves |
| `offline_run.py` | Plays one game on this machine |
| `structs.py`, `recorder.py`, `action_budget.py`, `house_rules.py` | Frames and actions; recordings; the 2,000-action default; the refusal of held-out games |
| `ayoai_client.py`, `ayoai_streaming_client.py`, `spec_units.py`, `unit_wire.py` | The AyoAI API: opening a session, asking for moves, and the board and its changes as AyoAI units |
| `port_streaming_client.py`, `random_streaming_adapter.py` | Two of the ways to pick moves in the table above |
| `agent_wake_client.py`, `spend_meter.py` | AyoAI's wake schedule; the ledger and monthly cap for paid model calls |
| `solver_v0/`, `solver_v2/`, `kaggle_salvage/` | The solvers that run on this machine |
| `primitives/`, `adapters/` | Reusable parts meant for any environment, and the code that fits them to ARC or to another one |
| `eval/`, `analysis/` | Scored runs with their results; one-off studies and what they found |
| `design/`, `ARC-*.md` | Design notes and findings |
| `tests/`, `analysis/tests/` | The tests |
| `environment_files/`, `vendor/` | The game files and the ARC Prize agent kit. Nobody reads the game source (house rule 1) |

## Game API basics

- Every action except RESET sends back the `guid` of the latest frame.
- ACTION6 is the only action with coordinates: `x` and `y`, 0 to 63. `send_action()` in `main.py` refuses it without them.
- A game is in one of four states: `NOT_PLAYED`, `NOT_FINISHED`, `WIN` or `GAME_OVER` (`GameState` in `structs.py`).
- Whatever picks the moves has the methods of `StreamingDecisionClient` (`ayoai_streaming_client.py`). `random_streaming_adapter.py` is the shortest example.

## License

Apache License 2.0; see [LICENSE](LICENSE). Third-party files keep their own licenses. `vendor/ARC-AGI-3-Agents/` and the games in `environment_files/` come from the ARC Prize Foundation under the MIT License, and code derived from ARC-AGI-3-Agents keeps its MIT notice. `kaggle_salvage/my_agent.py` keeps its own MIT No Attribution license. See [NOTICE](NOTICE) for details.

Issues and pull requests are welcome; support is best-effort.

## If I get this error
- this error: """error: Project virtual environment directory `C:\ZakNoCloud\GitHub\Ayoai\Ayoai-ARC-AGI-3-Integration\.venv` cannot be used because it is not a valid Python environment (no Python executable was found)"""
- then run these commands in Windows PowerShell:
  1. Go to the repo
    - Set-Location "C:\ZakNoCloud\GitHub\Ayoai\Ayoai-ARC-AGI-3-Integration"
  2. Remove the WSL-created venv that lives on the Windows filesystem
    - Remove-Item -Recurse -Force .venv -ErrorAction SilentlyContinue
  3. Install uv (current PowerShell session)
    - Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass -Force; irm https://astral.sh/uv/install.ps1 | iex
  4. Recreate the Windows-native venv and install deps  uv will create .venv for the project and sync from pyproject/lock/requirements.*
    - uv sync

