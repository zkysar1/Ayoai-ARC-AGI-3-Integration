"""Time per move and digests of both solvers and both wires, on the recorded games the repo holds.

For a change that should make a move cheaper and alter nothing else: run this before and after.
The digests must be the same (they cover every move with its reasoning and provenance, and the body
of every report but its time stamp), and the times show the gain. Compare times only from the same,
quiet machine.

    .venv/bin/python tests/perf/bench_recorded_games.py                # the first 200 moves of each game
    .venv/bin/python tests/perf/bench_recorded_games.py --moves 2001   # every recorded move

The games are in eval/parity (format: eval/decision-parity.md). A solver is shown the recorded
frames whatever it answers, so no game is played, and no key, network or server is needed. The two
extra solver v2 rows turn on the switches that lead to its explorers, which its defaults never reach
on these games.

What the digests do not cover: solver v2's toggle probe, which no game here reaches, and its other
switches; a wire's request for a move (the wires only report); and the reasoning in a report, which is
always empty here.

The ``bench_`` prefix keeps pytest from collecting this file; test_bench_recorded_games.py runs it briefly.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import re
import sys
import time
from pathlib import Path
from typing import Any, Callable

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from ayoai_streaming_client import AyoaiStreamingClient  # noqa: E402
from solver_v0.streaming_adapter import SolverV0StreamingAdapter  # noqa: E402
from solver_v2.streaming_adapter import SolverV2StreamingAdapter  # noqa: E402
from structs import FrameData  # noqa: E402
from tests.fixtures.recorded_games import PARITY_DIR, recorded_frames  # noqa: E402

DEFAULT_MOVES = 200
#: The only part of a request that depends on when it is made: 13 digits, because it is in milliseconds.
EPOCH = re.compile(r'"updateEpochMillis": "\d{13}"')

Step = Callable[[FrameData], Any]


class NoServer:
    """Stands in for requests.Session: keeps the bodies and answers every request with success."""

    status_code = 200
    text = "{}"

    def __init__(self) -> None:
        self.headers: dict[str, str] = {}
        self.bodies: list[Any] = []

    def post(self, _url: str, **request: Any) -> NoServer:
        self.bodies.append(request["json"])  # a body sent any other way must stop the run, not go unseen
        return self

    def json(self) -> dict[str, Any]:
        return {"status": "success", "data": {}}

    def raise_for_status(self) -> None:
        pass


def solver(adapter: type, **switches: bool) -> Callable[[str], Step]:
    def start(game: str) -> Step:
        choose = adapter(ayo_server_key="bench", arc_game_id=game, **switches).choose_action

        def step(frame: FrameData) -> Any:
            d = choose(frame)
            return d.action.name, d.x, d.y, d.reasoning, d.provenance

        return step

    return start


def wire(scope: str | None) -> Callable[[str], Step]:
    def start(game: str) -> Step:
        server = NoServer()
        client = AyoaiStreamingClient(
            "http://bench.invalid", "bench", arc_game_id=game, api_key="",
            session=server, retry_sleep=lambda _s: None, unit_wire_scope=scope,
        )

        def step(frame: FrameData) -> Any:
            server.bodies.clear()
            client.send_update(frame)
            return server.bodies

        return step

    return start


ARMS: dict[str, Callable[[str], Step]] = {
    "solver v0": solver(SolverV0StreamingAdapter),
    "solver v2": solver(SolverV2StreamingAdapter),
    "v2 coverage": solver(SolverV2StreamingAdapter, coverage_seeds=True, mixed_movement=True),
    "v2 state graph": solver(SolverV2StreamingAdapter, coverage_seeds=True, mixed_movement=True, use_state_graph=True),
    "operations wire": wire(None),
    "unit wire": wire("bench"),
}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--moves", type=int, default=DEFAULT_MOVES, help="moves of each game (default: %(default)s)")
    moves = parser.parse_args(argv).moves
    total = dict.fromkeys(ARMS, 0.0)
    steps = 0
    print(f"{'game':6} {'':16} {'ms per move':>11}  digest")
    for path in sorted(PARITY_DIR.glob("*.jsonl.gz")):
        game = path.name.removesuffix(".jsonl.gz")
        frames = [FrameData(**f) for f in recorded_frames(game, moves)]
        steps += len(frames)
        for name, start in ARMS.items():
            step, digest, spent = start(game), hashlib.sha256(), 0.0
            for frame in frames:
                began = time.perf_counter()
                answer = step(frame)
                spent += time.perf_counter() - began
                digest.update(EPOCH.sub("", json.dumps(answer, default=str)).encode())
            total[name] += spent
            print(f"{game:6} {name:16} {1000 * spent / len(frames):11.2f}  {digest.hexdigest()[:16]}")
    print()
    for name, spent in total.items():
        print(f"{'all':6} {name:16} {1000 * spent / steps:11.2f}")


if __name__ == "__main__":
    logging.disable(logging.WARNING)  # solver v2 says when a game gives it nothing to steer by
    main()
