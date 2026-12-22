"""The real _play, driven to its return, for every way a run ends (g-376-428).

test_main_exit_codes.py reaches _play only up to its first abort (an unreachable
ARC API) and reads its last statement from the source. No test ran _play on past
the calls before the first tick, so a `return EXIT_OK` placed before the
run_episodes() call passed every loop test.

Each test here runs main() -> _play() with --random, the in-process decider that
opens no AyoAI session, so the one service to stand in for is ARC: a fake
requests.Session answers the game list, the scorecard open, every command, the
scorecard read and the close. run_episodes, run_game_loop, send_action and the
recorder are the real ones. The play-abort case also swaps the random decider for
one that fails as an AyoAI streaming leg does.

Not covered here: the other deciders (solver-v0, solver-v2, the port client, the
mock server and a live AyoAI session) and their setup.
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from typing import Any

import pytest

import main as main_mod
from ayoai_streaming_client import AyoaiDecision, AyoaiStreamingError
from random_streaming_adapter import RandomStreamingAdapter
from structs import FrameData, GameAction, GameState

_GAME = "zz99-0123abcd"  # invented: it has the shape of a game id and names no game
_CARD = "card-test-1"


class _Response:
    def __init__(self, payload: Any, status_code: int = 200) -> None:
        self.status_code = status_code
        self.text = json.dumps(payload)

    def json(self) -> Any:
        return json.loads(self.text)


class _FakeArc:
    """The requests.Session _play opens to ARC.

    Each command takes the next entry of `moves`: a game state to answer with, an
    HTTP status that carries no frame, or an exception to raise. The last entry
    answers every command after it.
    """

    def __init__(self, moves: list[GameState | int | BaseException]) -> None:
        self.headers: dict[str, str] = {}
        self.moves = moves
        self.commands: list[str] = []
        self.card_closed = False

    def get(self, url: str, timeout: float) -> _Response:
        if url.endswith("/api/games"):
            return _Response([{"game_id": _GAME}])
        assert url.endswith(f"/api/scorecard/{_CARD}"), url
        return _Response({"card_id": _CARD})

    def post(self, url: str, json: dict[str, Any], timeout: float) -> _Response:
        if url.endswith("/api/scorecard/open"):
            return _Response({"card_id": _CARD})
        if url.endswith("/api/scorecard/close"):
            self.card_closed = True
            return _Response({"card_id": _CARD})
        assert "/api/cmd/" in url, url
        self.commands.append(url.rpartition("/")[2])
        move = self.moves[min(len(self.commands), len(self.moves)) - 1]
        if isinstance(move, BaseException):
            raise move
        if not isinstance(move, GameState):
            return _Response({"error": "no frame"}, status_code=move)
        frame = FrameData(
            game_id=_GAME,
            state=move,
            guid="guid-test-1",
            available_actions=[GameAction.ACTION1, GameAction.ACTION2],
        )
        return _Response(frame.model_dump(mode="json"))

    def close(self) -> None:
        return None


class _StreamingLegFails(RandomStreamingAdapter):
    """Decides the opening RESET, then fails as an AyoAI streaming leg does."""

    def choose_action(self, frame: FrameData) -> AyoaiDecision:
        if frame.state == GameState.NOT_PLAYED:
            return super().choose_action(frame)
        raise AyoaiStreamingError("the streaming leg stopped answering")


def _run_main(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    arc: _FakeArc,
    *flags: str,
) -> int:
    monkeypatch.setattr(main_mod.requests, "Session", lambda: arc)
    monkeypatch.setattr(sys, "argv", ["main.py", "--random", "--game", _GAME, *flags])
    # _play writes logs.log where it runs, and the recording beside RECORDINGS_DIR.
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("RECORDINGS_DIR", str(tmp_path / "recordings"))
    # A value left in the shell would stop --random at argument checks.
    for name in ("AYOAI_LANE", "SOLVER_V2_V4_ARM", "ARC_THEORY_WIN_TEST_SHARE"):
        monkeypatch.delenv(name, raising=False)
    # _play adds its handlers to the root logger and leaves them there.
    root = logging.getLogger()
    handlers, level = list(root.handlers), root.level
    try:
        return main_mod.main()
    finally:
        for handler in list(root.handlers):
            if handler not in handlers:
                root.removeHandler(handler)
                handler.close()
        root.setLevel(level)


@pytest.mark.parametrize(
    "moves, flags, exit_code, commands",
    [
        pytest.param([GameState.NOT_FINISHED, GameState.WIN], [], 0, 2, id="win"),
        pytest.param(
            [GameState.NOT_FINISHED], ["--max-actions", "3"], 0, 4, id="budget-used-up"
        ),
        pytest.param([GameState.NOT_FINISHED, 500], [], 2, 2, id="no-frame"),
        pytest.param(
            [GameState.NOT_FINISHED, RuntimeError("boom")], [], 1, 2, id="exception"
        ),
        pytest.param(
            [GameState.NOT_FINISHED, KeyboardInterrupt()], [], 130, 2, id="ctrl-c"
        ),
    ],
)
def test_main_returns_the_code_of_the_end_the_play_reached(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    moves: list[GameState | int | BaseException],
    flags: list[str],
    exit_code: int,
    commands: int,
) -> None:
    arc = _FakeArc(moves)
    assert _run_main(monkeypatch, tmp_path, arc, *flags) == exit_code
    assert len(arc.commands) == commands  # the play loop ran
    assert arc.card_closed  # and _play went on to its end


def test_main_returns_six_when_the_streaming_leg_fails(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(main_mod, "RandomStreamingAdapter", _StreamingLegFails)
    arc = _FakeArc([GameState.NOT_FINISHED])
    assert _run_main(monkeypatch, tmp_path, arc) == 6
    assert arc.commands == ["RESET"]
    assert arc.card_closed
