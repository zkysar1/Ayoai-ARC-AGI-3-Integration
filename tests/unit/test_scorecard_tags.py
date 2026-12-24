"""A scorecard's tag names whoever really picks the moves, and so does the recording's file name.

Every scorecard used to be tagged random_picker, a win by AyoAI's vessel included.

main() runs for real here up to the first move. Stand-ins take the place of the ARC API, the
AyoAI session, the port client (it needs the offline extra) and the play itself, which only
notes who was handed the game.
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import main as main_mod
from ayoai_client import AyoaiSessionInfo

GAME = "zz99-0123abcd"  # invented: it has the shape of a game id and names no game
URL = "http://127.0.0.1:9/AyoStreamingUpdates"  # nothing listens there, and nothing is sent


class PortClient(SimpleNamespace):
    """What main.py asks port_streaming_client for: a client, told who decides."""

    def warm_dns(self) -> None: ...

    def close(self) -> None: ...


@pytest.fixture
def run(play_in_tmp_dir: Path, requests_mock: Any, monkeypatch: pytest.MonkeyPatch) -> Any:
    """run(*options) -> the scorecard's tags, the recording's solver name, and who was handed the game."""
    api = f"{main_mod.ROOT_URL}/api"
    requests_mock.get(f"{api}/games", json=[{"game_id": GAME}])
    opened = requests_mock.post(f"{api}/scorecard/open", json={"card_id": "card-1"})
    requests_mock.get(f"{api}/scorecard/card-1", json={})
    requests_mock.post(f"{api}/scorecard/close", json={})

    session = AyoaiSessionInfo("card-1", "arc-agi-3", "127.0.0.1", URL, "http://127.0.0.1:9", 1, 0.0)
    monkeypatch.setattr(main_mod, "open_ayoai_session", lambda *args, **kwargs: session)
    monkeypatch.setattr(main_mod, "stop_ayoai_server", lambda *args: None)
    port = SimpleNamespace(
        PortStreamingClient=PortClient, DECIDER_PORT="port", DECIDER_VESSEL="vessel", vessel_world_flags=lambda **_: []
    )
    monkeypatch.setitem(sys.modules, "port_streaming_client", port)
    monkeypatch.setattr(main_mod.importlib.util, "find_spec", lambda name: name)  # "arcengine is installed"
    for name in ("AYOAI_LANE", "SOLVER_V2_THEORY_ARM", "SOLVER_V2_V4_ARM", "ARC_THEORY_WIN_TEST_SHARE"):
        monkeypatch.delenv(name, raising=False)

    def run_main(*options: str) -> tuple[list[str], str, str]:
        handed: list[tuple[Any, Any]] = []

        def play(client: Any, sender: Any, *, recorder: Any, **_: Any) -> tuple[int, float, int]:
            handed.append((client, recorder))
            return 0, 0.0, 0

        monkeypatch.setattr(main_mod, "run_episodes", play)
        monkeypatch.setattr(sys, "argv", ["main.py", "--game", GAME, *options])
        assert main_mod.main() == 0
        [(client, recorder)] = handed
        game, solver, *_ = Path(recorder.filename).name.split(".")
        assert game == GAME
        return opened.last_request.json()["tags"], solver, getattr(client, "decider", type(client).__name__)

    return run_main


@pytest.mark.parametrize(
    ("options", "name", "player"),
    [
        ([], "ayoai", "AyoaiStreamingClient"),
        (["--execute-tree"], "ayoai", "ServedTreeStreamingAdapter"),
        (["--use-solver-v2", "--use-port-client"], "vessel", "vessel"),
        (["--use-solver-v2", "--use-port-client", "--oracle"], "port", "port"),
        (["--use-solver-v2"], "solver-v2", "SolverV2StreamingAdapter"),
        (["--use-solver-v0"], "solver-v0", "SolverV0StreamingAdapter"),
        (["--random"], "random", "RandomStreamingAdapter"),
        (["--mock-url", URL], "mock", "AyoaiStreamingClient"),
    ],
)
def test_the_tag_names_whoever_is_handed_the_game(run: Any, options: list[str], name: str, player: str) -> None:
    assert run(*options) == (["game_loop", name], name, player)


def test_typed_tags_follow_and_a_typed_solver_name_leaves_the_tag_alone(run: Any) -> None:
    tags, solver, _ = run("--random", "--tags", "experiment, random,v1.0", "--solver-name", "my-label")
    assert tags == ["game_loop", "random", "experiment", "v1.0"]
    assert solver == "my-label"
