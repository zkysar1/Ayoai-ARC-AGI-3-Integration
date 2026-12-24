"""A scorecard's tag names whoever really picks the moves, and so does the recording's file name.

main.py used to tag every scorecard random_picker, a game that AyoAI played included.

main() runs for real here up to the first move. Stand-ins take the place of the ARC API, the
AyoAI session, the port client (it needs the offline extra) and the play itself, which only
notes who was handed the game. The last test uses the same stand-ins for two log lines that
scripts outside this repo read.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import main as main_mod
from ayoai_client import AyoaiSessionInfo

GAME = "zz99-0123abcd"  # invented: it has the shape of a game id and names no game
# Where a client sends its frames: the AyoAI session or the mock. Nothing listens there, and nothing is sent.
SESSION, MOCK = "http://127.0.0.1:9/session", "http://127.0.0.1:9/mock"


class PortClient(SimpleNamespace):
    """What main.py asks port_streaming_client for: a client, told who decides."""

    def warm_dns(self) -> None: ...

    def close(self) -> None: ...


@pytest.fixture
def run(play_in_tmp_dir: Path, requests_mock: Any, monkeypatch: pytest.MonkeyPatch) -> Any:
    """run(*options) -> the scorecard's tags, the recording's solver name, and the client that was handed the game."""
    api = f"{main_mod.ROOT_URL}/api"
    requests_mock.get(f"{api}/games", json=[{"game_id": GAME}])
    opened = requests_mock.post(f"{api}/scorecard/open", json={"card_id": "card-1"})
    requests_mock.get(f"{api}/scorecard/card-1", json={})
    requests_mock.post(f"{api}/scorecard/close", json={})

    session = AyoaiSessionInfo("card-1", "arc-agi-3", "127.0.0.1", SESSION, "http://127.0.0.1:9", 1, 0.0)
    monkeypatch.setattr(main_mod, "open_ayoai_session", lambda *args, **kwargs: session)
    monkeypatch.setattr(main_mod, "stop_ayoai_server", lambda *args: None)
    port = SimpleNamespace(
        PortStreamingClient=PortClient, DECIDER_PORT="port", DECIDER_VESSEL="vessel", vessel_world_flags=lambda **_: []
    )
    monkeypatch.setitem(sys.modules, "port_streaming_client", port)
    monkeypatch.setattr(main_mod.importlib.util, "find_spec", lambda name: name)  # "arcengine is installed"
    for name in (
        "AYOAI_ENV_KEY", "AYOAI_LANE", "SOLVER_V2_THEORY_ARM", "SOLVER_V2_V4_ARM", "ARC_THEORY_WIN_TEST_SHARE"
    ):
        monkeypatch.delenv(name, raising=False)

    def run_main(*options: str) -> tuple[list[str], str, Any]:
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
        [request] = opened.request_history  # one scorecard a run, opened with its tags and nothing else
        body = request.json()
        assert list(body) == ["tags"]
        return body["tags"], solver, client

    return run_main


@pytest.mark.parametrize(
    ("options", "name", "player", "address"),
    [
        ([], "ayoai", "AyoaiStreamingClient", SESSION),
        (["--execute-tree"], "ayoai", "ServedTreeStreamingAdapter", SESSION),
        (["--use-solver-v2", "--use-port-client"], "vessel", "vessel", SESSION),
        (["--use-solver-v2", "--use-port-client", "--oracle"], "port", "port", SESSION),
        (["--use-solver-v2"], "solver-v2", "SolverV2StreamingAdapter", None),
        (["--use-solver-v0"], "solver-v0", "SolverV0StreamingAdapter", None),
        (["--random"], "random", "RandomStreamingAdapter", None),
        (["--mock-url", MOCK], "mock", "AyoaiStreamingClient", MOCK),
        # Beside another choice, --mock-url changes neither the name nor who plays.
        (["--use-solver-v2", "--use-port-client", "--mock-url", MOCK], "vessel", "vessel", SESSION),
        (["--use-solver-v2", "--use-port-client", "--oracle", "--mock-url", MOCK], "port", "port", SESSION),
        (["--use-solver-v2", "--mock-url", MOCK], "solver-v2", "SolverV2StreamingAdapter", None),
        (["--use-solver-v0", "--mock-url", MOCK], "solver-v0", "SolverV0StreamingAdapter", None),
        (["--random", "--mock-url", MOCK], "random", "RandomStreamingAdapter", None),
    ],
)
def test_the_tag_names_whoever_is_handed_the_game(
    run: Any, options: list[str], name: str, player: str, address: str | None
) -> None:
    tags, solver, client = run(*options)
    assert (tags, solver) == (["game_loop", name], name)
    assert getattr(client, "decider", type(client).__name__) == player
    assert getattr(client, "streaming_url", None) == address


def test_typed_tags_follow_and_a_typed_solver_name_leaves_the_tag_alone(run: Any) -> None:
    tags, solver, _ = run("--random", "--tags", "First Try, random,v1.0, control", "--solver-name", "my-label")
    assert tags == ["game_loop", "random", "First Try", "v1.0", "control"]
    assert solver == "my-label"


@pytest.mark.parametrize("options", [[], ["--use-solver-v2", "--use-port-client"]])
def test_the_log_names_the_scorecard_and_the_session_in_the_form_that_scripts_read(
    run: Any, capsys: pytest.CaptureFixture[str], options: list[str]
) -> None:
    run(*options)
    out = capsys.readouterr().out
    assert "| INFO | Scorecard opened: card-1\n" in out
    assert re.search(r"\| INFO \| Opening AyoAI session.* \(ayoServerKey=card-1, ayoEnvironmentKey=arc-agi-3\)", out)
