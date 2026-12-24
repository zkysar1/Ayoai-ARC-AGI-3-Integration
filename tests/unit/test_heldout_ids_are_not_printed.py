"""No held-out id is shown to someone who did not ask for that game (house rule 4).

The sealed list here is a stand-in and every game is invented, so a test that fails
shows no real held-out id.
"""

from __future__ import annotations

import json
import re
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import adapters.live_arc_transport as live
import house_rules
import main as main_mod

SEALED = ["zz99-0123abcd", "xx77-0123abcd"]
OPEN = ["yy88-0123abcd", "aa11-0123abcd", "bb22-0123abcd"]
# A held-out game comes first: the live transport picks the first one when it gets no --game.
LISTED = [{"game_id": game} for game in [SEALED[0], OPEN[0], OPEN[1], SEALED[1], OPEN[2]]]
NAMES = ", ".join(OPEN)  # in the API's order, which is not the alphabet's
# What the API sends instead of a list. The scripts show 200 characters of it, and the last id starts at the 198th.
NO_LIST = f"no list: {SEALED[0]}, ZZ99, {OPEN[0]} ".ljust(197, ".") + SEALED[1]
NO_LIST_SHOWN = f"no list: (held-out), (held-out), {OPEN[0]} ".ljust(200, ".")
PROBE = Path(__file__).resolve().parents[2] / "analysis" / "liveplay_availability_probe.py"


@pytest.fixture(autouse=True)
def stand_in_seal(tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch) -> None:
    seal = tmp_path_factory.mktemp("seal") / "heldout.json"
    seal.write_text(json.dumps({"heldout": [game[:4] for game in SEALED]}))
    monkeypatch.setattr(house_rules, "HELDOUT_FILE", seal)


@pytest.fixture
def api(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    """Where the scripts that read the API's address when they run will look for it."""
    monkeypatch.chdir(tmp_path)
    for name, value in {"SCHEME": "http", "HOST": "127.0.0.1", "PORT": "9", "ARC_API_KEY": "no-key"}.items():
        monkeypatch.setenv(name, value)
    return "http://127.0.0.1:9/api"


def _names_a_held_out_game(text: str) -> bool:
    return any(game[:4] in text.lower() for game in SEALED)


def _names_only_the_open_games(text: str) -> bool:
    return all(game[:4] in text for game in OPEN) and not _names_a_held_out_game(text)


def test_mask_heldout_finds_every_id_wherever_it_stands() -> None:
    text = f"GET /games/{SEALED[0]}/source: port_xx77_trace, Zz99, {OPEN[0]}"
    masked = f"GET /games/(held-out)/source: port_(held-out)_trace, (held-out), {OPEN[0]}"
    assert house_rules.mask_heldout(text) == masked


# ---------- main.py ---------- #


@pytest.mark.parametrize("exam", [[], ["--exam"]])
def test_main_leaves_the_held_out_games_out_of_its_list(
    play_in_tmp_dir: Path, requests_mock: Any, monkeypatch: pytest.MonkeyPatch, capsys: Any, exam: list[str]
) -> None:
    requests_mock.get(f"{main_mod.ROOT_URL}/api/games", json=LISTED)
    monkeypatch.setattr(sys, "argv", ["main.py", "--random", "--game", "typo", *exam])
    assert main_mod.main() == 2
    out = capsys.readouterr().out
    assert f"| INFO | Available games: {NAMES}\n" in out  # scripts outside this repo read this line
    assert "| INFO | Held-out games not listed (house rule 4): 2\n" in out
    logs = [log.read_text() for log in play_in_tmp_dir.rglob("*.log")]
    assert len(logs) == 2  # logs.log and the run's own copy
    assert all(_names_only_the_open_games(text) for text in [out, *logs])


@pytest.mark.parametrize(
    ("status", "words"), [(200, "Response content: "), (500, "API request failed with status 500: ")]
)
def test_main_masks_the_held_out_games_in_what_it_gets_instead_of_a_list(
    play_in_tmp_dir: Path, requests_mock: Any, monkeypatch: pytest.MonkeyPatch, capsys: Any, status: int, words: str
) -> None:
    requests_mock.get(f"{main_mod.ROOT_URL}/api/games", status_code=status, text=NO_LIST)
    monkeypatch.setattr(sys, "argv", ["main.py", "--random", "--game", OPEN[0]])
    assert main_mod.main() == 2
    out = capsys.readouterr().out
    assert f"| ERROR | {words}{NO_LIST_SHOWN}\n" in out
    assert not _names_a_held_out_game(out)


def test_main_still_plays_a_held_out_game_in_the_exam_run(
    play_in_tmp_dir: Path, requests_mock: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    requests_mock.get(f"{main_mod.ROOT_URL}/api/games", json=LISTED)
    requests_mock.post(f"{main_mod.ROOT_URL}/api/scorecard/open", status_code=500)
    monkeypatch.setattr(sys, "argv", ["main.py", "--random", "--exam", "--game", SEALED[1]])
    assert main_mod.main() == 2
    assert requests_mock.last_request.path == "/api/scorecard/open"  # past the check against the list


# ---------- adapters/live_arc_transport.py ---------- #


@pytest.mark.parametrize(
    ("flags", "code", "last_line"),
    [
        (["--list"], 0, "held-out games not listed (house rule 4): 2"),
        (["--game", "typo"], 2, "game 'typo' not in available games"),
        ([], 5, "refused: a sealed held-out exam game (house rule 4); only the exam run may pass --exam"),
    ],
)
def test_the_live_transport_leaves_the_held_out_games_out_of_its_list(
    api: str, requests_mock: Any, monkeypatch: pytest.MonkeyPatch, capsys: Any, flags: list[str], code: int, last_line: str
) -> None:
    requests_mock.get(f"{api}/games", json=LISTED)
    monkeypatch.setattr(sys, "argv", ["live_arc_transport", *flags])
    assert live._main() == code
    out = capsys.readouterr().out
    assert f"available games (3): {NAMES}\nheld-out games not listed (house rule 4): 2\n" in out
    assert out.splitlines()[-1] == last_line
    assert _names_only_the_open_games(out)


def test_the_live_transport_masks_the_held_out_games_in_an_error_reply(
    api: str, requests_mock: Any, monkeypatch: pytest.MonkeyPatch, capsys: Any
) -> None:
    requests_mock.get(f"{api}/games", status_code=500, text=NO_LIST)
    monkeypatch.setattr(sys, "argv", ["live_arc_transport", "--list"])
    assert live._main() == 2
    out = capsys.readouterr().out
    assert f"GET /api/games failed: 500 {NO_LIST_SHOWN}\n" in out
    assert not _names_a_held_out_game(out)


@pytest.mark.parametrize("flags", [[], ["--game", SEALED[1]]])
def test_the_live_transport_still_plays_a_held_out_game_in_the_exam_run(
    api: str, requests_mock: Any, monkeypatch: pytest.MonkeyPatch, flags: list[str]
) -> None:
    requests_mock.get(f"{api}/games", json=LISTED)
    requests_mock.post(f"{api}/scorecard/open", status_code=500)
    monkeypatch.setattr(sys, "argv", ["live_arc_transport", "--exam", *flags])
    with pytest.raises(RuntimeError, match="scorecard open failed"):  # past the check against the list
        live._main()


# ---------- analysis/liveplay_availability_probe.py ---------- #


@pytest.mark.parametrize(("status", "words"), [(200, "5 games available"), (500, "unexpected status")])
def test_the_availability_probe_names_no_game(
    api: str, requests_mock: Any, capsys: Any, status: int, words: str
) -> None:
    requests_mock.get(f"{api}/games", status_code=status, json=LISTED)
    runpy.run_path(str(PROBE))
    out = capsys.readouterr().out
    assert words in out
    assert not any(game[:4] in out for game in SEALED + OPEN)


# ---------- the local simulator, through make_game() ---------- #


def test_make_game_keeps_the_other_held_out_games_off_the_simulators_list() -> None:
    games = [SimpleNamespace(game_id=game["game_id"]) for game in LISTED]
    arc = SimpleNamespace(available_environments=games)
    arc.make = lambda game: [env.game_id for env in arc.available_environments]
    assert house_rules.make_game(arc, "typo") == OPEN
    assert house_rules.make_game(arc, "typo", exam=True) == OPEN
    for game in (SEALED[1], SEALED[1][:4]):  # the exam game itself stays on it
        assert house_rules.make_game(arc, game, exam=True) == [*OPEN[:2], SEALED[1], OPEN[2]]
    assert arc.available_environments is games  # and the list is back after each call


def test_make_game_puts_the_list_back_when_the_simulator_fails() -> None:
    def make(game: str) -> None:
        raise OSError("no such file")

    games = [SimpleNamespace(game_id=game["game_id"]) for game in LISTED]
    arc = SimpleNamespace(available_environments=games, make=make)
    with pytest.raises(OSError, match="no such file"):
        house_rules.make_game(arc, OPEN[0])
    assert arc.available_environments is games


@pytest.mark.parametrize("mode", ["offline", "normal"])
def test_the_simulator_names_no_held_out_game_for_a_mistyped_one(
    tmp_path: Path, requests_mock: Any, monkeypatch: pytest.MonkeyPatch, capsys: Any, mode: str
) -> None:
    arc_agi = pytest.importorskip("arc_agi")
    monkeypatch.delenv("OPERATION_MODE", raising=False)
    requests_mock.get(re.compile(r"/api/games$"), json=LISTED)
    requests_mock.get(re.compile(r"/api/games/typo$"), status_code=404)
    for game in LISTED:
        folder = tmp_path / game["game_id"]
        folder.mkdir()
        (folder / "metadata.json").write_text(json.dumps(game))
    arc = arc_agi.Arcade(
        arc_api_key="no-key", operation_mode=arc_agi.OperationMode(mode), environments_dir=str(tmp_path)
    )
    capsys.readouterr()
    assert house_rules.make_game(arc, "typo") is None
    assert _names_only_the_open_games(capsys.readouterr().out)
    assert arc.make("typo") is None  # asked directly, it names every game
    assert SEALED[0][:4] in capsys.readouterr().out
