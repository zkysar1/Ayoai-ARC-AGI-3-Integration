"""No held-out id is shown to someone who did not type it (house rule 4).

The sealed list here is a stand-in and both games are invented, so a test that fails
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

SEALED, OPEN = "zz99-0123abcd", "yy88-0123abcd"
LISTED = [{"game_id": SEALED}, {"game_id": OPEN}]  # the held-out game first: the live transport's default pick
PROBE = Path(__file__).resolve().parents[2] / "analysis" / "liveplay_availability_probe.py"


@pytest.fixture(autouse=True)
def stand_in_seal(tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch) -> None:
    seal = tmp_path_factory.mktemp("seal") / "heldout.json"
    seal.write_text(json.dumps({"heldout": ["zz99"]}))
    monkeypatch.setattr(house_rules, "HELDOUT_FILE", seal)


@pytest.fixture
def games_api(tmp_path: Path, requests_mock: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """The API's list of games, for the scripts that read its address when they run."""
    monkeypatch.chdir(tmp_path)
    for name, value in {"SCHEME": "http", "HOST": "127.0.0.1", "PORT": "9", "ARC_API_KEY": "no-key"}.items():
        monkeypatch.setenv(name, value)
    requests_mock.get("http://127.0.0.1:9/api/games", json=LISTED)


def _names_only_the_open_game(text: str) -> bool:
    return "yy88" in text and "zz99" not in text


@pytest.mark.parametrize("exam", [[], ["--exam"]])
def test_main_leaves_the_held_out_games_out_of_its_list(
    play_in_tmp_dir: Path, requests_mock: Any, monkeypatch: pytest.MonkeyPatch, capsys: Any, exam: list[str]
) -> None:
    requests_mock.get(f"{main_mod.ROOT_URL}/api/games", json=LISTED)
    monkeypatch.setattr(sys, "argv", ["main.py", "--random", "--game", "typo", *exam])
    assert main_mod.main() == 2
    out = capsys.readouterr().out
    assert f"Available games: {OPEN}\n" in out  # scripts outside this repo read this line
    assert "Held-out games not listed (house rule 4): 1\n" in out
    logs = [log.read_text() for log in play_in_tmp_dir.rglob("*.log")]
    assert len(logs) == 2  # logs.log and the run's own copy
    assert all(_names_only_the_open_game(text) for text in [out, *logs])


def test_main_does_not_show_a_list_it_cannot_read(
    play_in_tmp_dir: Path, requests_mock: Any, monkeypatch: pytest.MonkeyPatch, capsys: Any
) -> None:
    requests_mock.get(f"{main_mod.ROOT_URL}/api/games", json=[{"id": SEALED}])
    monkeypatch.setattr(sys, "argv", ["main.py", "--random", "--game", OPEN])
    assert main_mod.main() == 2
    out = capsys.readouterr().out
    assert "Failed to parse games response" in out
    assert "(house rule 4): 25 characters" in out
    assert "zz99" not in out


@pytest.mark.parametrize(("flags", "code"), [(["--list"], 0), (["--game", "typo"], 2), ([], 5)])
def test_the_live_transport_leaves_the_held_out_games_out_of_its_list(
    games_api: None, monkeypatch: pytest.MonkeyPatch, capsys: Any, flags: list[str], code: int
) -> None:
    """Without --game it picks the first game the API lists, and refuses that one without naming it."""
    monkeypatch.setattr(sys, "argv", ["live_arc_transport", *flags])
    assert live._main() == code
    out = capsys.readouterr().out
    assert f"available games (1): {OPEN}\nheld-out games not listed (house rule 4): 1\n" in out
    assert _names_only_the_open_game(out)


def test_the_availability_probe_counts_the_games_and_names_none(games_api: None, capsys: Any) -> None:
    runpy.run_path(str(PROBE))
    out = capsys.readouterr().out
    assert "2 games available" in out
    assert "zz99" not in out and "yy88" not in out


def test_make_game_keeps_the_other_held_out_games_off_the_simulators_list() -> None:
    games = [SimpleNamespace(game_id=game["game_id"]) for game in LISTED]
    arc = SimpleNamespace(available_environments=games)
    arc.make = lambda game: [env.game_id for env in arc.available_environments]
    assert house_rules.make_game(arc, "typo") == [OPEN]
    assert house_rules.make_game(arc, "typo", exam=True) == [OPEN]
    assert house_rules.make_game(arc, SEALED, exam=True) == [SEALED, OPEN]  # the exam game itself stays
    assert arc.available_environments is games  # and the list is back after each call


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
    assert _names_only_the_open_game(capsys.readouterr().out)
    assert arc.make("typo") is None  # asked directly, it names every game
    assert "zz99" in capsys.readouterr().out
