"""The cursor's ayoKey is the run's to name (g-391-03).

The env server drives the cursor as the character the cursor unit's ayoKey names, and that character's
definition picks its intelligence (one field, intelligenceModule). Until g-391-03 the key was always
arc_agent. A run names another with main.py --cursor-key, else the AYOAI_CURSOR_KEY env var; with neither
it is arc_agent and the startup units are the ones they were.

spec_units.resolve_cursor_key and build_startup_units are pinned directly. main._play is then driven in
process up to the session open, with the ARC API faked and open_ayoai_session replaced by a stand-in that
records what it was given and ends the run there, so the key is read at both places main.py sends it: the
cursor unit of the startup units and the characters the session reads before the cold start.
"""

from __future__ import annotations

import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

import main
import spec_units as su
from ayoai_client import AyoaiSessionError
from tests.fixtures.startup_conformance import unit_violations

SCOPE = "g0f2fcf"
GAME = "ls20-test"
FLAG_KEY = "visiting-mind"
ENV_KEY = "env-mind"
VARIABLE = "AYOAI_CURSOR_KEY"  # a literal on purpose: renaming the variable must fail this file


def _cursor_keys(units: list[dict[str, Any]]) -> list[Any]:
    return [unit.get("ayoKey") for unit in units if unit["unitKey"] == su.CURSOR_UNIT_KEY]


# ---------- spec_units: the key from the flag, the variable or the default ---------- #


def test_with_no_flag_and_no_variable_the_cursor_is_arc_agent_as_before() -> None:
    assert su.CURSOR_AYO_KEY == "arc_agent"
    assert su.CURSOR_AYO_KEY_ENV == VARIABLE
    assert su.resolve_cursor_key(None, {}) == "arc_agent"
    assert _cursor_keys(su.build_startup_units(su.blank_board(), SCOPE)) == ["arc_agent"]


@pytest.mark.parametrize(
    "flag, environ, expected",
    [
        (FLAG_KEY, {}, FLAG_KEY),
        (None, {VARIABLE: ENV_KEY}, ENV_KEY),
        (FLAG_KEY, {VARIABLE: ENV_KEY}, FLAG_KEY),
        (None, {"SOME_OTHER_VARIABLE": ENV_KEY}, "arc_agent"),
    ],
    ids=["flag", "variable", "flag-over-variable", "neither"],
)
def test_the_flag_beats_the_variable_and_the_variable_beats_arc_agent(
    flag: str | None, environ: dict[str, str], expected: str
) -> None:
    assert su.resolve_cursor_key(flag, environ) == expected


def test_a_named_key_changes_the_cursor_units_ayokey_and_nothing_else() -> None:
    default = su.build_startup_units(su.blank_board(), SCOPE)
    named = su.build_startup_units(su.blank_board(), SCOPE, cursor_key=FLAG_KEY)
    assert _cursor_keys(named) == [FLAG_KEY]
    differ = [index for index, (a, b) in enumerate(zip(default, named, strict=True)) if a != b]
    assert differ == [1], differ  # the cursor, the root's first child
    assert {**named[1], "ayoKey": "arc_agent"} == default[1]
    assert unit_violations(named) == []


@pytest.mark.parametrize("key", ["a" * 128, "A9_-z", "0", FLAG_KEY])
def test_a_key_of_letters_digits_dashes_and_underscores_up_to_128_passes(key: str) -> None:
    assert su.resolve_cursor_key(key, {}) == key
    assert su.resolve_cursor_key(None, {VARIABLE: key}) == key
    assert _cursor_keys(su.build_startup_units(su.blank_board(), SCOPE, cursor_key=key)) == [key]


BAD_KEYS = ["", " ", "-dash-first", "_underscore-first", "has space", "a/b", "acct+visiting-mind", "\xe9", "a" * 129, "line\n"]


@pytest.mark.parametrize("bad", BAD_KEYS)
def test_a_key_the_cursor_cannot_carry_is_refused_from_every_source_and_not_echoed(bad: str) -> None:
    attempts = {
        "flag": lambda: su.resolve_cursor_key(bad, {}),
        "flag-over-a-good-variable": lambda: su.resolve_cursor_key(bad, {VARIABLE: ENV_KEY}),
        "variable": lambda: su.resolve_cursor_key(None, {VARIABLE: bad}),
        "builder": lambda: su.build_startup_units(su.blank_board(), SCOPE, cursor_key=bad),
    }
    for source, attempt in attempts.items():
        with pytest.raises(ValueError, match="must match") as refused:
            attempt()
        if bad.strip():
            assert bad.strip() not in str(refused.value), source


# ---------- main.py: the run's key reaches the cursor unit and the character read ---------- #


@pytest.fixture(autouse=True)
def keep_the_root_logger() -> Iterator[None]:
    """_play adds a stdout and a logs.log handler to the root logger and sets its level: take them back."""
    before, level = list(main.logger.handlers), main.logger.level
    yield
    for handler in list(main.logger.handlers):
        if handler not in before:
            main.logger.removeHandler(handler)
            handler.close()
    main.logger.setLevel(level)


class _Run:
    """main._play up to the session open (g-391-03): the ARC API is faked, and the open records its arguments and ends the run."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.monkeypatch = monkeypatch
        self.opened: list[dict[str, Any]] = []

    def open_session(self, server_key: str, **kwargs: Any) -> Any:
        self.opened.append(kwargs)
        raise AyoaiSessionError("ended by the test at the session open")

    def __call__(self, *argv: str) -> int:
        self.monkeypatch.setattr(sys, "argv", ["main.py", "--game", GAME, *argv])
        return main._play(main.RunServerStop())


@pytest.fixture
def run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, requests_mock: Any) -> _Run:
    monkeypatch.chdir(tmp_path)  # _play writes logs.log into the working directory
    monkeypatch.setenv("AYOAI_LANE", "dev")
    monkeypatch.delenv(VARIABLE, raising=False)
    monkeypatch.setattr(main, "heldout_refusal", lambda game, exam: None)
    requests_mock.get(f"{main.ROOT_URL}/api/games", json=[{"game_id": GAME}])
    requests_mock.post(f"{main.ROOT_URL}/api/scorecard/open", json={"card_id": "card-1"})
    requests_mock.post(f"{main.ROOT_URL}/api/scorecard/close", json={})
    stand_in = _Run(monkeypatch)
    monkeypatch.setattr(main, "open_ayoai_session", stand_in.open_session)
    return stand_in


@pytest.mark.parametrize(
    "argv, environ, expected",
    [
        (["--cursor-key", FLAG_KEY], {}, FLAG_KEY),
        ([], {VARIABLE: ENV_KEY}, ENV_KEY),
        (["--cursor-key", FLAG_KEY], {VARIABLE: ENV_KEY}, FLAG_KEY),
        ([], {}, "arc_agent"),
    ],
    ids=["flag", "variable", "flag-over-variable", "default"],
)
def test_main_puts_the_runs_key_on_the_cursor_unit_and_reads_that_character(
    run: _Run, monkeypatch: pytest.MonkeyPatch, argv: list[str], environ: dict[str, str], expected: str
) -> None:
    for name, value in environ.items():
        monkeypatch.setenv(name, value)
    assert run("--startup-units", *argv) == main.EXIT_AYOAI_SESSION_OPEN
    (opened,) = run.opened
    assert opened["required_characters"] == (expected,)
    assert _cursor_keys([unit for batch in opened["startup_batches"] for unit in batch]) == [expected]


def test_main_with_no_key_sends_the_startup_units_it_sent_before(run: _Run) -> None:
    assert run("--startup-units") == main.EXIT_AYOAI_SESSION_OPEN
    (opened,) = run.opened
    scope = su.scope_of(GAME)
    assert scope is not None
    assert opened["startup_batches"] == su.split_batches(su.build_startup_units(su.blank_board(), scope))
    assert opened["required_characters"] == ("arc_agent",)


def test_main_refuses_a_cursor_key_without_the_startup_units_before_any_call(
    run: _Run, requests_mock: Any, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as stopped:
        run("--no-startup-units", "--cursor-key", FLAG_KEY)
    assert stopped.value.code == 2
    assert "--cursor-key needs --startup-units" in capsys.readouterr().err
    assert requests_mock.call_count == 0
    assert run.opened == []


@pytest.mark.parametrize(
    "argv, environ",
    [(["--cursor-key", "acct+visiting-mind"], {}), ([], {VARIABLE: ""})],
    ids=["mind-token-flag", "empty-variable"],
)
def test_main_refuses_a_bad_key_before_any_call_and_does_not_echo_it(
    run: _Run,
    requests_mock: Any,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    argv: list[str],
    environ: dict[str, str],
) -> None:
    for name, value in environ.items():
        monkeypatch.setenv(name, value)
    with pytest.raises(SystemExit) as stopped:
        run("--startup-units", *argv)
    assert stopped.value.code == 2
    err = capsys.readouterr().err
    assert "must match" in err
    assert "acct+" not in err
    assert requests_mock.call_count == 0
    assert run.opened == []


def test_a_variable_left_set_does_not_stop_a_run_that_sends_no_cursor(run: _Run, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(VARIABLE, "acct+not-a-key")
    assert run("--no-startup-units") == main.EXIT_AYOAI_SESSION_OPEN
    (opened,) = run.opened
    assert opened["startup_batches"] is None
    assert opened["required_characters"] is None
