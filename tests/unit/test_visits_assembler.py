"""eval/visits_assembler.py builds visits.jsonl rows from real-shaped inputs (g-376-56).

The recording lines copy the shapes Recorder writes: one ayoai_session_open line carrying the card
id as ayo_server_key, then one tick per action with decision_provenance and emitted_action. The
scorecard log text is produced by main.read_scorecard_then_close through a handler that uses
main.py's own log format, so the parser is pinned to what main.py really emits and not to a shape
of the test's own. The lines that say how a run ended (the abort error and the Exiting line) are
copied from the per-run logs main.py wrote on cc-03, and the words the parser reads are pinned to
main.py's source.
"""

from __future__ import annotations

import ast
import json
import logging
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

import main as arc_main
from ayoai_streaming_client import AyoaiDecision
from main import read_scorecard_then_close
from structs import FrameData, GameAction, GameState

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "eval"))

import visits_assembler as va  # noqa: E402

GAME = "gm01-aaaa1111"
OTHER = "gm02-bbbb2222"
THIRD = "gm03-cccc3333"
GUID_A = "0a1b2c3d-1111-4222-8333-444455556666"  # the run guid in a recording's and its per-run log's file name
GUID_B = "9f8e7d6c-aaaa-4bbb-8ccc-ddddeeeeffff"
T0 = datetime(2026, 10, 10, 1, 0, 0, tzinfo=timezone.utc)
LOG_FORMAT = "%(asctime)s | %(levelname)s | %(message)s"  # main.py _play


def _stamp(seconds: float) -> str:
    return (T0 + timedelta(seconds=seconds)).isoformat()


def _open_line(card_id: str, at: float) -> dict[str, Any]:
    return {
        "timestamp": _stamp(at),
        "data": {
            "kind": "ayoai_session_open",
            "lane": "dev",
            "ayo_server_key": card_id,
            "ayo_environment_key": "arc-agi-3",
            "ayoai_hostname": "host.example",
            "streaming_url": "https://host.example:8787/AyoStreamingUpdates",
            "env_server_url": "https://host.example:8686",
            "attempts": 3,
            "elapsed_s": 1.5,
            "status_log": [],
        },
    }


def _tick(game: str, at: float, port_tick: int, levels: int, state: str = "NOT_FINISHED") -> dict[str, Any]:
    first = port_tick == 1
    return {
        "timestamp": _stamp(at),
        "data": {
            "game_id": game,
            "frame": [[[0]]],
            "state": state,
            "levels_completed": levels,
            "win_levels": 3,
            "score": levels,
            "action_input": {"id": 0, "data": {"game_id": game}, "reasoning": None},
            "guid": f"guid-{port_tick}",
            "full_reset": False,
            "available_actions": [1, 2],
            "decision_provenance": (
                {"decided_by": "client", "reason": "game-control: state requires RESET",
                 "state": "NOT_PLAYED", "mode": "vessel", "port_tick": port_tick}
                if first else
                {"decided_by": "ayoai-v1", "response_status": "success", "tick": port_tick - 1,
                 "mode": "vessel", "port_tick": port_tick}
            ),
            "emitted_action": {"name": "RESET" if first else "ACTION1", "x": None, "y": None},
        },
    }


def _recording(
    path: Path, card_id: str, game: str, start: float, ticks: int = 8, level_up_at: int | None = 5,
    lose_at: int | None = None,
) -> Path:
    lines = [_open_line(card_id, start)]
    for n in range(1, ticks + 1):
        levels = 1 if level_up_at is not None and n >= level_up_at else 0
        if lose_at is not None and n >= lose_at:
            levels = 0  # the run was lost and the game restarted: levels_completed is per run
        lines.append(_tick(game, start + n, n, levels))
    path.write_text("".join(json.dumps(line) + "\n" for line in lines))
    return path


def _scorecard(card_id: str, levels: int = 1, actions: int = 8) -> dict[str, Any]:
    return {
        "card_id": card_id,
        "api_key": "not-a-real-key",
        "total_actions": actions,
        "total_levels_completed": levels,
        "environments": [{"id": GAME, "levels_completed": levels, "actions": actions, "resets": 1}],
    }


class _Resp:
    def __init__(self, body: Any) -> None:
        self.status_code = 200
        self.text = json.dumps(body)
        self._body = body

    def json(self) -> Any:
        return self._body


class _Session:
    """Answers the scorecard read for any card in `bodies`; the close is accepted."""

    def __init__(self, bodies: dict[str, Any]) -> None:
        self.bodies = bodies

    def get(self, url: str, timeout: float) -> _Resp:
        return _Resp(self.bodies[url.rsplit("/", 1)[1]])

    def post(self, url: str, json: Any = None, timeout: float = 0) -> _Resp:
        return _Resp({})


def _main_log(path: Path, payloads: list[dict[str, Any]]) -> Path:
    """The log text main.py writes: read_scorecard_then_close through main.py's log format."""
    handler = logging.FileHandler(path)
    handler.setFormatter(logging.Formatter(LOG_FORMAT))
    root = logging.getLogger()
    level = root.level
    root.setLevel(logging.INFO)
    root.addHandler(handler)
    try:
        logging.getLogger().info("Connecting to API at: http://localhost")
        for payload in payloads:
            read_scorecard_then_close(_Session({payload["card_id"]: payload}), payload["card_id"])  # type: ignore[arg-type]
        logging.getLogger().info("Game loop finished")
    finally:
        root.removeHandler(handler)
        handler.close()
        root.setLevel(level)
    return path


def _run_log(path: Path, records: list[tuple[str, str]]) -> Path:
    """A per-run log in main.py's line format: one (level, message) per record, a message's later lines unprefixed."""
    path.write_text("".join(f"2026-10-17 12:37:02,753 | {level} | {message}\n" for level, message in records))
    return path


# How the 30 per-run logs on cc-03 end (2026-10-21): 20 finished with the Exiting line alone; 10 carry the abort error,
# the same HTTP 502 text each time, then the Exiting line with the same tick count.
ABORT_HEAD = "AyoAI streaming decision FAILED — aborting play: streaming server returned HTTP 502 (tick 2189): <html>"
ABORTED_RUN = [
    ("INFO", "Connecting to API at: http://localhost"),
    ("ERROR", ABORT_HEAD + "\n<head><title>502 Bad Gateway</title></head>\n<body></body>\n</html>"),
    ("ERROR", "send_delete failed at game end (non-fatal)"),
    ("INFO", "Exiting: agent reached 2189 actions, took 683.5 seconds (3.20 average fps)"),
]
FINISHED_RUN = [
    ("INFO", "Connecting to API at: http://localhost"),
    ("INFO", "Exiting: agent reached 3001 actions, took 1024.2 seconds (2.93 average fps)"),
    ("INFO", "AyoAI server stopped"),
]


def _visit(arm: str, game: str, block: str, index: int, recording: Path) -> dict[str, Any]:
    return {"arm": arm, "game": game, "block": block, "visit_index": index, "recording": recording.name}


def _run(tmp_path: Path, visits: list[dict[str, Any]], run_id: str = "lh-test") -> Path:
    run_dir = tmp_path / run_id
    run_dir.mkdir(exist_ok=True)
    (run_dir / "plan.json").write_text(json.dumps({"run_id": run_id, "visits": visits}))
    return run_dir


def _ledger(path: Path, rows: list[tuple[float, str, float, bool]]) -> Path:
    with path.open("w") as fh:
        for at, game, cost, estimated in rows:
            fh.write(json.dumps({
                "ts": (T0 + timedelta(seconds=at)).isoformat(timespec="seconds"),
                "model": "claude-haiku-4-5",
                "input_tokens": None if estimated else 100,
                "output_tokens": None if estimated else 10,
                "cost_usd": cost,
                "estimated": estimated,
                "game_id": game,
                "run_id": f"theory-{game}-1",
            }) + "\n")
    return path


@pytest.fixture
def rec_dir(tmp_path: Path) -> Path:
    path = tmp_path / "recordings"
    path.mkdir()
    return path


def test_a_visit_row_from_real_shaped_inputs(tmp_path: Path, rec_dir: Path) -> None:
    rec = _recording(rec_dir / "a.recording.jsonl", "card-a", GAME, start=0)
    log = _main_log(tmp_path / "logs.log", [_scorecard("card-a")])
    ledger = _ledger(tmp_path / "ledger.jsonl", [
        (3, GAME, 0.01, False), (6, GAME, 0.02, True),  # inside the visit's window, one at the worst case
        (30, GAME, 0.50, False),                          # same game, after the visit
        (4, OTHER, 0.70, False),                          # inside the window, another game
    ])
    snap = tmp_path / "snap.json"
    snap.write_text(json.dumps({"card-a": {
        "accrued_wall_clock_sec": 12.5, "accrued_inference_calls": 3, "accrued_input_tokens": 900,
        "last_flush_at": "2026-10-10T01:00:09Z", "owner_email": "must-not-be-carried",
    }}))
    run_dir = _run(tmp_path, [_visit("E", GAME, "B1", 1, rec)])

    rows, unreadable = va.assemble(run_dir, rec_dir, [log], [ledger], snap)

    assert unreadable == 0
    assert rows == [{
        "run_id": "lh-test", "arm": "E", "game": GAME, "block": "B1", "visit_index": 1,
        "started_at": _stamp(0), "ended_at": _stamp(8),
        "actions": 8, "levels": 1, "levels_recording": 1, "levels_agree": True,
        "first_level_action": 5, "censored": False, "end_state": "NOT_FINISHED",
        "end_cause": "unknown", "end_cause_detail": None,  # a.recording.jsonl has no run guid, so no log pairs with it
        "spend": {
            "ledger": {"status": "ok", "usd": 0.03, "calls": 2, "estimated_calls": 1},
            "meter": {
                "status": "ok", "accrued_wall_clock_sec": 12.5, "accrued_inference_calls": 3,
                "accrued_input_tokens": 900, "last_flush_at": "2026-10-10T01:00:09Z",
            },
        },
        "mind_wakes": None,
        "mind_wakes_reason": "no visit-extras file for this visit",
        "card_id": "card-a",
        "scorecard": {"status": "present", "total_levels_completed": 1, "total_actions": 8},
        "recording": "a.recording.jsonl",
    }]


def test_a_visit_that_reaches_no_level_is_censored_and_never_imputed(tmp_path: Path, rec_dir: Path) -> None:
    rec = _recording(rec_dir / "z.recording.jsonl", "card-z", GAME, start=0, level_up_at=None)
    log = _main_log(tmp_path / "logs.log", [_scorecard("card-z", levels=0)])
    run_dir = _run(tmp_path, [_visit("E", GAME, "B1", 1, rec)])

    (row,), _ = va.assemble(run_dir, rec_dir, [log])

    assert row["first_level_action"] is None and row["censored"] is True
    assert row["levels"] == 0 and row["levels_recording"] == 0 and row["actions"] == 8


def test_a_missing_scorecard_block_says_so_and_fills_no_value(tmp_path: Path, rec_dir: Path) -> None:
    rec = _recording(rec_dir / "a.recording.jsonl", "card-a", GAME, start=0)
    log = _main_log(tmp_path / "logs.log", [_scorecard("some-other-card")])
    run_dir = _run(tmp_path, [_visit("E", GAME, "B1", 1, rec)])

    (row,), _ = va.assemble(run_dir, rec_dir, [log])

    assert row["scorecard"] == {"status": "scorecard block missing"}
    assert row["levels"] is None and row["levels_agree"] is None
    assert row["levels_recording"] == 1  # the recording's own count is still reported, under its own name


def test_a_scorecard_that_disagrees_with_the_recording_is_flagged(tmp_path: Path, rec_dir: Path) -> None:
    rec = _recording(rec_dir / "a.recording.jsonl", "card-a", GAME, start=0)
    log = _main_log(tmp_path / "logs.log", [_scorecard("card-a", levels=2)])
    run_dir = _run(tmp_path, [_visit("E", GAME, "B1", 1, rec)])

    (row,), _ = va.assemble(run_dir, rec_dir, [log])

    assert (row["levels"], row["levels_recording"], row["levels_agree"]) == (2, 1, False)


def test_a_visit_that_reaches_a_level_and_then_loses_the_run_keeps_the_level(tmp_path: Path, rec_dir: Path) -> None:
    """levels_completed is per run and a lost run restarts at 0, so the visit's count is the best tick.

    Measured on three real vessel recordings (g-376-56, first positive control): runs reached level 1 at
    tick 24 and were lost, and the last tick, inside a run that had not reached it yet, read 0 while the
    official scorecard said 1.
    """
    rec = _recording(rec_dir / "a.recording.jsonl", "card-a", GAME, start=0, level_up_at=3, lose_at=6)
    log = _main_log(tmp_path / "logs.log", [_scorecard("card-a", levels=1)])
    run_dir = _run(tmp_path, [_visit("E", GAME, "B1", 1, rec)])

    (row,), _ = va.assemble(run_dir, rec_dir, [log])

    assert (row["levels"], row["levels_recording"], row["levels_agree"]) == (1, 1, True)
    assert row["first_level_action"] == 3 and row["censored"] is False


def test_the_parser_reads_what_main_writes_and_picks_by_card_id(tmp_path: Path) -> None:
    log = _main_log(tmp_path / "logs.log", [_scorecard("card-1", levels=1), _scorecard("card-2", levels=3)])

    found, unreadable = va.read_scorecards([log])

    assert unreadable == 0
    assert {k: v["total_levels_completed"] for k, v in found.items()} == {"card-1": 1, "card-2": 3}
    assert "api_key" not in found["card-1"]  # main.py never logs the key


def test_an_unreadable_block_is_counted_and_two_different_blocks_for_a_card_are_refused(tmp_path: Path) -> None:
    log = _main_log(tmp_path / "logs.log", [_scorecard("card-1")])
    with log.open("a") as fh:
        fh.write(f"2026-10-10 01:00:00,000 | INFO | {va.SCORECARD_MARKER}\n")
        fh.write("2026-10-10 01:00:00,001 | INFO | {not json\n")
    found, unreadable = va.read_scorecards([log])
    assert list(found) == ["card-1"] and unreadable == 1

    clash = _main_log(tmp_path / "clash.log", [_scorecard("card-1", levels=1), _scorecard("card-1", levels=2)])
    with pytest.raises(va.AssemblyRefused, match="two different official scorecard blocks"):
        va.read_scorecards([clash])


def test_a_recording_with_no_card_id_is_refused(tmp_path: Path, rec_dir: Path) -> None:
    no_key = rec_dir / "nokey.recording.jsonl"
    first = _open_line("", 0)
    del first["data"]["ayo_server_key"]
    no_key.write_text(json.dumps(first) + "\n" + json.dumps(_tick(GAME, 1, 1, 0)) + "\n")
    mocked = rec_dir / "mocked.recording.jsonl"
    line = _open_line("card-m", 0)
    line["data"]["kind"] = "ayoai_session_open_mocked"
    mocked.write_text(json.dumps(line) + "\n" + json.dumps(_tick(GAME, 1, 1, 0)) + "\n")

    for rec in (no_key, mocked):
        run_dir = _run(tmp_path, [_visit("E", GAME, "B1", 1, rec)])
        with pytest.raises(va.AssemblyRefused, match="not a served visit"):
            va.assemble(run_dir, rec_dir, [])


def test_a_recording_cut_off_mid_line_is_refused_and_one_with_no_ticks_is_a_zero_action_row(
    tmp_path: Path, rec_dir: Path
) -> None:
    cut = rec_dir / "cut.recording.jsonl"
    cut.write_text(json.dumps(_open_line("card-c", 0)) + "\n" + json.dumps(_tick(GAME, 1, 1, 0)) + "\n" + '{"timestamp": "2026-10-1')
    with pytest.raises(va.AssemblyRefused, match="cut.recording.jsonl line 3: unreadable"):
        va.assemble(_run(tmp_path, [_visit("E", GAME, "B1", 1, cut)]), rec_dir, [])

    empty = rec_dir / "empty.recording.jsonl"
    empty.write_text("")
    with pytest.raises(va.AssemblyRefused, match="the recording is empty"):
        va.assemble(_run(tmp_path, [_visit("E", GAME, "B1", 1, empty)], "lh-empty"), rec_dir, [])

    # A session that opened and sent nothing is a failure to report (house rule 5), not a gap to hide.
    idle = rec_dir / "idle.recording.jsonl"
    idle.write_text(json.dumps(_open_line("card-i", 0)) + "\n")
    (row,), _ = va.assemble(_run(tmp_path, [_visit("E", GAME, "B1", 1, idle)], "lh-idle"), rec_dir, [])
    assert (row["actions"], row["first_level_action"], row["censored"], row["end_state"]) == (0, None, True, None)
    assert row["started_at"] == row["ended_at"] == _stamp(0)


def test_ledger_rows_count_only_for_this_game_inside_the_window(tmp_path: Path, rec_dir: Path) -> None:
    rec = _recording(rec_dir / "a.recording.jsonl", "card-a", GAME, start=0)
    run_dir = _run(tmp_path, [_visit("E", GAME, "B1", 1, rec)])
    quiet = _ledger(tmp_path / "quiet.jsonl", [(99, GAME, 1.0, False)])

    (given,), _ = va.assemble(run_dir, rec_dir, [], [quiet])
    (none,), _ = va.assemble(run_dir, rec_dir, [])

    assert given["spend"]["ledger"] == {"status": "ok", "usd": 0.0, "calls": 0, "estimated_calls": 0}
    assert none["spend"]["ledger"] == {"status": "no ledger given"}  # unknown is not $0
    with pytest.raises(va.AssemblyRefused, match="is not a file"):
        va.assemble(run_dir, rec_dir, [], [tmp_path / "typo.jsonl"])  # a missing ledger must not read as $0
    bad = tmp_path / "bad.jsonl"
    bad.write_text("not json\n")
    with pytest.raises(va.AssemblyRefused, match="unreadable"):
        va.assemble(run_dir, rec_dir, [], [bad])  # spend_meter's fail-closed read is kept, as a refusal


def test_overlapping_visits_of_one_game_make_the_ledger_ambiguous(tmp_path: Path, rec_dir: Path) -> None:
    e1 = _recording(rec_dir / "e1.recording.jsonl", "card-e1", GAME, start=0)
    f1 = _recording(rec_dir / "f1.recording.jsonl", "card-f1", GAME, start=4)  # runs beside e1
    e2 = _recording(rec_dir / "e2.recording.jsonl", "card-e2", GAME, start=100)
    ledger = _ledger(tmp_path / "ledger.jsonl", [(5, GAME, 0.1, False), (103, GAME, 0.2, False)])
    run_dir = _run(tmp_path, [_visit("E", GAME, "B1", 1, e1), _visit("F", GAME, "B3", 1, f1), _visit("E", GAME, "B2", 2, e2)])

    rows, _ = va.assemble(run_dir, rec_dir, [], [ledger])

    assert [r["spend"]["ledger"]["status"] for r in rows] == [
        "ambiguous: another visit of this game overlaps in time",
        "ambiguous: another visit of this game overlaps in time",
        "ok",
    ]
    assert rows[2]["spend"]["ledger"]["usd"] == 0.2


def test_meter_snapshot_states_what_is_absent(tmp_path: Path, rec_dir: Path) -> None:
    rec = _recording(rec_dir / "a.recording.jsonl", "card-a", GAME, start=0)
    run_dir = _run(tmp_path, [_visit("E", GAME, "B1", 1, rec)])
    snap = tmp_path / "snap.json"

    snap.write_text(json.dumps({"card-other": {"accrued_inference_calls": 1}}))
    (other,), _ = va.assemble(run_dir, rec_dir, [], None, snap)
    snap.write_text(json.dumps({"card-a": {"owner_email": "x"}}))
    (bare,), _ = va.assemble(run_dir, rec_dir, [], None, snap)
    (unset,), _ = va.assemble(run_dir, rec_dir, [])

    assert other["spend"]["meter"] == {"status": "no snapshot row for this card"}
    assert bare["spend"]["meter"] == {"status": "snapshot row carries no accrued_* field"}
    assert unset["spend"]["meter"] == {"status": "no snapshot given"}
    assert all(r["mind_wakes"] is None and r["mind_wakes_reason"] == va.NO_EXTRAS_REASON for r in (other, bare, unset))


def _extras(run_dir: Path, position: int, **over: Any) -> Path:
    """visit-extras/<NN>.json as seq_driver_tools.py extras writes it (design/long-horizon-protocol.md, Amendment 4)."""
    row: dict[str, Any] = {"k": position, "label": f"V{position:02d}", "game": GAME, "block": "B1", "mind_wakes": {"value": 19}}
    row.update(over)
    path = run_dir / "visit-extras" / f"{position:02d}.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(row))
    return path


@pytest.mark.parametrize("count", [0, 19])
def test_the_mind_wake_count_the_extras_carry_reaches_the_row_and_a_zero_stays_a_zero(
    tmp_path: Path, rec_dir: Path, count: int
) -> None:
    rec = _recording(rec_dir / "a.recording.jsonl", "card-a", GAME, start=0)
    run_dir = _run(tmp_path, [_visit("E", GAME, "B1", 1, rec)])
    _extras(run_dir, 1, mind_wakes={"value": count})

    (row,), _ = va.assemble(run_dir, rec_dir, [])

    assert row["mind_wakes"] == count and row["mind_wakes"] is not None and row["mind_wakes_reason"] is None


def test_a_null_count_keeps_its_reason_and_a_visit_with_no_extras_file_says_so(tmp_path: Path, rec_dir: Path) -> None:
    first = _recording(rec_dir / "a.recording.jsonl", "card-a", GAME, start=0)
    second = _recording(rec_dir / "b.recording.jsonl", "card-b", GAME, start=20)
    run_dir = _run(tmp_path, [_visit("E", GAME, "B1", 1, first), _visit("E", GAME, "B1", 2, second)])
    reason = f"log of {GAME} does not cover the window " + "y" * 300  # a game id, and more text than the cut allows
    _extras(run_dir, 1, mind_wakes={"value": None, "reason": reason})

    rows, _ = va.assemble(run_dir, rec_dir, [])

    assert rows[0]["mind_wakes"] is None
    assert rows[0]["mind_wakes_reason"].startswith("log of <game> does not cover the window ")
    assert len(rows[0]["mind_wakes_reason"]) == 200
    assert not any(part in rows[0]["mind_wakes_reason"] for part in GAME.split("-"))  # masked before the cut
    assert rows[1]["mind_wakes"] is None and rows[1]["mind_wakes_reason"] == va.NO_EXTRAS_REASON


@pytest.mark.parametrize("over, why", [
    ({"game": OTHER}, "its game is not the game of plan visit 1"),
    ({"block": "B2"}, "its block is not the block of plan visit 1"),
    ({"k": 2}, "its k is not the k of plan visit 1"),
    ({"mind_wakes": 5}, "mind_wakes is not an object with a value"),
    ({"mind_wakes": {"reason": "no value key"}}, "mind_wakes is not an object with a value"),
    ({"mind_wakes": {"value": None}}, "a null mind_wakes carries no reason"),
    ({"mind_wakes": {"value": None, "reason": "  "}}, "a null mind_wakes carries no reason"),
    ({"mind_wakes": {"value": -1}}, "not a non-negative integer"),
    ({"mind_wakes": {"value": True}}, "not a non-negative integer"),
    ({"mind_wakes": {"value": 2.5}}, "not a non-negative integer"),
    ({"mind_wakes": {"value": "19"}}, "not a non-negative integer"),
])
def test_extras_that_name_another_visit_or_hold_a_bad_count_refuse_the_run(
    tmp_path: Path, rec_dir: Path, over: dict[str, Any], why: str
) -> None:
    rec = _recording(rec_dir / "a.recording.jsonl", "card-a", GAME, start=0)
    run_dir = _run(tmp_path, [_visit("E", GAME, "B1", 1, rec)])
    _extras(run_dir, 1, **over)

    with pytest.raises(va.AssemblyRefused, match=why):
        va.assemble(run_dir, rec_dir, [])


def test_an_extras_file_that_is_not_json_refuses_the_run(tmp_path: Path, rec_dir: Path) -> None:
    rec = _recording(rec_dir / "a.recording.jsonl", "card-a", GAME, start=0)
    run_dir = _run(tmp_path, [_visit("E", GAME, "B1", 1, rec)])
    _extras(run_dir, 1).write_text("{")

    with pytest.raises(va.AssemblyRefused, match="unreadable"):
        va.assemble(run_dir, rec_dir, [])


def test_the_plan_must_list_a_persistent_minds_visits_in_the_order_played(tmp_path: Path, rec_dir: Path) -> None:
    first = _recording(rec_dir / "first.recording.jsonl", "card-1", GAME, start=0)
    second = _recording(rec_dir / "second.recording.jsonl", "card-2", OTHER, start=100)
    run_dir = _run(tmp_path, [_visit("E", OTHER, "B1", 1, second), _visit("E", GAME, "B1", 1, first)])
    with pytest.raises(va.AssemblyRefused, match="not list the visits in the order played"):
        va.assemble(run_dir, rec_dir, [])

    # The same two recordings in two different arms are two Minds, not a sequence.
    run_dir = _run(tmp_path, [_visit("F", OTHER, "B3", 1, second), _visit("E", GAME, "B1", 1, first)])
    rows, _ = va.assemble(run_dir, rec_dir, [])
    assert [r["arm"] for r in rows] == ["F", "E"]  # row order is the plan's order


def test_visit_index_counts_an_arms_visits_to_a_game_from_one(tmp_path: Path, rec_dir: Path) -> None:
    first = _recording(rec_dir / "first.recording.jsonl", "card-1", GAME, start=0)
    again = _recording(rec_dir / "again.recording.jsonl", "card-2", GAME, start=100)
    ok = _run(tmp_path, [_visit("E", GAME, "B1", 1, first), _visit("E", GAME, "B2", 2, again)])
    assert [r["visit_index"] for r in va.assemble(ok, rec_dir, [])[0]] == [1, 2]

    skipped = _run(tmp_path, [_visit("E", GAME, "B1", 1, first), _visit("E", GAME, "B2", 3, again)], "lh-skip")
    with pytest.raises(va.AssemblyRefused, match="out of sequence, expected 2"):
        va.assemble(skipped, rec_dir, [])

    f_second = _run(tmp_path, [_visit("F", GAME, "B3", 2, first)], "lh-f")
    with pytest.raises(va.AssemblyRefused, match="an F plays one game once"):
        va.assemble(f_second, rec_dir, [])


def test_the_plan_must_agree_with_the_recordings(tmp_path: Path, rec_dir: Path) -> None:
    rec = _recording(rec_dir / "a.recording.jsonl", "card-a", GAME, start=0)
    wrong_game = _run(tmp_path, [_visit("E", OTHER, "B1", 1, rec)], "lh-game")
    with pytest.raises(va.AssemblyRefused, match="the plan says game"):
        va.assemble(wrong_game, rec_dir, [])

    twin = _recording(rec_dir / "twin.recording.jsonl", "card-a", GAME, start=100)  # same card id
    shared = _run(tmp_path, [_visit("E", GAME, "B1", 1, rec), _visit("E", GAME, "B2", 2, twin)], "lh-card")
    with pytest.raises(va.AssemblyRefused, match="share a card id"):
        va.assemble(shared, rec_dir, [])

    elsewhere = _run(tmp_path, [_visit("E", GAME, "B1", 1, rec)], "lh-name")
    (elsewhere / "plan.json").write_text(json.dumps({"run_id": "another-run", "visits": [_visit("E", GAME, "B1", 1, rec)]}))
    with pytest.raises(va.AssemblyRefused, match="run_id must equal the run directory's name"):
        va.assemble(elsewhere, rec_dir, [])


def test_main_writes_rows_in_plan_order_refuses_to_overwrite_and_exits_2_on_refusal(
    tmp_path: Path, rec_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    a = _recording(rec_dir / "a.recording.jsonl", "card-a", GAME, start=0)
    b = _recording(rec_dir / "b.recording.jsonl", "card-b", OTHER, start=100, level_up_at=None)
    log = _main_log(tmp_path / "logs.log", [_scorecard("card-a")])
    run_dir = _run(tmp_path, [_visit("E", GAME, "B1", 1, a), _visit("E", OTHER, "B1", 1, b)])
    argv = ["--run-dir", str(run_dir), "--recordings-dir", str(rec_dir), "--log", str(log)]

    assert va.main(argv) == 0
    rows = [json.loads(line) for line in (run_dir / "visits.jsonl").read_text().splitlines()]
    assert [r["recording"] for r in rows] == ["a.recording.jsonl", "b.recording.jsonl"]
    out = capsys.readouterr().out
    assert "wrote 2 rows" in out and "1 read 'scorecard block missing'" in out
    assert rows[1]["scorecard"] == {"status": "scorecard block missing"}

    assert va.main(argv) == 2
    assert "exists" in capsys.readouterr().err

    bad = _run(tmp_path, [_visit("E", GAME, "B1", 1, rec_dir / "absent.jsonl")], "lh-bad")
    assert va.main(["--run-dir", str(bad), "--recordings-dir", str(rec_dir), "--log", str(log)]) == 2
    assert not (bad / "visits.jsonl").exists()


def test_an_aborted_run_and_a_finished_run_read_as_what_main_logged(tmp_path: Path) -> None:
    aborted = _run_log(tmp_path / f"{GAME}.{GUID_A}.logs.log", ABORTED_RUN)
    finished = _run_log(tmp_path / f"{GAME}.{GUID_B}.logs.log", FINISHED_RUN)

    # The aborted run also has an Exiting line and a second ERROR record; the abort still wins.
    assert va.read_end_cause(aborted) == ("aborted", ABORT_HEAD)
    assert va.read_end_cause(finished) == ("exited", None)


def test_only_a_prefixed_error_record_aborts_a_run_and_only_a_prefixed_info_record_exits_it(tmp_path: Path) -> None:
    log = _run_log(tmp_path / "decoys.log", [
        ("INFO", "retrying after a server fault; not aborting play yet"),  # the words, at the wrong level
        ("ERROR", "send_delete failed at game end (non-fatal)"),  # an ERROR that is not an abort
        ("WARNING", "Exiting: agent reached 5 actions"),  # the words, at the wrong level
        ("INFO", "Failed to get frame, stopping"),
        ("ERROR", "Game loop interrupted by user"),
    ])
    # An unprefixed line continues the record before it (an HTML body, a traceback), so it is never a record.
    log.write_text(log.read_text() + "aborting play\nExiting: agent reached 1 actions\n")

    assert va.read_end_cause(log) == ("unknown", None)


def test_the_detail_is_cut_to_200_characters_and_never_holds_a_game_id(tmp_path: Path) -> None:
    lead = "AyoAI session OPEN FAILED — aborting play: "
    message = lead + "x" * (190 - len(lead)) + f" {GAME} " + "y" * 100  # the id sits across the cut
    log = _run_log(tmp_path / "long.log", [("ERROR", message)])

    cause, detail = va.read_end_cause(log)

    assert cause == "aborted" and detail is not None and len(detail) == 200
    assert "<game>" in detail
    assert not any(part in detail for part in GAME.split("-"))  # masked before the cut, so no half id is left


def test_an_aborted_visit_is_told_from_one_that_used_its_budget(tmp_path: Path, rec_dir: Path) -> None:
    """All three visits stop at NOT_FINISHED and reach no level, so end_state and censored cannot tell them apart."""
    cut = _recording(rec_dir / f"{GAME}.vessel.0.{GUID_A}.recording.jsonl", "card-a", GAME, start=0, level_up_at=None)
    full = _recording(rec_dir / f"{OTHER}.vessel.0.{GUID_B}.recording.jsonl", "card-b", OTHER, start=100, level_up_at=None)
    lone = _recording(rec_dir / "lone.recording.jsonl", "card-c", THIRD, start=200, level_up_at=None)
    logs = [
        _run_log(tmp_path / f"{OTHER}.{GUID_B}.logs.log", FINISHED_RUN),  # listed first: the pairing is by guid, not by order
        _run_log(tmp_path / f"{GAME}.{GUID_A}.logs.log", ABORTED_RUN),
        _run_log(tmp_path / "logs.log", ABORTED_RUN),  # no guid in its name: it pairs with no recording
    ]
    run_dir = _run(tmp_path, [
        _visit("E", GAME, "B1", 1, cut), _visit("E", OTHER, "B1", 1, full), _visit("E", THIRD, "B1", 1, lone),
    ])

    rows, _ = va.assemble(run_dir, rec_dir, logs)

    assert [(r["end_state"], r["censored"]) for r in rows] == [("NOT_FINISHED", True)] * 3
    assert [(r["end_cause"], r["end_cause_detail"]) for r in rows] == [
        ("aborted", ABORT_HEAD), ("exited", None), ("unknown", None),
    ]


def test_two_different_logs_for_one_run_guid_are_refused_and_one_file_given_twice_is_one_log(
    tmp_path: Path, rec_dir: Path
) -> None:
    rec = _recording(rec_dir / f"{GAME}.vessel.0.{GUID_A}.recording.jsonl", "card-a", GAME, start=0)
    first = _run_log(tmp_path / f"{GAME}.{GUID_A}.logs.log", ABORTED_RUN)
    (tmp_path / "elsewhere").mkdir()
    second = _run_log(tmp_path / "elsewhere" / f"{GAME}.{GUID_A}.logs.log", FINISHED_RUN)
    run_dir = _run(tmp_path, [_visit("E", GAME, "B1", 1, rec)])

    with pytest.raises(va.AssemblyRefused, match="two logs carry run guid"):
        va.assemble(run_dir, rec_dir, [first, second])
    (row,), _ = va.assemble(run_dir, rec_dir, [first, first])
    assert row["end_cause"] == "aborted"


# What main.py logs on each of the play loop's other early ends, ahead of the Exiting line _play writes after every end.
EARLY_END_RUNS = [
    ("no_frame", [("ERROR", "Action failed: 400 - bad request"), ("ERROR", "Failed to get frame, stopping")]),
    ("crashed", [("ERROR", "Game loop failed with error: boom\nTraceback (most recent call last):\nValueError: boom")]),
    ("interrupted", [("INFO", "Game loop interrupted by user")]),
]


@pytest.mark.parametrize(("cause", "records"), EARLY_END_RUNS, ids=[cause for cause, _ in EARLY_END_RUNS])
def test_each_other_early_end_reads_as_its_own_cause_and_beats_the_exiting_line(
    tmp_path: Path, cause: str, records: list[tuple[str, str]]
) -> None:
    exiting = ("INFO", "Exiting: agent reached 12 actions, took 4.0 seconds (3.00 average fps)")
    log = _run_log(tmp_path / "run.log", [*records, exiting])

    assert va.read_end_cause(log) == (cause, records[-1][1].splitlines()[0])


@pytest.mark.parametrize(
    ("second_move", "cause"),
    [(None, "no_frame"), (RuntimeError("the action sender broke"), "crashed"), (KeyboardInterrupt(), "interrupted")],
    ids=["no-frame", "crash", "ctrl-c"],
)
def test_the_log_run_game_loop_writes_for_an_early_end_reads_as_that_end(
    tmp_path: Path, second_move: Any, cause: str
) -> None:
    """main.py's own loop writes the records, in main.py's line format, and the assembler reads them back."""
    log = logging.getLogger(f"test_end_cause.{cause}")
    log.setLevel(logging.INFO)
    log.propagate = False
    handler = logging.FileHandler(tmp_path / "run.log", encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s"))
    log.addHandler(handler)
    client = MagicMock()
    client.choose_action.return_value = AyoaiDecision(
        action=GameAction.ACTION1, x=None, y=None, reasoning=None, provenance={}
    )
    first = FrameData(game_id=GAME, state=GameState.NOT_FINISHED, guid="g-0")
    sender = MagicMock(side_effect=[first, second_move])
    try:
        arc_main.run_game_loop(client, sender, FrameData(score=0), max_actions=5, log=log)
    finally:
        log.removeHandler(handler)
        handler.close()

    assert va.read_end_cause(tmp_path / "run.log")[0] == cause


def test_the_words_the_assembler_reads_are_the_words_main_writes() -> None:
    tree = ast.parse(Path(arc_main.__file__).read_text())
    strings = [n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)]
    aborting = [s for s in strings if "aborting" in s]

    assert aborting, "main.py no longer says 'aborting' anywhere: every run would read as exited"
    assert all(va.ABORT_MARKER in s for s in aborting), aborting  # one reworded abort path would read as exited
    assert any(s.startswith(va.EXIT_PREFIX) for s in strings), "main.py no longer writes the Exiting line"
    for _, start, cause in va.EARLY_ENDS:
        assert any(s.startswith(start) for s in strings), f"main.py no longer says {start!r}: {cause} reads as exited"
    assert va.GAME_ID_SHAPE.pattern == arc_main.GAME_ID_SHAPE.pattern
