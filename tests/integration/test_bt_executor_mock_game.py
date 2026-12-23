"""End-to-end integration test: BehaviorTreeStreamingAdapter via run_game_loop.

Per g-315-291 (asp-315, thin-border). Verifies the ARC repo executes a
server-generated behavior tree as a THIN EXECUTOR over the SAME run_game_loop
production uses:

  initial_frame (NOT_PLAYED)
    -> run_game_loop
       -> BehaviorTreeStreamingAdapter.choose_action -> RESET (client, game-control)
       -> action_sender(RESET, ...)                  -> NOT_FINISHED frame
       -> BehaviorTreeStreamingAdapter.send_add       -> no-op
       -> choose_action -> walks the tree -> ACTION1, ACTION2, ACTION3, cycling
       -> WIN frame                                   -> loop terminates
       -> send_delete                                 -> no-op

No HTTP, no MockAyoaiServer (the executor decides locally, off the tree) — the
adapter's contract is "AyoaiStreamingClient public surface, local tree-walking
decision source". Mirrors tests/integration/test_solver_v2_mock_game.py.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any

import pytest

from ayoai_streaming_client import AyoaiStreamingClient
from main import run_game_loop
from recorder import Recorder
from solver_v2.bt_streaming_adapter import (
    DECIDED_BY_BT_EXECUTOR,
    BehaviorTreeStreamingAdapter,
    ServedTreeStreamingAdapter,
)
from structs import FrameData, GameAction, GameState

AVAILABLE = [
    GameAction.RESET,
    GameAction.ACTION1,
    GameAction.ACTION2,
    GameAction.ACTION3,
]


def _task(arc_action: str, x: int | None = None, y: int | None = None) -> dict:
    return {
        "nodeType": "Task",
        "name": f"Task ({arc_action})",
        "nodeId": f"t_{arc_action}",
        "arcAction": arc_action,
        "nodeParams": {} if x is None else {"x": x, "y": y},
    }


def _selector(*children: dict) -> dict:
    return {"nodeType": "Selector", "name": "ArcExploration", "nodeId": "arc_1",
            "nodes": list(children)}


def _initial_not_played() -> FrameData:
    return FrameData(
        game_id="bt-test",
        frame=[[[0]]],
        state=GameState.NOT_PLAYED,
        score=0,
        guid="g-init",
        available_actions=AVAILABLE,
    )


def _live_frame(
    score: int, guid: str, state: GameState = GameState.NOT_FINISHED
) -> FrameData:
    return FrameData(
        game_id="bt-test",
        frame=[[[4, 4], [3, 8]]],
        state=state,
        score=score,
        guid=guid,
        available_actions=AVAILABLE,
    )


class _ScriptedActionSender:
    """callable(action, guid, x, y) -> FrameData | None; returns scripted frames."""

    def __init__(self, scripted_frames: list[FrameData]) -> None:
        self.scripted_frames = list(scripted_frames)
        self.calls: list[tuple[GameAction, str | None, int | None, int | None]] = []

    def __call__(
        self,
        action: GameAction,
        guid: str | None,
        x: int | None,
        y: int | None,
    ) -> FrameData | None:
        self.calls.append((action, guid, x, y))
        if not self.scripted_frames:
            return None
        return self.scripted_frames.pop(0)


def test_run_game_loop_executes_behavior_tree() -> None:
    tree = _selector(_task("ACTION1"), _task("ACTION2"), _task("ACTION3"))
    adapter = BehaviorTreeStreamingAdapter(
        tree, ayo_server_key="card-test", arc_game_id="bt-test"
    )
    scripted = [
        _live_frame(score=0, guid="play-1"),
        _live_frame(score=0, guid="play-1"),
        _live_frame(score=1, guid="play-1"),
        _live_frame(score=1, guid="play-1"),
        _live_frame(score=2, guid="play-1", state=GameState.WIN),
    ]
    sender = _ScriptedActionSender(scripted)

    action_count, elapsed, _ = run_game_loop(
        streaming_client=adapter,
        action_sender=sender,
        initial_frame=_initial_not_played(),
        recorder=None,
        max_actions=20,
        game_id="bt-test",
        log=logging.getLogger("test"),
    )

    assert action_count >= 4
    assert elapsed >= 0

    # First action is RESET (game-control: state=NOT_PLAYED).
    assert sender.calls, "action_sender never called"
    assert sender.calls[0][0] == GameAction.RESET

    # Strategic actions are the tree's Task leaves in pre-order, cycled.
    strategic = [c[0] for c in sender.calls[1:]]
    expected_cycle = [GameAction.ACTION1, GameAction.ACTION2, GameAction.ACTION3]
    assert strategic, "no strategic actions issued"
    for i, ga in enumerate(strategic):
        assert ga == expected_cycle[i % 3], (
            f"strategic[{i}] = {ga}, expected {expected_cycle[i % 3]}"
        )

    # tick increments only on strategic decisions (RESET does not advance).
    assert adapter.tick == len(strategic)


def test_choose_action_provenance_is_bt_executor() -> None:
    tree = _selector(_task("ACTION2"))
    adapter = BehaviorTreeStreamingAdapter(tree, ayo_server_key="card-x")
    decision = adapter.choose_action(_live_frame(score=0, guid="p"))
    assert decision.action == GameAction.ACTION2
    assert decision.provenance["decided_by"] == DECIDED_BY_BT_EXECUTOR


def test_choose_action_game_control_resets() -> None:
    tree = _selector(_task("ACTION1"))
    adapter = BehaviorTreeStreamingAdapter(tree)
    for state in (GameState.NOT_PLAYED, GameState.GAME_OVER):
        d = adapter.choose_action(_live_frame(score=0, guid="p", state=state))
        assert d.action == GameAction.RESET
        assert d.provenance["decided_by"] == "client"
    # game-control decisions do not advance the strategic tick.
    assert adapter.tick == 0


def test_action6_coords_flow_through_decision() -> None:
    tree = _selector(_task("ACTION6", 5, 9))
    adapter = BehaviorTreeStreamingAdapter(tree)
    d = adapter.choose_action(_live_frame(score=0, guid="p"))
    assert d.action == GameAction.ACTION6
    assert d.x == 5 and d.y == 9


def test_corrected_path_runs_end_to_end_and_records(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """g-315-293: the corrected path executes end-to-end AND produces a recording.

    Drives the full production run_game_loop with a server-shaped ARC behavior
    tree (Selector + the strategic GameActions as Task leaves, mirroring the
    Env Server's ArcBehaviorTreeService.serializeTreeNodeForArc output) routed
    through the thin BehaviorTreeStreamingAdapter (g-315-291), against a scripted
    mock game, with a real Recorder attached. Closes the recorder=None gap the
    g-315-291 tests left: confirms a complete loop runs (RESET -> strategic
    actions -> the last scripted frame) AND a recording JSONL is written with one
    record per tick carrying frame data + decision provenance.

    The live-ARC game transport (three.arcprize.org) and the live-frontier
    server-side BT generation remain gated on ARC_API_KEY + a running Java Env
    Server + frontier creds (none present in this environment) — this is the
    in-process mock-game half of g-315-293, the same lane the integration tests
    above exercise, extended to prove the recording artifact.
    """
    monkeypatch.setenv("RECORDINGS_DIR", str(tmp_path))

    # Server-shaped tree: the strategic ARC GameActions as Task leaves.
    tree = _selector(
        _task("ACTION1"),
        _task("ACTION2"),
        _task("ACTION3"),
        _task("ACTION4"),
        _task("ACTION5"),
        _task("ACTION6", 7, 11),
        _task("ACTION7"),
    )
    adapter = BehaviorTreeStreamingAdapter(
        tree, ayo_server_key="card-g315293", arc_game_id="bt-frontier"
    )
    # Scripted mock game: RESET resolves to a live frame, then the score climbs
    # and the attempt is lost. The loop answers that GAME_OVER with a RESET, finds
    # the script used up and stops.
    scripted = [
        _live_frame(score=0, guid="play-1"),
        _live_frame(score=0, guid="play-1"),
        _live_frame(score=1, guid="play-1"),
        _live_frame(score=1, guid="play-1"),
        _live_frame(score=2, guid="play-1"),
        _live_frame(score=2, guid="play-1", state=GameState.GAME_OVER),
    ]
    sender = _ScriptedActionSender(scripted)
    recorder = Recorder(prefix="arc-bt.frontier.mock")

    action_count, elapsed, _ = run_game_loop(
        streaming_client=adapter,
        action_sender=sender,
        initial_frame=_initial_not_played(),
        recorder=recorder,
        max_actions=20,
        game_id="bt-frontier",
        log=logging.getLogger("test"),
    )

    # Complete loop executed: RESET first, strategic actions, the script used up.
    assert action_count >= 5
    assert elapsed >= 0
    assert sender.calls[0][0] == GameAction.RESET

    # A recording was produced: file on disk, one record per successful tick.
    assert os.path.isfile(recorder.filename), "no recording file written"
    events = recorder.get()
    assert len(events) == action_count, "recorded count != loop action count"

    # First record is the client RESET; strategic records carry bt-executor
    # provenance; the last record is the script's GAME_OVER frame.
    assert events[0]["data"]["decision_provenance"]["decided_by"] == "client"
    strategic = [
        e
        for e in events
        if e["data"]["decision_provenance"].get("decided_by")
        == DECIDED_BY_BT_EXECUTOR
    ]
    assert strategic, "no bt-executor-attributed records"
    assert events[-1]["data"]["state"] == GameState.GAME_OVER.value


def test_recording_captures_emitted_action(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """g-315-297: the recording captures the EMITTED decision.action.

    g-315-295 found that record["action_input"] is the SERVER-returned frame's
    field — mock-defaults to RESET=0, and on live only reflects the emitted
    action if the ARC API echoes it — NOT the action the client emitted. The
    remediation (main.py) adds an "emitted_action" block to every record from
    decision.action. This test pins it: each recorded tick's emitted_action.name
    matches the GameAction actually sent to action_sender, and reflects the real
    strategic action even though action_input mock-defaults to RESET=0.
    """
    monkeypatch.setenv("RECORDINGS_DIR", str(tmp_path))
    tree = _selector(
        _task("ACTION1"),
        _task("ACTION2"),
        _task("ACTION3"),
        _task("ACTION6", 7, 11),
    )
    adapter = BehaviorTreeStreamingAdapter(
        tree, ayo_server_key="card-g315297", arc_game_id="bt-frontier"
    )
    scripted = [
        _live_frame(score=0, guid="play-1"),
        _live_frame(score=0, guid="play-1"),
        _live_frame(score=1, guid="play-1"),
        _live_frame(score=1, guid="play-1"),
        _live_frame(score=2, guid="play-1"),
        _live_frame(score=2, guid="play-1", state=GameState.GAME_OVER),
    ]
    sender = _ScriptedActionSender(scripted)
    recorder = Recorder(prefix="arc-bt.frontier.mock")

    action_count, _, _ = run_game_loop(
        streaming_client=adapter,
        action_sender=sender,
        initial_frame=_initial_not_played(),
        recorder=recorder,
        max_actions=20,
        game_id="bt-frontier",
        log=logging.getLogger("test"),
    )

    events = recorder.get()
    assert len(events) == action_count

    # events[i] corresponds 1:1 to the i-th action_sender call that returned a
    # frame (both appended in lockstep; a trailing None call may follow but
    # produces no event, so sender.calls[i] is valid for every recorded event).
    for i, ev in enumerate(events):
        emitted = ev["data"].get("emitted_action")
        assert emitted is not None, f"record {i} missing emitted_action"
        assert emitted["name"] == sender.calls[i][0].name, (
            f"record {i}: emitted_action.name={emitted['name']} "
            f"!= sent {sender.calls[i][0].name}"
        )

    # The fix's whole point: emitted_action reflects the REAL strategic action
    # even though the server frame's action_input mock-defaults to RESET=0.
    strategic = [
        ev
        for ev in events
        if ev["data"]["decision_provenance"].get("decided_by")
        == DECIDED_BY_BT_EXECUTOR
    ]
    assert strategic, "no strategic records to check"
    assert any(
        ev["data"]["emitted_action"]["name"] != "RESET" for ev in strategic
    ), "no strategic record captured a non-RESET emitted action"
    # while action_input stayed at the mock default (RESET=0).
    assert all(ev["data"]["action_input"]["id"] == 0 for ev in events), (
        "mock action_input should default to id=0 (the g-315-295 artifact)"
    )

    # ACTION6 coordinates flow through to emitted_action.
    a6 = [
        ev for ev in events if ev["data"]["emitted_action"]["name"] == "ACTION6"
    ]
    assert a6, "ACTION6 never emitted in this cycle"
    assert a6[0]["data"]["emitted_action"]["x"] == 7
    assert a6[0]["data"]["emitted_action"]["y"] == 11


# ---------- g-376-203: the same moves from an ayoTaskKey tree, on the recorded frames ---------- #

RECORDING = Path(__file__).resolve().parents[1] / "fixtures" / "ls20-synthetic.recording.jsonl"
MOVES = ["ACTION1", "ACTION2", "ACTION3", "ACTION4"]


def _recorded_frames() -> list[FrameData]:
    """The frames of the tracked recording (a cursor walking right across a bordered 64 x 64 board), in order."""
    frames: list[FrameData] = []
    for line in RECORDING.read_text(encoding="utf-8").splitlines():
        data = json.loads(line)["data"]
        if "frame" not in data:
            continue  # the session-open preamble
        frames.append(
            FrameData(
                game_id="ls20-synthetic",
                frame=data["frame"],
                state=GameState.NOT_FINISHED,
                score=data["score"],
                guid="recorded",
                available_actions=[GameAction.from_id(i) for i in data["available_actions"]],
            )
        )
    return frames


def _tree(task_field: str) -> dict:
    """The Env Server's exploration tree over the recording's four legal moves, leaves keyed by task_field."""
    return {
        "nodeType": "Selector",
        "name": "ArcExploration",
        "nodeId": "arc_1",
        "envBTExecKey": "arc_1",  # a served tree carries the key the server issued for it
        "nodes": [
            {
                "nodeType": "Task",
                "name": f"Task ({move})",
                "nodeId": f"t_{move}",
                task_field: move,
                "nodeParams": {},
            }
            for move in MOVES
        ],
    }


def _play(streaming_client: Any, frames: list[FrameData]) -> list[tuple[str, int | None, int | None]]:
    """Drive run_game_loop over the recorded frames (ending in a WIN); the moves the game was sent."""
    sender = _ScriptedActionSender([*frames, frames[-1].model_copy(update={"state": GameState.WIN})])
    run_game_loop(
        streaming_client=streaming_client,
        action_sender=sender,
        initial_frame=_initial_not_played(),
        recorder=None,
        max_actions=50,
        game_id="ls20-synthetic",
        log=logging.getLogger("test"),
    )
    return [(action.name, x, y) for action, _guid, x, y in sender.calls]


def test_ayo_task_key_tree_plays_the_moves_the_arc_action_tree_played_on_the_recorded_frames() -> None:
    frames = _recorded_frames()
    assert len(frames) == 6, "the tracked recording changed: re-derive this test's expectations"

    def moves(task_field: str) -> list[tuple[str, int | None, int | None]]:
        adapter = BehaviorTreeStreamingAdapter(
            _tree(task_field), ayo_server_key="card-g376203", arc_game_id="ls20-synthetic"
        )
        return _play(adapter, frames)

    modern, legacy = moves("ayoTaskKey"), moves("arcAction")

    assert modern == legacy
    # RESET to open, then the tree's leaves in walk order, one per recorded frame.
    assert modern == [("RESET", None, None)] + [(MOVES[i % 4], None, None) for i in range(6)]


def _cursor_cell(frame: FrameData) -> int:
    """Where the cursor (colour 4 in the recording) is, as a flat cell index: the frame-derived input to the choice."""
    return [cell for layer in frame.frame for row in layer for cell in row].index(4)


@pytest.mark.parametrize("task_field", ["ayoTaskKey", "arcAction"])
def test_served_tree_run_plays_the_moves_a_plain_run_plays_and_reports_each_one(
    mock_ayoai_server: Any, task_field: str
) -> None:
    """The server picks the leaf from the frame (its grid-hash baseline does; here: the cursor cell) and serves the tree with it.

    A run through ServedTreeStreamingAdapter and a run without it send the game the same moves, and the
    adapter's report (on the closing DELETE) names each leaf it played: Running then Success.
    """
    frames = _recorded_frames()
    chosen = [MOVES[_cursor_cell(frame) % len(MOVES)] for frame in frames]
    assert len(set(chosen)) > 1, "the recorded frames must make the server vary its choice"

    def run(wrap: bool) -> tuple[list[tuple[str, int | None, int | None]], list[Any]]:
        mock_ayoai_server.received_payloads.clear()
        mock_ayoai_server.add_response({"status": "success"})  # the ADD
        for move in chosen:
            mock_ayoai_server.add_response(
                {"status": "success", "data": {"decision": {"action": move, "reasoning": _tree(task_field)}}}
            )
        client: Any = AyoaiStreamingClient(
            streaming_url=mock_ayoai_server.streaming_url,
            ayo_server_key="card-g376203",
            arc_game_id="ls20-synthetic",
            api_key="",
            retry_sleep=lambda _s: None,
        )
        if wrap:
            client = ServedTreeStreamingAdapter(client)
        try:
            moves = _play(client, frames)
        finally:
            client.close()
        return moves, list(mock_ayoai_server.received_payloads)

    plain_moves, plain_payloads = run(wrap=False)
    served_moves, served_payloads = run(wrap=True)

    assert served_moves == plain_moves == [("RESET", None, None)] + [(m, None, None) for m in chosen]

    # Plain: no report anywhere. Served: only the DELETE carries one, and it names every leaf played.
    assert not any("envBTUpdates" in p for p in plain_payloads)
    reported = [p for p in served_payloads if "envBTUpdates" in p]
    assert len(reported) == 1 and reported[0]["operations"][0]["op"] == "DELETE"
    (update,) = reported[0]["envBTUpdates"]
    assert update["envBTExecKey"] == "arc_1"
    events = [(e["nodeId"], e["nodeOutcome"]) for e in update["envBTEvents"]]
    assert events == [(f"t_{m}", outcome) for m in chosen for outcome in ("Running", "Success")]
