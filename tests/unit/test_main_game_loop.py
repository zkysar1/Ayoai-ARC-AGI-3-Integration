"""Tests for run_game_loop() lifecycle wire-in (g-315-22).

The §3.4 ADD/UPDATE/DELETE lifecycle is a wire-contract correctness
constraint: ADD must precede the first UPDATE so AyoAI registers the
grid-env unit; DELETE must fire at game-end so the unit doesn't linger
stale forever. main.py wired UPDATE per tick (g-315-15) but missed ADD
and DELETE until this goal extracted the loop body and added them.

These tests pin the wire-in shape:

  - send_add fires exactly once, on the first non-NOT_PLAYED frame
  - send_add does NOT fire if no real frame is ever returned
  - send_delete fires exactly once, in the finally-block
  - send_delete fires on normal end (WIN), exception path, KeyboardInterrupt,
    and choose_action failure
  - send_delete is skipped when no ADD was sent (never DELETE an unregistered unit)
  - UPDATE per tick still routes through choose_action

The tests use MagicMock for the streaming client so we never touch the
real wire — the assertions are on the call counts and call arguments,
which is exactly what main.py's wire-in correctness depends on.
"""

from __future__ import annotations

import weakref
from unittest.mock import MagicMock

import pytest

from ayoai_streaming_client import AyoaiDecision, AyoaiStreamingError
from main import run_game_loop
from structs import FrameData, GameAction, GameState

# ---------- Fixtures and helpers ---------- #


def _real_frame(state: GameState = GameState.NOT_FINISHED, score: int = 0,
                guid: str = "abc-123") -> FrameData:
    """Build a non-NOT_PLAYED frame (i.e. one the wire should ADD for)."""
    return FrameData(
        game_id="ls20-test",
        state=state,
        score=score,
        guid=guid,
        available_actions=[GameAction.ACTION1, GameAction.ACTION2],
    )


def _decision(action: GameAction = GameAction.ACTION1) -> AyoaiDecision:
    """Build a simple AyoaiDecision returned from a mocked choose_action."""
    return AyoaiDecision(
        action=action,
        x=None,
        y=None,
        reasoning=None,
        provenance={"decided_by": "ayoai-v1", "tick": 0},
    )


@pytest.fixture
def mock_client():
    """Streaming client with send_add / send_delete / choose_action / close mocked."""
    client = MagicMock()
    # choose_action default: ACTION1 with ayoai-v1 provenance.
    client.choose_action.return_value = _decision(GameAction.ACTION1)
    return client


# ---------- send_add lifecycle ---------- #


def test_send_add_called_once_at_first_real_frame(mock_client):
    """First real frame triggers ADD; subsequent frames don't re-ADD."""
    # action_sender returns 3 real frames then a WIN frame.
    frames_to_return = [
        _real_frame(state=GameState.NOT_FINISHED, score=0, guid="g-0"),
        _real_frame(state=GameState.NOT_FINISHED, score=2, guid="g-1"),
        _real_frame(state=GameState.NOT_FINISHED, score=4, guid="g-2"),
        _real_frame(state=GameState.WIN, score=6, guid="g-3"),
    ]
    sender = MagicMock(side_effect=frames_to_return)

    action_counter, _, _ = run_game_loop(
        mock_client, sender, FrameData(score=0), max_actions=10,
    )

    # send_add called exactly once
    assert mock_client.send_add.call_count == 1
    # ...with the first real frame (the one after the initial NOT_PLAYED resolves)
    added_frame = mock_client.send_add.call_args[0][0]
    assert added_frame.state == GameState.NOT_FINISHED
    assert added_frame.guid == "g-0"
    # choose_action fired per tick for each non-terminal frame
    assert mock_client.choose_action.call_count >= 3


def test_send_add_skipped_when_no_real_frame_ever_seen(mock_client):
    """If action_sender returns None on the first call, ADD never fires."""
    # Initial frame is NOT_PLAYED → choose_action short-circuits client-side
    # to RESET (no streaming call). action_sender returns None → loop breaks.
    sender = MagicMock(return_value=None)
    # Patch choose_action to return RESET for NOT_PLAYED (matches client behavior)
    mock_client.choose_action.return_value = AyoaiDecision(
        action=GameAction.RESET, x=None, y=None, reasoning=None,
        provenance={"decided_by": "client"},
    )

    run_game_loop(mock_client, sender, FrameData(score=0), max_actions=5)

    # send_add never fired: the loop never saw a non-NOT_PLAYED frame
    assert mock_client.send_add.call_count == 0


def test_send_add_skipped_when_initial_state_already_won(mock_client):
    """If initial_frame is already in a terminal state, ADD never fires."""
    sender = MagicMock(return_value=None)

    # WIN frame as initial — loop breaks immediately on game-end check.
    run_game_loop(
        mock_client, sender, _real_frame(state=GameState.WIN),
        max_actions=5,
    )

    assert mock_client.send_add.call_count == 0
    assert mock_client.choose_action.call_count == 0
    # No ADD ever sent → no DELETE either (invariant tested separately).


# ---------- send_delete lifecycle ---------- #


def test_send_delete_called_once_after_normal_win_end(mock_client):
    """Normal game end (WIN state reached) fires DELETE once."""
    frames_to_return = [
        _real_frame(state=GameState.NOT_FINISHED, score=0, guid="g-0"),
        _real_frame(state=GameState.WIN, score=10, guid="g-1"),
    ]
    sender = MagicMock(side_effect=frames_to_return)

    run_game_loop(mock_client, sender, FrameData(score=0), max_actions=5)

    assert mock_client.send_add.call_count == 1
    assert mock_client.send_delete.call_count == 1


def test_send_delete_called_on_keyboard_interrupt(mock_client):
    """KeyboardInterrupt during the game loop still fires DELETE."""
    # First call returns a real frame (triggers ADD); second call raises Ctrl-C.
    frames_to_return = [
        _real_frame(state=GameState.NOT_FINISHED, score=0, guid="g-0"),
    ]
    call_count = {"n": 0}

    def sender_fn(action, guid, x, y):
        call_count["n"] += 1
        if call_count["n"] == 1:
            return frames_to_return[0]
        raise KeyboardInterrupt()

    run_game_loop(mock_client, sender_fn, FrameData(score=0), max_actions=5)

    assert mock_client.send_add.call_count == 1
    # DELETE STILL fires through the finally-block
    assert mock_client.send_delete.call_count == 1


def test_send_delete_called_after_choose_action_failure(mock_client):
    """choose_action raising AyoaiStreamingError breaks the loop AND fires DELETE."""
    frames_to_return = [
        _real_frame(state=GameState.NOT_FINISHED, score=0, guid="g-0"),
    ]
    sender = MagicMock(side_effect=frames_to_return)
    # First choose_action succeeds; ADD fires; loop continues; second
    # choose_action raises. add_sent==True, so DELETE must fire.
    mock_client.choose_action.side_effect = [
        _decision(GameAction.ACTION1),
        AyoaiStreamingError("simulated downstream failure"),
    ]

    run_game_loop(mock_client, sender, FrameData(score=0), max_actions=5)

    assert mock_client.send_add.call_count == 1
    # DELETE fires from the finally-block even though the loop broke on error
    assert mock_client.send_delete.call_count == 1


def test_send_delete_skipped_when_no_add_was_sent(mock_client):
    """Never DELETE a unit that was never ADDed."""
    sender = MagicMock(return_value=None)
    mock_client.choose_action.return_value = AyoaiDecision(
        action=GameAction.RESET, x=None, y=None, reasoning=None,
        provenance={"decided_by": "client"},
    )

    run_game_loop(mock_client, sender, FrameData(score=0), max_actions=3)

    assert mock_client.send_add.call_count == 0
    # The invariant: no ADD ⇒ no DELETE
    assert mock_client.send_delete.call_count == 0


def test_send_delete_non_fatal_on_failure(mock_client):
    """send_delete raising at game-end does NOT propagate the exception."""
    frames_to_return = [
        _real_frame(state=GameState.NOT_FINISHED, score=0, guid="g-0"),
        _real_frame(state=GameState.WIN, score=10, guid="g-1"),
    ]
    sender = MagicMock(side_effect=frames_to_return)
    # send_add succeeds; send_delete raises — must NOT propagate.
    mock_client.send_delete.side_effect = AyoaiStreamingError("delete failed")

    # Must not raise — the finally-block swallows DELETE failures.
    action_counter, _, _ = run_game_loop(
        mock_client, sender, FrameData(score=0), max_actions=5,
    )

    assert action_counter == 2  # Both real frames counted
    assert mock_client.send_delete.call_count == 1  # We tried


# ---------- UPDATE per tick ---------- #


def test_update_fires_per_tick_through_choose_action(mock_client):
    """Each non-terminal frame triggers a choose_action call (UPDATE op)."""
    frames_to_return = [
        _real_frame(state=GameState.NOT_FINISHED, score=0, guid="g-0"),
        _real_frame(state=GameState.NOT_FINISHED, score=2, guid="g-1"),
        _real_frame(state=GameState.NOT_FINISHED, score=4, guid="g-2"),
        _real_frame(state=GameState.WIN, score=4, guid="g-3"),
    ]
    sender = MagicMock(side_effect=frames_to_return)

    run_game_loop(mock_client, sender, FrameData(score=0), max_actions=10)

    # 4 frames seen in the loop: the initial NOT_PLAYED + the 3 NOT_FINISHED.
    # choose_action fires on each non-terminal: NOT_PLAYED, NOT_FINISHED ×3 = 4.
    # (the WIN frame ends the game before choose_action.)
    assert mock_client.choose_action.call_count == 4


def test_each_move_carries_the_guid_of_the_frame_it_answers(mock_client):
    """Every action but RESET has to echo the guid of the newest frame (CLAUDE.md, Constraints)."""
    frames_to_return = [_real_frame(guid="g-0"), _real_frame(guid="g-1"), _real_frame(guid="g-2")]
    sender = MagicMock(side_effect=[*frames_to_return, _real_frame(state=GameState.WIN, guid="g-3")])

    run_game_loop(mock_client, sender, FrameData(score=0), max_actions=10)

    assert [call.args[1] for call in sender.call_args_list] == [None, "g-0", "g-1", "g-2"]


# ---------- GAME_OVER is not the end of the game (g-376-05) ---------- #


def _contract_decision(frame: FrameData) -> AyoaiDecision:
    """Every decision client answers NOT_PLAYED / GAME_OVER with a client-side RESET."""
    if frame.state in (GameState.NOT_PLAYED, GameState.GAME_OVER):
        return AyoaiDecision(
            action=GameAction.RESET, x=None, y=None, reasoning=None,
            provenance={"decided_by": "client"},
        )
    return _decision(GameAction.ACTION1)


def test_game_over_is_answered_with_reset_and_play_continues(mock_client):
    """A lost attempt restarts the level; the loop plays on until the WIN."""
    mock_client.choose_action.side_effect = _contract_decision
    sender = MagicMock(side_effect=[
        _real_frame(state=GameState.NOT_FINISHED, guid="g-0"),
        _real_frame(state=GameState.GAME_OVER, guid="g-1"),
        _real_frame(state=GameState.NOT_FINISHED, guid="g-2"),
        _real_frame(state=GameState.WIN, score=1, guid="g-3"),
    ])

    actions, _, _ = run_game_loop(mock_client, sender, FrameData(score=0), max_actions=10)

    sent = [c.args[0] for c in sender.call_args_list]
    assert sent == [GameAction.RESET, GameAction.ACTION1, GameAction.RESET, GameAction.ACTION1]
    # A RESET needs no guid. The move after it carries the one that the RESET brought.
    assert [c.args[1] for c in sender.call_args_list if c.args[0] != GameAction.RESET] == ["g-0", "g-2"]
    assert actions == 4
    mock_client.send_delete.assert_called_once()


def test_the_default_budget_is_the_shared_one():
    """No stray cap: a default run gets action_budget.DEFAULT_ACTION_BUDGET, not 80."""
    import inspect

    from action_budget import DEFAULT_ACTION_BUDGET

    default = inspect.signature(run_game_loop).parameters["max_actions"].default
    assert default == DEFAULT_ACTION_BUDGET == 2000


# ---------- how a loop ends is its exit code (g-376-254) ---------- #

# Literals, not imports: an import would pass for ANY value, including a
# regression back to 0 (the blindness tests/unit/test_main_exit_codes.py names).
_EXIT_OK = 0
_EXIT_CRASHED = 1
_EXIT_ARC_UPSTREAM = 2
_EXIT_PLAY_ABORTED = 6
_EXIT_INTERRUPTED = 130


def test_a_failed_streaming_decision_ends_the_loop_with_the_abort_code(mock_client):
    """The HTTP 502 case: one move answered, then choose_action raises."""
    sender = MagicMock(side_effect=[_real_frame(state=GameState.NOT_FINISHED, guid="g-0")])
    mock_client.choose_action.side_effect = [
        _decision(GameAction.ACTION1),
        AyoaiStreamingError("streaming server returned HTTP 502"),
    ]

    actions, _, exit_code = run_game_loop(
        mock_client, sender, FrameData(score=0), max_actions=5,
    )

    assert (actions, exit_code) == (1, _EXIT_PLAY_ABORTED)
    mock_client.send_delete.assert_called_once()  # the unit was ADDed, so it is DELETEd


def test_a_failed_send_add_ends_the_loop_with_the_abort_code(mock_client):
    """send_add is the first streaming call of a run; its failure aborts too."""
    sender = MagicMock(side_effect=[_real_frame(state=GameState.NOT_FINISHED, guid="g-0")])
    mock_client.send_add.side_effect = AyoaiStreamingError("streaming server returned HTTP 502")

    actions, _, exit_code = run_game_loop(
        mock_client, sender, FrameData(score=0), max_actions=5,
    )

    assert (actions, exit_code) == (1, _EXIT_PLAY_ABORTED)
    mock_client.send_delete.assert_not_called()  # no ADD went out, so nothing to DELETE


def test_a_win_ends_the_loop_with_exit_ok(mock_client):
    """Control: the abort code must not fire on a clean end."""
    sender = MagicMock(side_effect=[
        _real_frame(state=GameState.NOT_FINISHED, guid="g-0"),
        _real_frame(state=GameState.WIN, score=1, guid="g-1"),
    ])

    actions, _, exit_code = run_game_loop(
        mock_client, sender, FrameData(score=0), max_actions=10,
    )

    assert (actions, exit_code) == (2, _EXIT_OK)


def test_an_exhausted_budget_ends_the_loop_with_exit_ok(mock_client):
    """Control: running out of actions is the budget doing its job, not an abort."""
    sender = MagicMock(return_value=_real_frame(state=GameState.NOT_FINISHED, guid="g-0"))

    actions, _, exit_code = run_game_loop(
        mock_client, sender, FrameData(score=0), max_actions=3,
    )

    assert (actions, exit_code) == (4, _EXIT_OK)  # the cap is checked before each tick, so 4 are sent


# ---------- the loop's other early ends carry a code too (g-376-337) ---------- #


@pytest.mark.parametrize(
    ("answered", "actions_played"),
    [
        ([], 0),
        ([_real_frame(state=GameState.NOT_FINISHED, guid="g-0")], 1),
    ],
    ids=["on-the-first-move", "mid-play"],
)
def test_a_move_the_arc_api_answers_with_no_frame_ends_the_loop_with_the_upstream_code(
    mock_client, answered, actions_played,
):
    """"Failed to get frame, stopping": action_sender returned None, so the move got no frame back."""
    sender = MagicMock(side_effect=[*answered, None])

    actions, _, exit_code = run_game_loop(
        mock_client, sender, FrameData(score=0), max_actions=5,
    )

    assert (actions, exit_code) == (actions_played, _EXIT_ARC_UPSTREAM)
    assert mock_client.send_delete.call_count == (1 if answered else 0)  # only an ADDed unit is DELETEd


def test_an_unexpected_exception_ends_the_loop_with_the_crash_code(mock_client):
    """"Game loop failed with error": absorbed so the run can wind down, but still reported."""
    sender = MagicMock(side_effect=[
        _real_frame(state=GameState.NOT_FINISHED, guid="g-0"),
        RuntimeError("the action sender broke"),
    ])

    actions, _, exit_code = run_game_loop(
        mock_client, sender, FrameData(score=0), max_actions=5,
    )

    assert (actions, exit_code) == (1, _EXIT_CRASHED)
    mock_client.send_delete.assert_called_once()  # the wind-down still ran


def test_ctrl_c_ends_the_loop_with_the_interrupted_code(mock_client):
    """"Game loop interrupted by user": a run stopped by hand reached neither a WIN nor its budget."""
    sender = MagicMock(side_effect=[
        _real_frame(state=GameState.NOT_FINISHED, guid="g-0"),
        KeyboardInterrupt(),
    ])

    actions, _, exit_code = run_game_loop(
        mock_client, sender, FrameData(score=0), max_actions=5,
    )

    assert (actions, exit_code) == (1, _EXIT_INTERRUPTED)
    mock_client.send_delete.assert_called_once()


# ---------- memory ---------- #


def test_only_the_current_frame_is_kept():
    """A 2,000-move game must not hold 2,000 frames: the loop plays from the last one only."""

    class Client:  # a MagicMock would itself keep every frame it was called with
        def send_add(self, frame: FrameData) -> None: ...

        def send_delete(self) -> None: ...

        def choose_action(self, frame: FrameData) -> AyoaiDecision:
            return _decision()

    answered: list[weakref.ref[FrameData]] = []
    alive: list[int] = []

    def sender(*_move: object) -> FrameData:
        alive.append(sum(frame() is not None for frame in answered))
        frame = _real_frame()
        answered.append(weakref.ref(frame))
        return frame

    actions, _, _ = run_game_loop(Client(), sender, FrameData(score=0), max_actions=20)
    assert actions == 21
    assert max(alive) == 1
