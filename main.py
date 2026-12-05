# ruff: noqa: E402
from dotenv import load_dotenv

load_dotenv(dotenv_path=".env.example")
load_dotenv(dotenv_path=".env", override=True)

import argparse
import importlib.util
import json
import logging
import os
import random
import re
import shutil
import sys
import time
import uuid
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

import requests
from pydantic import ValidationError

from action_budget import DEFAULT_ACTION_BUDGET
from ayoai_client import (
    STARTUP_UNITS_LANES,
    AyoaiSessionError,
    AyoaiSessionInfo,
    open_ayoai_session,
    resolve_api_key,
    resolve_lane,
    stop_ayoai_server,
    unit_wire_flags,
)
from ayoai_streaming_client import (
    AyoaiStreamingClient,
    AyoaiStreamingDnsError,
    AyoaiStreamingError,
    StreamingDecisionClient,
)
from house_rules import heldout_ids, heldout_refusal
from random_streaming_adapter import RandomStreamingAdapter
from recorder import Recorder, get_recordings_dir
from solver_v0.streaming_adapter import SolverV0StreamingAdapter
from solver_v2.bt_streaming_adapter import ServedTreeStreamingAdapter
from solver_v2.refiner import (
    RefinerSeedProvider,
    SkillLibrary,
    default_library_path,
)
from solver_v2.seed_provider import (
    BitNetSeedProvider,
    DeterministicOracleSeedProvider,
    SeedProvider,
)
from solver_v2.streaming_adapter import SolverV2StreamingAdapter
from spec_units import (
    CURSOR_AYO_KEY,
    CURSOR_AYO_KEY_ENV,
    ENV_GRAVITY,
    blank_board,
    build_startup_units,
    resolve_cursor_key,
    scope_of,
    split_batches,
)
from structs import FrameData, GameAction, GameState

if TYPE_CHECKING:
    # Imported where it is built (--use-port-client), so other runs never load
    # the kit and the port.
    from port_streaming_client import PortStreamingClient

logger = logging.getLogger()

SCHEME = os.environ.get("SCHEME", "http")
HOST = os.environ.get("HOST", "localhost")
PORT = os.environ.get("PORT", 8001)

# Hide standard ports in URL
if (SCHEME == "http" and str(PORT) == "80") or (
    SCHEME == "https" and str(PORT) == "443"
):
    ROOT_URL = f"{SCHEME}://{HOST}"
else:
    ROOT_URL = f"{SCHEME}://{HOST}:{PORT}"
HEADERS = {
    "X-API-Key": os.getenv("ARC_API_KEY", ""),
    "Accept": "application/json",
}

# ── Process exit codes (g-315-512) ────────────────────────────────────────────
# Every abort path in main() used to `return` from a `-> None` function that
# __main__ called bare, so a run that never played a single tick exited 0 and
# was indistinguishable from a clean run. That masked three real failures on
# 2026-07-28. Backgrounded runs have no human reading the log, and the exit code
# IS the completion signal there, so "check for the OPEN FAILED line instead"
# was never a sufficient workaround.
#
# ALL abort paths before the first tick are wired, not just the two that
# motivated the goal. A PARTIALLY truthful exit code is worse than a uniformly
# untruthful one: a caller that learns to trust it would be silently misled by
# whichever paths were left behind.
#
# Inside the play loop (g-376-254) the two AyoAI streaming aborts, a failed
# send_add and a failed streaming decision, return EXIT_PLAY_ABORTED. It is its
# own code and not EXIT_AYOAI_STREAMING, because 4 means the run never reached
# its first tick (the DNS warm-up in _play) and 6 means it played and then lost
# the server; a caller reading either number must be able to tell which without
# opening the log. A run that aborts still closes its scorecard before _play
# returns the code.
#
# The loop's other three early ends have a code too (g-376-337), so a run that
# stopped short is never reported as one that finished:
#   - a failed frame fetch ("Failed to get frame, stopping": a move got no frame
#     back) returns EXIT_ARC_UPSTREAM. send_action returns None for an error reply
#     from the ARC API, a reply it cannot parse, a failed request and an ACTION6
#     the decision gave no x/y for, and the error line it logged just before says
#     which. 2 is shared (g-376-337): with the ARC failures before the first tick
#     (in _play: the game list request, the game check, the scorecard open and its
#     reply) and with argparse, which exits 2 on a usage error. The log tells them
#     apart.
#   - an unexpected exception ("Game loop failed with error") returns
#     EXIT_CRASHED. The loop still winds the run down in order (DELETE, scorecard
#     close) and then reports the crash.
#   - Ctrl-C ("Game loop interrupted by user") returns EXIT_INTERRUPTED. 130 is
#     128 plus SIGINT: what a shell reports for a command Ctrl-C stopped, and
#     what Python itself exits with when Ctrl-C is not caught.
# The loop returns EXIT_OK on two ends only, a WIN and an action budget used up,
# so an exit code of 0 does mean the loop ran to one of them. run_episodes stops
# at the first end that is not EXIT_OK; before g-376-337 a Ctrl-C ended one
# episode of an --episodes N run and the next one began.
#
# 1 is EXIT_CRASHED and nothing else. It is the number Python exits with on an
# uncaught traceback, so a caller reads one "crashed" whether or not the loop
# caught the exception; every failure the client diagnosed takes 2 or more.
EXIT_OK = 0
EXIT_CRASHED = 1             # an unexpected exception ended the play loop (traceback in the log)
EXIT_ARC_UPSTREAM = 2        # ARC-AGI-3 side: connect / game list / scorecard / a move that got no frame
EXIT_AYOAI_SESSION_OPEN = 3  # AyoAI Collect cold-start or readiness poll failed
EXIT_AYOAI_STREAMING = 4     # AyoAI session opened but streaming setup failed
EXIT_HELDOUT_REFUSED = 5     # sealed held-out exam game without --exam (house rule 4)
EXIT_PLAY_ABORTED = 6        # play began, then the AyoAI streaming leg failed (send_add / decision)
EXIT_INTERRUPTED = 130       # Ctrl-C stopped the play loop (128 + SIGINT)


def choose_random_action(frame: FrameData) -> GameAction:
    """
    Random action picker — retained ONLY as a diagnostic baseline.

    NO LONGER CALLED by the main game loop. As of g-315-15 the loop uses
    `AyoaiStreamingClient.choose_action()` and the framework-routed
    constraint (echo/self.md) forbids falling back to random on protocol
    error. Kept here for ad-hoc baseline-vs-AyoAI score comparisons (run
    via a one-off script, not the main loop).
    """
    # Reset if game not started or game over
    if frame.state in [GameState.NOT_PLAYED, GameState.GAME_OVER]:
        return GameAction.RESET

    # Pick random action from available (exclude RESET)
    actions = [a for a in GameAction if a != GameAction.RESET]
    return random.choice(actions)


def send_action(
    session: requests.Session,
    game_id: str,
    card_id: str,
    action: GameAction,
    guid: str | None = None,
    x: int | None = None,
    y: int | None = None,
) -> FrameData | None:
    """Send an action to the API and get the new frame state.

    For ACTION6, `x`/`y` MUST be provided by the AyoAI decision
    (`AyoaiDecision.x`, `AyoaiDecision.y`). The legacy random fallback
    is gone — per echo/self.md "Zero random fallbacks" verification
    (g-315-04 outcome 3), an ACTION6 without coordinates is a hard error.
    """
    try:
        # Prepare action data
        json_data: dict[str, Any] = {"game_id": game_id, "card_id": card_id}

        # Add guid for all actions except RESET
        if guid is not None and action != GameAction.RESET:
            json_data["guid"] = guid

        # ACTION6 requires AyoAI-supplied x,y — no random fallback.
        if action == GameAction.ACTION6:
            if x is None or y is None:
                logger.error(
                    "ACTION6 missing x/y from AyoAI decision — refusing to "
                    "fall back to random (framework-routed constraint)."
                )
                return None
            json_data["x"] = x
            json_data["y"] = y

        r = session.post(
            f"{ROOT_URL}/api/cmd/{action.name}",
            json=json_data,
            timeout=10,
        )

        if r.status_code == 200:
            try:
                return FrameData(**r.json())
            except (ValidationError, ValueError) as e:
                logger.error(f"Failed to parse frame data: {e}")
                return None
        else:
            logger.error(f"Action failed: {r.status_code} - {r.text[:200]}")
            return None

    except requests.exceptions.RequestException as e:
        logger.error(f"Request failed: {e}")
        return None


def log_scorecard(label: str, data: Any) -> None:
    """Log an official scorecard payload as the API returned it, minus any API key.

    The API serves a scorecard only while it is open: once closed,
    GET /api/scorecard/{card_id} answers 404 "not found" (g-376-06), so these log
    lines are the run's only copy of the official record. The key is dropped the
    way arc_agi's own close drops it: no credential goes into a log (guard-4525).
    """
    if isinstance(data, dict):
        data = {k: v for k, v in data.items() if k != "api_key"}
    logger.info(f"--- {label} ---")
    logger.info(json.dumps(data, indent=2))


def read_scorecard_then_close(session: requests.Session, card_id: str) -> requests.Response:
    """Log the official scorecard, then close the card; return the close response.

    The read comes first because the card is still open: after the close the API
    answers 404 for this card_id (g-376-06). A failed read (an exception, a
    non-200 answer, or a body that is not JSON) must never stop the close;
    tests/unit/test_scorecard_log.py pins that (g-376-31).
    """
    try:
        r = session.get(f"{ROOT_URL}/api/scorecard/{card_id}", timeout=10)
        if r.status_code == 200:
            log_scorecard("OFFICIAL SCORECARD (read before close)", r.json())
        else:
            logger.error(f"Failed to read scorecard: {r.status_code} - {r.text[:200]}")
    except (requests.exceptions.RequestException, ValueError) as e:
        logger.error(f"Failed to read scorecard before close: {e}")

    logger.info("Closing scorecard...")
    return session.post(
        f"{ROOT_URL}/api/scorecard/close",
        json={"card_id": card_id},
        timeout=10,
    )


def run_game_loop(
    streaming_client: StreamingDecisionClient,
    action_sender: Callable[
        [GameAction, str | None, int | None, int | None], FrameData | None
    ],
    initial_frame: FrameData,
    *,
    recorder: Recorder | None = None,
    max_actions: int = DEFAULT_ACTION_BUDGET,
    game_id: str | None = None,
    log: logging.Logger | None = None,
) -> tuple[int, float, int]:
    """Drive a full game through AyoAI streaming with the §3.4 ADD/UPDATE/DELETE lifecycle.

    Extracted from main() in g-315-22 so the lifecycle wire-in is testable.
    Per integration-design.md §3.4 + arc-agi-3 tree node:

      - ADD fires once when the first non-NOT_PLAYED frame is seen — i.e.
        AFTER the initial client-side RESET resolves and returns a real
        ARC frame. ADD must precede the first UPDATE so AyoAI knows the
        grid-env unit exists.
      - UPDATE fires per tick via streaming_client.choose_action().
      - DELETE fires once in the finally-block, ONLY if ADD was sent.
        Covers KeyboardInterrupt, normal game-end (WIN), action-budget
        exhaustion, choose_action / action_sender failures,
        and unexpected exceptions.

    Args:
        streaming_client: the AyoAI streaming decision client.
        action_sender: callable (action, guid, x, y) -> FrameData | None.
            Wraps the ARC API send_action — passed in so the loop is
            testable without a live requests.Session.
        initial_frame: the starting frame (typically FrameData(levels_completed=0)
            with state=NOT_PLAYED).
        recorder: optional Recorder for per-tick JSONL recording.
        max_actions: the game's action budget, RESETs included (default
            action_budget.DEFAULT_ACTION_BUDGET).
        game_id: optional game identifier for log line context.
        log: optional logger; defaults to the module logger.

    Returns:
        (action_counter, elapsed_seconds, exit_code). The first two are used
        by the caller for final-stats logging. exit_code is EXIT_OK when the
        loop ended on a WIN or ran out of its action budget, and otherwise the
        code of the end: EXIT_PLAY_ABORTED (a failed send_add or a failed
        streaming decision), EXIT_ARC_UPSTREAM (a move that got no frame
        back), EXIT_CRASHED (an unexpected exception) or
        EXIT_INTERRUPTED (Ctrl-C). The EXIT_* block at the top of this file
        says why each end has the number it has.
    """
    log = log or logger
    frames = [initial_frame]
    action_counter = 0
    add_sent = False
    exit_code = EXIT_OK
    timer = time.time()
    game_label = game_id or "game"

    try:
        while action_counter <= max_actions:
            current_frame = frames[-1]

            # Game-end check. Only a WIN ends the game. A GAME_OVER ends one
            # attempt at a level: every decision client answers it with a
            # client-side RESET, and play goes on as it would for a human (g-376-05).
            if current_frame.state == GameState.WIN:
                log.info(f"Game ended with state: {current_frame.state}")
                break

            # ADD wire-in (g-315-22): send ADD once for the first real frame.
            # initial_frame has state=NOT_PLAYED. After the first
            # action_sender(RESET) returns a real ARC frame, state becomes
            # NOT_FINISHED (or WIN, handled above). ADD must
            # precede the first UPDATE so AyoAI registers the grid-env unit.
            if not add_sent and current_frame.state != GameState.NOT_PLAYED:
                try:
                    streaming_client.send_add(current_frame)
                    add_sent = True
                    log.info("AyoAI send_add completed — grid-env unit registered")
                except AyoaiStreamingError as e:
                    log.error(f"AyoAI send_add FAILED — aborting play: {e}")
                    exit_code = EXIT_PLAY_ABORTED
                    break

            # UPDATE per tick. RESET is decided client-side (game-control);
            # everything else routes through AyoAI. Protocol errors abort
            # the play per echo/self.md.
            try:
                decision = streaming_client.choose_action(current_frame)
            except AyoaiStreamingError as e:
                log.error(
                    f"AyoAI streaming decision FAILED — aborting play: {e}"
                )
                exit_code = EXIT_PLAY_ABORTED
                break
            action = decision.action

            # Send action to API. x,y are AyoAI-supplied for ACTION6
            # (None for other actions; send_action ignores them).
            new_frame = action_sender(
                action, current_frame.guid, decision.x, decision.y,
            )

            if new_frame:
                # The game answered the move. A client that reports each move's outcome settles it as run
                # only now: a move no frame comes back for must not read as Success at game end.
                move_answered = getattr(streaming_client, "move_answered", None)
                if move_answered is not None:
                    move_answered(new_frame)
                frames.append(new_frame)
                action_counter += 1
                elapsed = time.time() - timer
                fps = action_counter / elapsed if elapsed > 0 else 0
                log.info(
                    f"{game_label} - {action.name}: count {action_counter}, "
                    f"score {new_frame.levels_completed}, decided_by="
                    f"{decision.provenance.get('decided_by', '?')}, "
                    f"avg fps {fps:.2f}"
                )
                # Record with provenance so every recorded action carries
                # decided_by ∈ {ayoai-v1, client} — g-315-04 outcome 1.
                if recorder:
                    record = new_frame.model_dump(mode='json')
                    record["decision_provenance"] = decision.provenance
                    # Persist the action WE emitted this tick (g-315-297).
                    # record["action_input"] above is the SERVER frame's field
                    # (mock-defaults to RESET=0; on live only reflects the
                    # emitted action if the ARC API echoes it), so capture
                    # decision.action here to make the recording self-contained.
                    record["emitted_action"] = {
                        "name": action.name,
                        "x": decision.x,
                        "y": decision.y,
                    }
                    recorder.record(record)
            else:
                log.error("Failed to get frame, stopping")
                exit_code = EXIT_ARC_UPSTREAM
                break

    except KeyboardInterrupt:
        log.info("Game loop interrupted by user")
        exit_code = EXIT_INTERRUPTED
    except Exception as e:
        log.error(f"Game loop failed with error: {e}", exc_info=True)
        exit_code = EXIT_CRASHED
    finally:
        # DELETE wire-in (g-315-22): fire ONLY if ADD was sent. Never
        # DELETE a unit we never registered. Non-fatal on failure — the
        # game-end ceremony still completes through scorecard close.
        if add_sent:
            try:
                streaming_client.send_delete()
                log.info("AyoAI send_delete completed — grid-env unit deleted")
            except Exception:
                log.exception("send_delete failed at game end (non-fatal)")

    elapsed = time.time() - timer
    return action_counter, elapsed, exit_code


def run_episodes(
    streaming_client: StreamingDecisionClient,
    action_sender: Callable[
        [GameAction, str | None, int | None, int | None], FrameData | None
    ],
    *,
    episodes: int,
    recorder: Recorder | None = None,
    max_actions: int = DEFAULT_ACTION_BUDGET,
    game_id: str | None = None,
    log: logging.Logger | None = None,
) -> tuple[int, float, int]:
    """Play ``episodes`` consecutive episodes through the SAME streaming client.

    Multi-episode harness (g-315-266): an adapter-level cross-episode cache
    (SolverV2StreamingAdapter._click_state_graph_cache) accumulates across the
    episodes. episodes=1 (default) runs exactly ONE run_game_loop call. Each
    episode gets a fresh NOT_PLAYED initial frame (the adapter RESETs it to a
    real ARC frame); run_game_loop owns the per-episode ADD/UPDATE/DELETE
    lifecycle. The caller's scorecard stays open across all episodes.

    An abort ends the run (g-376-254). The episodes share one streaming client,
    and an abort means that client's server stopped answering (a failed
    send_add or a failed streaming decision), so the next episode would open
    its own ADD against the same server and most likely fail the same way.
    Playing on would also leave the scorecard counting later episodes beside
    an aborted one as if the run had held. So the loop stops at the first
    abort, the episodes after it are not played, and the exit code is that
    abort's. The loop's other early ends stop the run the same way (g-376-337):
    a move that got no frame back (nothing says the cause is gone by the next
    episode), an unexpected exception (the bug will recur) and Ctrl-C (the person
    meant the run, not one episode of it).

    Returns:
        (actions, elapsed_seconds, exit_code) summed over the episodes played;
        exit_code is EXIT_OK, or the code of the first episode that ended early.
        ``episodes`` is taken as given, so a caller passes at least 1.
    """
    log = log or logger
    action_counter = 0
    elapsed = 0.0
    exit_code = EXIT_OK
    # Adapter-level cross-episode inspection: present only on the solver-v2 adapter
    # (None on AyoaiStreamingClient / solver-v0). getattr keeps the harness
    # decision-source-agnostic.
    _csg_stats = getattr(streaming_client, "click_explorer_stats", None)
    for _ep in range(episodes):
        ep_actions, ep_elapsed, ep_exit_code = run_game_loop(
            streaming_client,
            action_sender,
            FrameData(levels_completed=0),
            recorder=recorder,
            max_actions=max_actions,
            game_id=game_id,
            log=log,
        )
        action_counter += ep_actions
        elapsed += ep_elapsed
        if episodes > 1:
            # Cross-episode graph-growth + reward-lock observability (g-315-266).
            # Stats come from the adapter's PERSISTENT click-explorer cache, so
            # they reflect ACCUMULATION across episodes, not just this episode.
            stats = _csg_stats() if callable(_csg_stats) else None
            if stats is not None:
                log.info(
                    f"[episode {_ep + 1}/{episodes}] {game_id} - "
                    f"actions {ep_actions}, cross-episode graph: "
                    f"nodes {stats['node_count']}, live {stats['live']}, "
                    f"inert {stats['inert']}, win_lock "
                    f"{'SET' if stats['learned_win_hash'] else 'none'}, "
                    f"curtailed {stats['curtailed']}"
                )
            else:
                log.info(
                    f"[episode {_ep + 1}/{episodes}] {game_id} - "
                    f"actions {ep_actions} (no click-explorer cache; not a "
                    f"solver-v2 click-class route)"
                )
        if ep_exit_code != EXIT_OK:
            exit_code = ep_exit_code
            if _ep + 1 < episodes:
                log.error(
                    f"[episode {_ep + 1}/{episodes}] {game_id} - episode ended "
                    f"on an abort (exit code {ep_exit_code}); the other "
                    f"{episodes - _ep - 1} episode(s) are not played"
                )
            break
    return action_counter, elapsed, exit_code


def build_v2_seed_provider(
    ayoai_session: AyoaiSessionInfo | None,
    api_key: str = "",
    *,
    oracle_fallback: bool = False,
) -> SeedProvider | None:
    """Build the live BitNet seed provider for solver-v2 from an OPEN AyoAI
    session (g-315-154 wiring; extracted for testability — g-315-158).

    Returns None when no session is present, so ``SolverV2StreamingAdapter``
    falls back to its in-process ``DeterministicOracleSeedProvider``. Site 1 of
    ``main()`` guarantees a session under ``--use-solver-v2`` (or the play has
    already aborted); the None-guard is the defensive fallback that keeps the
    adapter on its oracle rather than crashing on an unexpected None.

    The seed endpoint shares the streaming host:port (path ``/ArcEpisodeSeed``,
    alpha's g-315-156 contract); it is derived from ``streaming_url`` so the
    host:port has a single source of truth (no duplicated port literal).
    """
    if ayoai_session is None:
        return None
    seed_endpoint = (
        ayoai_session.streaming_url.rsplit("/", 1)[0] + "/ArcEpisodeSeed"
    )
    # g-355-15: when oracle_fallback is ON, a DEGRADED BitNet seed falls back to
    # the DeterministicOracle's FULL trusted prior (reach_cell/toggle_at_cell)
    # instead of the untrusted unknown/0.0 prior — attacking the ls20 never-
    # trusted-seed barrier (g-355-14 / rb-4488 / guard-1269). OFF (default) =
    # None, so the degrade path stays byte-identical to the strict-superset floor.
    # coverage_seeds=False pins the fallback oracle to its TRUSTED labelling path
    # regardless of the SOLVER_V2_COVERAGE_SEEDS env toggle (g-315-370, a separate
    # experiment that makes the oracle emit UNTRUSTED coverage priors). The whole
    # point of this fallback is a trusted seed, so it must not silently invert
    # under that env — no hidden coupling (communication-clarity rule 5).
    fallback = (
        DeterministicOracleSeedProvider(coverage_seeds=False)
        if oracle_fallback
        else None
    )
    return BitNetSeedProvider(seed_endpoint, api_key, oracle_fallback=fallback)


def build_v3_refiner_seed_provider(
    inner: SeedProvider | None,
    *,
    library_path: str | Path | None = None,
) -> SeedProvider | None:
    """Wrap the inner v2 seed provider in the cross-episode v3
    ``RefinerSeedProvider`` (g-355-13 live-play wiring — the CONSUME side of the
    Continual-Harness outer loop, arxiv 2605.09998).

    The refiner CONSUMES a persistent ``SkillLibrary`` (JSON-backed, loaded from
    ``default_library_path()`` or an override): on a TRUSTED learned hit whose
    confidence exceeds the inner prior's it refines the prior; otherwise it
    returns the inner prior BYTE-IDENTICAL. So an empty/absent library can never
    score below the wrapped v2 seed (strict-superset F1 — proven in
    ``tests/unit/test_solver_v2_refiner.py``). This adds only ONE dict lookup +
    signature computation per EPISODE (not per tick), so the hot path stays
    deterministic and LLM-free (self.md constraint gate 1); the library is
    LEARNED offline by the outer loop (``Refiner.observe``), never in this live
    consume path.

    Returns ``None`` unchanged when ``inner`` is None (no AyoAI session -> the
    adapter keeps its in-process oracle; the refiner needs a real inner to wrap).
    """
    if inner is None:
        return None
    path = library_path if library_path is not None else default_library_path()
    library = SkillLibrary.load(path)
    return RefinerSeedProvider(inner, library)


class RunServerStop:
    """Stops the run's AyoAI server once, however the run ends (g-376-39).

    _play() arms it just before it opens a live session, and main()'s finally
    fires it. A win, the action cap, an aborted play, an early return and an
    exception therefore all stop the server the same way. Arming BEFORE the open
    also covers a session that never reached READY: its cold start may still
    have launched an instance. Runs that open no session (mock, solver-v0,
    random) never arm it and send nothing. The env server's idle timer stays the
    backstop for a stop that fails.
    """

    def __init__(self) -> None:
        self._keys: tuple[str, str] | None = None

    def arm(self, server_key: str, env_key: str) -> None:
        self._keys = (server_key, env_key)

    def fire(self) -> None:
        if self._keys is None:
            return
        server_key, env_key = self._keys
        self._keys = None
        stop_ayoai_server(server_key, env_key)


# A full game id: 4 lowercase alphanumerics, a dash, 8 hex digits.
GAME_ID_SHAPE = re.compile(r"\b[a-z0-9]{4}-[0-9a-f]{8}\b")


def _artifact_label(game: str) -> str:
    """The game's name in the files a run leaves behind (g-376-152).

    A held-out game's id stays out of file names, so a directory listing never
    shows it. The guid still pairs a run's recording with its log."""
    return "heldout" if game.split("-")[0] in heldout_ids() else game


def _attach_run_log(label: str, guid: str, like: logging.Handler) -> str:
    """Give this run its own log file beside its recording (g-376-152).

    The harness opens logs.log with mode "w" (rb-13037), so the next run in the same
    directory would erase it. The file starts as a copy of logs.log so far and then
    takes every line the run logs, so a run that is killed keeps its log. Returns
    the path; `like` supplies the level and format."""
    directory = get_recordings_dir()
    if directory:
        os.makedirs(directory, exist_ok=True)
    path = os.path.join(directory, f"{label}.{guid}.logs.log")
    shutil.copyfile("logs.log", path)
    handler = logging.FileHandler(path, mode="a")
    handler.setLevel(like.level)
    handler.setFormatter(like.formatter)
    # A bad --game makes the harness list every game id, held-out ones included, and
    # its wording is not ours to rely on. logs.log keeps that line (the exam wrapper
    # scrubs it there); the copy drops any line that carries five or more game ids.
    handler.addFilter(lambda record: len(GAME_ID_SHAPE.findall(record.getMessage())) < 5)
    logger.addHandler(handler)
    return path


def _play(server_stop: RunServerStop) -> int:
    """The body of main(), which owns the server stop (see main)."""
    log_level = logging.INFO
    if os.environ.get("DEBUG", "False") == "True":
        log_level = logging.DEBUG

    logger.setLevel(log_level)
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")

    stdout_handler = logging.StreamHandler(sys.stdout)
    stdout_handler.setLevel(log_level)
    stdout_handler.setFormatter(formatter)

    file_handler = logging.FileHandler("logs.log", mode="w")
    file_handler.setLevel(log_level)
    file_handler.setFormatter(formatter)

    logger.addHandler(file_handler)
    logger.addHandler(stdout_handler)

    parser = argparse.ArgumentParser(description="ARC-AGI-3 Game Loop Driver")
    parser.add_argument(
        "-g",
        "--game",
        required=True,
        help="Specify the game_id to play.",
    )
    parser.add_argument(
        "-t",
        "--tags",
        type=str,
        help="Comma-separated list of tags for the scorecard (e.g., 'experiment,v1.0')",
        default=None,
    )
    parser.add_argument(
        "-r",
        "--record",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Record gameplay to a JSONL file and keep a per-run copy of logs.log "
            "beside it (g-376-152). On by default; --no-record turns it off"
        ),
    )
    parser.add_argument(
        "--exam",
        action="store_true",
        help=(
            "Allow a sealed held-out exam game (eval/heldout.json). Without "
            "this flag such a game is refused with exit code 5 before anything "
            "touches the network (house rule 4, HOUSE_RULES.md). Only the exam "
            "run passes it."
        ),
    )
    parser.add_argument(
        "--mock-url",
        type=str,
        default=None,
        help=(
            "Mock AyoAI streaming URL (e.g. http://127.0.0.1:PORT/AyoStreamingUpdates). "
            "When set, skips the live AyoAI session-open (g-315-03) and routes "
            "decisions through this URL instead. Used to exercise the streaming "
            "client end-to-end against MockAyoaiServer while g-315-11 (cold-start "
            "chain) is still gated."
        ),
    )
    parser.add_argument(
        "--solver-name",
        type=str,
        default=None,
        help=(
            "Solver/decision-source name encoded into the recording prefix "
            "(third segment of game.solver.level.guid.recording.jsonl per "
            "recorder.get_prefix docstring). Defaults to 'mock' when "
            "--mock-url is set, else 'ayoai'. g-315-44 cutover — when "
            "named solvers (v0, etc.) land per g-315-05 spec, pass the "
            "concrete name here so recordings are self-describing."
        ),
    )
    parser.add_argument(
        "--level",
        type=str,
        default="0",
        help=(
            "Level/instance identifier encoded into the recording prefix "
            "(fourth segment of game.solver.level.guid.recording.jsonl per "
            "recorder.get_prefix docstring). Defaults to '0' as placeholder "
            "until env-class level conventions land (g-315-44 cutover)."
        ),
    )
    parser.add_argument(
        "--use-solver-v0",
        action="store_true",
        help=(
            "OFFLINE BASELINE decider, outside the One Body play path (the "
            "vessel decides, under --use-port-client; g-376-72). "
            "Route per-tick decisions through solver_v0/HandBuiltPolicy "
            "locally (in-process, no AyoAI Lambda or mock-server HTTP). "
            "Preserves framework-routing per echo/self.md Constraint 2 "
            "(decisions still flow through the streaming-contract surface, "
            "just with a local decision source). When set, --mock-url and "
            "the live AyoAI session-open are bypassed; SolverV0StreamingAdapter "
            "is wired as the streaming_client. Recording prefix's solver "
            "segment defaults to 'solver-v0'. g-315-115."
        ),
    )
    parser.add_argument(
        "--use-solver-v2",
        action="store_true",
        help=(
            "Alone (without --use-port-client), a CLIENT-SIDE BASELINE decider, "
            "outside the One Body play path (g-376-72): eval/adapter_run.py "
            "plays its adapter offline as the BEFORE baseline, and it is the "
            "only host of the adapter-only options and SOLVER_V2_V4_ARM. With "
            "--use-port-client it carries the session for the port client, whose "
            "default decider is the vessel (the port decides under --oracle). "
            "Route per-tick decisions through the solver_v2 episode-seeded "
            "pipeline, in-process. A SeedProvider produces an EpisodePrior "
            "once per episode "
            "(deterministic oracle stub in this spine; BitNet in g-315-134-d); "
            "a deterministic executor reads it each tick -- no LLM in the "
            "per-tick path. Preserves framework-routing per echo/self.md "
            "Constraint 2 (decisions still flow through the streaming-contract "
            "surface, just with a local decision source). When set, a live "
            "AyoAI session opens for the seed (g-315-154), and --mock-url is not "
            "used as the streaming URL; "
            "SolverV2StreamingAdapter is wired as the streaming_client. "
            "Recording prefix's solver segment defaults to 'solver-v2'. "
            "Mutually exclusive with --use-solver-v0. g-315-134-a."
        ),
    )
    parser.add_argument(
        "--use-port-client",
        action="store_true",
        help=(
            "Under --use-solver-v2, the moves inside the same AyoAI session come "
            "through PortStreamingClient instead of SolverV2StreamingAdapter "
            "(g-376-30, design/g-376-30-route.md). The session's vessel picks them "
            "(see --vessel-decides, the default since g-376-57); with --oracle the "
            "port (kaggle_salvage.MyAgent) picks them. Adapter-only options and "
            "SOLVER_V2_V4_ARM are refused."
        ),
    )
    parser.add_argument(
        "--vessel-decides",
        action="store_true",
        help=(
            "Under --use-port-client, the session's vessel picks every move "
            "(g-376-53, OB-23): each frame, GAME_OVER included, is sent with "
            "pending_decision=true and the answer is executed. The session is "
            "opened with worldFlags ARC_FRONTIER_CORE_ENABLED, so the env server "
            "answers with its frontier core stack. The port is not consulted; it "
            "stays the parity oracle (eval/decision_parity.py). The only client "
            "move is the opening RESET. SOLVER_V2_THEORY_ARM is refused. The "
            "default under --use-port-client since g-376-57 (OB-31), so this flag "
            "changes nothing; it is kept so existing commands still parse. Runs "
            "on either lane (the frontier core is on prod, g-376-73)."
        ),
    )
    parser.add_argument(
        "--oracle",
        action="store_true",
        help=(
            "Under --use-port-client, oracle mode: the port (kaggle_salvage.MyAgent, "
            "the Python decider) picks every move client-side and reports each "
            "frame to the session (g-376-30, g-376-40). It is the parity oracle "
            "(eval/decision_parity.py) and plays only when asked (g-376-57, OB-31). "
            "SOLVER_V2_THEORY_ARM attaches the theory arm with the port's move as "
            "its fallback, so the arm needs this flag. Runs on either lane."
        ),
    )
    parser.add_argument(
        "--ingest-world",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "With the vessel decider, also open the session with worldFlags "
            "ARC_INGEST_WORLD (g-376-52): after writing each decision reply, the "
            "env server ingests the decided frame into the session world, drives "
            "the cursor as the account's character the cursor unit names (arc_agent "
            "unless --cursor-key) and runs a "
            "perception step on the frame (env server #626). The replies do not "
            "change. On by default on the DEV lane (AYOAI_LANE=dev), off on prod; "
            "--ingest-world or --no-ingest-world decides on either lane."
        ),
    )
    parser.add_argument(
        "--startup-units",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Open the session with the board as AyoaiV1 startupUnits[] batches (g-376-199, "
            "spec_units.py): the ArcGrid, the cursor character and one unit per cell of a blank "
            "64 x 64 board, about 2000 units a batch, parents first, with envConfig gravity "
            "and isLastBatch on the last. The board is blank because the first frame does not "
            "exist until the opening RESET, which comes after the session opens. Collect saves "
            "the batches and starts the server on the last; the server's use of the units is "
            "g-376-198. Both lanes (dev and prod) carry Collect's startupUnits lane (g-376-197); "
            "needs a live AyoAI session. On by default on either lane for a run with the port "
            "client (--use-port-client), a live AyoAI session (not --use-solver-v0, --random or "
            "--mock-url) and a game id; off for any other run. --no-startup-units is the escape "
            "back to the operations wire and also turns --unit-updates off."
        ),
    )
    parser.add_argument(
        "--unit-updates",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Report each frame to the AyoAI session as envUnitUpdates[] (g-376-201, unit_wire.py): "
            "UPDATE ops for the cells that changed, the cursor and one game-state unit, at most 3000 "
            "ops a request and no operations key. Needs --startup-units (the cells and the cursor are "
            "created there) and the port client (--use-port-client). Under the vessel decider, the "
            "default, the move is asked for on this wire too (g-376-242): the game-state unit carries "
            "pending_decision, the move comes back as a tree in ayoBTs[], and the client runs it and "
            "reports its leaf as envBTUpdates. The closing DELETE is a DELETE of the game-state unit on "
            "this wire too (g-376-204): the server ends the card's sessions on it. On by default "
            "wherever --startup-units is on by default; --no-unit-updates keeps the startup units "
            "and reports the frames on the operations wire."
        ),
    )
    parser.add_argument(
        "--cursor-key",
        default=None,
        metavar="AYOKEY",
        help=(
            "The ayoKey the cursor unit of the startup units carries (g-391-03): the env server drives "
            "the cursor as the account's character with that key, and that character's definition picks "
            "its intelligence, so a definition whose intelligenceModule is mind drives the cursor with "
            f"the Mind <account>+<key>. Default: the {CURSOR_AYO_KEY_ENV} env var, else {CURSOR_AYO_KEY}. "
            "The session reads that character through the Characters API before the cold start and "
            "stops if it is absent. Needs --startup-units (the cursor unit carries the key)."
        ),
    )
    parser.add_argument(
        "--execute-tree",
        action="store_true",
        help=(
            "Execute the Task-leaf behavior tree each AyoAI decision comes with (g-376-203, "
            "solver_v2/bt_streaming_adapter.py): the leaf the server chose is found in its tree "
            "(ayoTaskKey + nodeParams), played, and reported to the session as envBTUpdates "
            "(Running when dispatched, Success when the next frame answers, Fail when the move was "
            "not offered). The reports ride the next request that is not a decision request (the "
            "server reads none from a decision frame) and the closing DELETE. The moves are the "
            "server's, so a run with the flag and a run without it play the same ones. Only with "
            "the plain AyoAI decider: not --use-solver-v0, --use-solver-v2 or --random. Off by default."
        ),
    )
    parser.add_argument(
        "--random",
        action="store_true",
        help=(
            "OFFLINE BASELINE decider, outside the One Body play path "
            "(g-376-72). "
            "Route per-tick decisions through a uniform-random baseline "
            "(random_streaming_adapter.RandomStreamingAdapter): sample "
            "uniformly from each frame's available_actions and supply random "
            "in-bounds coordinates for ACTION6. Diagnostic baseline ONLY -- "
            "an OPT-IN per-class coverage reference (g-315-316), never a "
            "framework-routed fallback (echo/self.md Constraint 2). When set, "
            "--mock-url and the live AyoAI session-open are bypassed (no "
            "server, no seed). Recording prefix's solver segment defaults to "
            "'random'. Mutually exclusive with --use-solver-v0/--use-solver-v2."
        ),
    )
    parser.add_argument(
        "--state-graph",
        action="store_true",
        help=(
            "Enable the StateGraphExplorer for untrusted MOVEMENT episodes "
            "under --use-solver-v2: win-condition DISCOVERY via a masked-frame "
            "state graph (arxiv 2512.24156 winning method; design/"
            "v2-state-graph-explorer.md). CLI equivalent of SOLVER_V2_STATE_GRAPH=1 "
            "-- threads use_state_graph into SolverV2StreamingAdapter so the "
            "dormant explorer is reachable without an env var (g-315-252 found it "
            "EXISTS but was default-OFF + not CLI-exposed). Default OFF preserves "
            "the FrontierCoverageExplorer route byte-identically. No effect "
            "without --use-solver-v2 (the v2 adapter is the only build site). "
            "g-315-253."
        ),
    )
    parser.add_argument(
        "--max-actions",
        type=int,
        default=DEFAULT_ACTION_BUDGET,
        help=(
            "Action budget per play, RESETs included (default "
            f"{DEFAULT_ACTION_BUDGET}: action_budget.py derives it from human "
            "action counts; the old 80 was a loop guard, not an ARC limit, "
            "g-376-05). A long budget lets the solver-v2 "
            "StateGraphExplorer explore more of the masked-state frontier "
            "within ONE episode: ls20 has no in-play RESET until a score unlocks "
            "a sublevel, so cross-episode persistence only engages AFTER the "
            "first score -- reaching the first score needs a longer single "
            "episode, not more episodes. g-315-253."
        ),
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=1,
        help=(
            "Number of consecutive episodes to play through the SAME streaming "
            "client/adapter (default 1 -- byte-identical to the prior single "
            "run_game_loop call when omitted). For --use-solver-v2 --state-graph "
            "click-class games (ft09/lp85), the SolverV2StreamingAdapter's "
            "_click_state_graph_cache persists across episodes, so re-RESETing into "
            "the SAME adapter EXERCISES the cross-episode masked-state graph for "
            "SCORE-0 games -- the harness g-315-265 found missing (run_game_loop "
            "then stopped at the first GAME_OVER, so the in-play RESET "
            "cache-reuse path never fired at score 0; since g-376-05 it RESETs "
            "and plays on within one episode). Each episode does its "
            "own ADD/play/DELETE; the scorecard stays open across all N. Per-episode "
            "cross-episode graph growth (node_count/live/inert) + the reward-lock "
            "state are logged so coverage accumulation across episodes is "
            "observable -- the causal-isolation signal separating 'harness works + "
            "cold-start barrier holds' from 'harness buggy'. g-315-266."
        ),
    )
    parser.add_argument(
        "--config-prior",
        choices=["orderedness", "compression", "symmetry"],
        default="orderedness",
        help=(
            "g-315-267: reward-INDEPENDENT config-prior for the click-class "
            "ClickStateGraphExplorer's win-config recognition (--use-solver-v2 "
            "--state-graph, ft09/lp85). 'orderedness' (default) = the g-315-264/266 "
            "max-orderedness proxy, byte-identical to pre-g-315-267. 'compression' = "
            "component-type-distribution regularity (MDL); 'symmetry' = bbox-centroid "
            "mirror fraction. Both env-agnostic (no palette/coord literal), swapping "
            "the target prior WITHOUT touching the recognition architecture so the "
            "live litmus can A/B whether a richer prior breaks the no-reward "
            "cold-start the g-315-266 measurement quantified. g-315-267."
        ),
    )
    parser.add_argument(
        "--click-frontier-nav",
        action="store_true",
        help=(
            "g-315-268: enable winner Algorithm 1 (arxiv 2512.24156) frontier-"
            "navigation in the click-class ClickStateGraphExplorer (--use-solver-v2 "
            "--state-graph, ft09/lp85). OFF (default) = byte-identical pre-g-315-268 "
            "current-state-greedy live-control search + golden-ratio discovery. ON = "
            "when the current state has no untested live control, BFS-navigate toward "
            "a known FRONTIER state (one that still has an untested live control) "
            "before falling back to the golden-ratio sweep -- driving configuration-"
            "space coverage (where g-315-260 located the win-condition) the way the "
            "move explorer's _route_to_frontier already does. Reward-INDEPENDENT + "
            "env-agnostic: the external structural win-config SIGNAL that target "
            "priors (g-315-267) cannot provide. Live litmus measures whether it "
            "moves score on the no-reward cold-start g-315-266/267 quantified."
        ),
    )
    parser.add_argument(
        "--click-salience-priority",
        action="store_true",
        help=(
            "g-315-269: enable winner Algorithm 1 (arxiv 2512.24156) priority="
            "VISUAL-SALIENCE in the click-class ClickStateGraphExplorer (--use-"
            "solver-v2 --state-graph, ft09/lp85) -- the OTHER half of Algorithm 1 "
            "(g-315-268 ported only frontier-navigation). OFF (default) = byte-"
            "identical: undiscovered cells are probed in golden-ratio POSITION "
            "order. ON = the DISCOVERY sweep is ordered by the visual salience "
            "(component size / bbox-extent morphology / colour-distinctness, from "
            "FrameProcessor's existing component segmentation) of the candidate "
            "cell, so structurally-prominent cells are probed FIRST -- the winner "
            "'tries the most-salient untested action first'. Scoped to DISCOVERY "
            "only; untested LIVE controls keep the learned orderedness-gradient "
            "(g-315-264). Reward-INDEPENDENT + env-agnostic (generic visual "
            "properties, no palette/coord literal), tiny-compute (one O(n) CC pass "
            "per discovery cell). Addresses the KEY DELTA: the winner completes "
            "ft09's early levels while the nav-only port scored 0 from level 0."
        ),
    )
    parser.add_argument(
        "--click-effect-salience-priority",
        action="store_true",
        help=(
            "g-315-273: enable winner Algorithm 1 (arxiv 2512.24156) priority="
            "EFFECT-SALIENCE in the click-class ClickStateGraphExplorer (--use-"
            "solver-v2 --state-graph, ft09/lp85) -- the EMPIRICAL, training-free "
            "variant of the priority half. OFF (default) = byte-identical: no extra "
            "CC pass, golden-ratio POSITION discovery order. ON = the DISCOVERY sweep "
            "is ordered by the accumulated per-component-TYPE change-FREQUENCY "
            "(observed P(a click on this component type moves the masked state)), so "
            "cells of structurally-similar components that have empirically PRODUCED "
            "EFFECTS are probed first -- the training-free distillation of the "
            "winner's LEARNED CNN action-effect predictor (no model, no RL). Where "
            "--click-salience-priority (g-315-269) used STATIC VISUAL salience -- "
            "which rb-2257 found ANTI-correlated with the live control on ft09/lp85 "
            "-- this uses OBSERVED effect. PRE-REGISTERED PREDICTION (~0.60 conf): "
            "effect-salience identifies the live control better than visual salience. "
            "Composes BEFORE --click-salience-priority (effect beats appearance). "
            "Reward-INDEPENDENT, env-agnostic (structural types, no palette/coord "
            "literal), tiny-compute (one O(n) CC pass per discovery cell)."
        ),
    )
    parser.add_argument(
        "--action-value-store",
        action="store_true",
        help=(
            "g-315-279: enable the Action-Effect Value Store (AEVS, the 7th env-"
            "agnostic primitive -- g-315-276 design / g-315-277 build) in the click-"
            "class ClickStateGraphExplorer (--use-solver-v2 --state-graph), per "
            "Zachary's ARC hill-climb directive: track per-cell/per-action effect "
            "ACROSS attempts and hill-climb on the learned value. OFF (default) = "
            "byte-identical: the store is not instantiated, no update + no re-rank, "
            "the existing _control_effect / orderedness-gradient live-control "
            "selection is untouched. ON = the discovery sweep's live-control "
            "selection is ranked by explore_score = effect_value * novelty_discount + "
            "unseen_bonus -- GENERALIZING _control_effect with the rb-2214/2208 anti-"
            "fixation discount (an over-fired control saturates so coverage moves on) "
            "and a coverage-floor bonus (never-tried controls stay competitive, so "
            "reach never shrinks below the recognition baseline). The store PERSISTS "
            "across episodes (real cross-attempt experience). STEP-1 boundary: with "
            "no reward gradient (ARC cold-start) it optimises COVERAGE EFFICIENCY, "
            "not score; STEP-4 (Roblox) supplies the reward gradient. Training-free, "
            "no-LLM-hot-path, tiny-compute, env-agnostic (the g-315-221 envelope). "
            "LIVE efficiency measured by g-315-280."
        ),
    )
    parser.add_argument(
        "--novel-tie-conditioning",
        action="store_true",
        help=(
            "g-315-384: condition the movement-class StateGraphExplorer salience "
            "seam at its degenerate case. When destination-novelty (g-315-380) "
            "ties ALL-NOVEL at a novel node, break the tie with a deterministic "
            "per-(node, action) hash rotation (node-LOCAL variation, zero memory) "
            "instead of the global (move, action) explore_score prior -- the "
            "~98%%-of-ticks seam the g-315-382 forensics identified as the frozen-"
            "sweep mechanism. Effective only with --action-value-store (it "
            "conditions the AEVS ranking branch). OFF (default) = byte-identical "
            "run-3 ordering. Env-agnostic, tiny-compute, replayable."
        ),
    )
    parser.add_argument(
        "--novel-tie-episode-varying",
        action="store_true",
        help=(
            "g-315-386: fold episodes_seen_at_node into the novel-tie rotation "
            "key so the SAME node orders differently across episodes. Run-4 "
            "proved the episode-CONSTANT rotation unfreezes the sweep but does "
            "not convert to coverage (varied routes re-cover known ground); "
            "this is the registered conversion-gap fix. Effective only with "
            "--action-value-store --novel-tie-conditioning. OFF (default) = "
            "byte-identical run-4 form. Deterministic, replayable, one bounded "
            "per-node counter."
        ),
    )
    parser.add_argument(
        "--frontier-coordination",
        action="store_true",
        help=(
            "g-315-389: cross-episode frontier-TARGET coordination in the "
            "movement StateGraphExplorer. g-315-388 sized cross-episode "
            "redundancy as the dominant late-run sink (2.6-3.9x the pause "
            "pool); when ON, _route_to_frontier targets the frontier node in "
            "the LEAST-episode-seen region (full bounded BFS scan, key = "
            "(episodes_seen, depth, action)) instead of the shallowest hit. "
            "Varies the episode-level TARGET, not the seam ordering (the "
            "exhausted variety family). OFF (default) = byte-identical. "
            "Deterministic, replayable, same _BFS_MAX_NODES cap."
        ),
    )
    parser.add_argument(
        "--corridor-penalty",
        action="store_true",
        help=(
            "g-315-437: corridor-aware route coordinator in the movement "
            "StateGraphExplorer. g-315-436 found the ON solver's 2nd-half "
            "en-route re-crossing concentrates ~70%% in one emergent region "
            "band; when ON, _route_to_frontier adds a late-gated, bounded "
            "CorridorPenalty as a SECONDARY tie-break (key = (episodes_seen, "
            "depth, region_occupancy, action)) that prefers, among "
            "equally-fresh AND equally-close frontiers, the first step whose "
            "landing region is least re-crossed. NEVER overrides the primary "
            "coverage/frontier objective (rb-3240). OFF (default) = "
            "byte-identical. Deterministic, replayable."
        ),
    )
    parser.add_argument(
        "--use-refiner",
        action="store_true",
        help=(
            "g-355-13: enable the v3 cross-episode RefinerSeedProvider arm on "
            "top of the --use-solver-v2 seed. Loads a persistent SkillLibrary "
            "(SOLVER_V2_SKILL_LIBRARY env, else recordings/skill_library.json) "
            "and, on a TRUSTED learned signature hit, refines the per-EPISODE "
            "prior (objective/confidence a historically-winning signature "
            "earned); otherwise returns the v2 prior byte-identical. Strict-"
            "superset: an empty/absent library == --use-solver-v2 byte-identical "
            "(F1, proven in test_solver_v2_refiner.py). No per-tick LLM (self.md "
            "gate 1); the library is learned OFFLINE by the outer loop. Only "
            "takes effect under --use-solver-v2. OFF (default) = byte-identical."
        ),
    )
    parser.add_argument(
        "--seed-oracle-fallback",
        action="store_true",
        help=(
            "g-355-15: on a DEGRADED live BitNet seed (connection/timeout/non-2xx/"
            "malformed/invalid-fields), fall back to the DeterministicOracle's FULL "
            "trusted prior (reach_cell/toggle_at_cell label) instead of the "
            "untrusted unknown/0.0 prior. Attacks the ls20 never-trusted-seed "
            "barrier (g-355-14/rb-4488/guard-1269): the live BitNet degrades to "
            "unknown/0.0 at 168/168 ls20 episode starts; the oracle labels all 168 "
            "reach_cell@0.5=trusted, engaging the goal_cell navigation path. Only "
            "takes effect under --use-solver-v2. OFF (default) = the degrade path "
            "stays byte-identical to the strict-superset unknown/0.0 prior."
        ),
    )

    args = parser.parse_args()

    # --use-solver-v0 and --use-solver-v2 are mutually exclusive decision
    # sources (each fully replaces the streaming_client). Reject both so the
    # if/elif precedence below never silently picks one (g-315-134-a).
    if args.use_solver_v0 and args.use_solver_v2:
        parser.error("--use-solver-v0 and --use-solver-v2 are mutually exclusive")

    # --random is a standalone baseline decision source (fully replaces the
    # streaming_client with RandomStreamingAdapter). It is mutually exclusive
    # with both solver routes so the if/elif precedence below never silently
    # picks one over the other (g-315-316).
    if args.random and (args.use_solver_v0 or args.use_solver_v2):
        parser.error(
            "--random is mutually exclusive with --use-solver-v0/--use-solver-v2"
        )

    if args.vessel_decides and not args.use_port_client:
        parser.error("--vessel-decides needs --use-port-client")
    if args.oracle and not args.use_port_client:
        parser.error("--oracle needs --use-port-client")
    if args.oracle and args.vessel_decides:
        parser.error("--oracle and --vessel-decides are mutually exclusive")
    # g-376-57 (OB-31): the vessel is the port client's default decider, and the port
    # decides only in oracle mode. Every later read of args.vessel_decides sees this.
    args.vessel_decides = args.use_port_client and not args.oracle
    if args.ingest_world and not args.vessel_decides:
        parser.error("--ingest-world needs the vessel decider (--use-port-client without --oracle)")
    # --use-port-client swaps the player inside the --use-solver-v2 session
    # (g-376-30). Options that only the adapter reads would do nothing, so they
    # are refused rather than silently dropped.
    if args.use_port_client:
        if not args.use_solver_v2:
            parser.error("--use-port-client needs --use-solver-v2")
        # arcengine ships only in the optional [offline] extra (pyproject.toml), and the port
        # client imports it at module level from two sites that both come after the scorecard
        # opens. Refused here, a box without the extra stops before any ARC request instead of
        # dying in a bare ModuleNotFoundError with the scorecard left open (g-376-83).
        if importlib.util.find_spec("arcengine") is None:
            parser.error(
                "--use-port-client needs arcengine, which only the optional [offline] extra "
                'installs (pyproject.toml): .venv/bin/pip install "arc-agi==0.9.9" "arcengine==0.9.3"'
            )
        adapter_only = [
            flag
            for flag, on in (
                ("--state-graph", args.state_graph),
                ("--click-frontier-nav", args.click_frontier_nav),
                ("--click-salience-priority", args.click_salience_priority),
                ("--click-effect-salience-priority", args.click_effect_salience_priority),
                ("--action-value-store", args.action_value_store),
                ("--novel-tie-conditioning", args.novel_tie_conditioning),
                ("--novel-tie-episode-varying", args.novel_tie_episode_varying),
                ("--frontier-coordination", args.frontier_coordination),
                ("--corridor-penalty", args.corridor_penalty),
                ("--config-prior", args.config_prior != "orderedness"),
            )
            if on
        ]
        if adapter_only:
            parser.error(
                f"{', '.join(adapter_only)} only affect SolverV2StreamingAdapter; "
                "not valid with --use-port-client"
            )
        # Read into a name first: tests/unit/test_v4_arm_observability.py finds the
        # arm's composition-root branch as the first `if` whose test names the env.
        v4_arm_env = os.environ.get("SOLVER_V2_V4_ARM", "")
        if v4_arm_env.strip().lower() in ("1", "true", "on", "yes"):
            parser.error("SOLVER_V2_V4_ARM composes with SolverV2StreamingAdapter only")

    # g-376-24: the theory arm's win-test share (ArmConfig.win_test_share), set per
    # run so the win-seeking and coverage arms can be compared. Checked before any
    # session opens; unset keeps ArmConfig's default.
    theory_share_env = os.environ.get("ARC_THEORY_WIN_TEST_SHARE", "").strip()
    theory_win_share: float | None = None
    if theory_share_env:
        try:
            theory_win_share = float(theory_share_env)
        except ValueError:
            theory_win_share = -1.0
        if not 0.0 <= theory_win_share <= 1.0:
            parser.error("ARC_THEORY_WIN_TEST_SHARE must be a number from 0 to 1")

    # g-376-10-b: the theory arm's memory regime (design §12). cold (the default) reads
    # and stores nothing. warm stores each admitted theory in AyoAI memory through the
    # session and offers the game's stored theories to the admission checks at each
    # level start. Only the theory arm uses memory, so warm without it is refused.
    theory_arm_on = os.environ.get("SOLVER_V2_THEORY_ARM", "").strip().lower() in (
        "1",
        "true",
        "on",
        "yes",
    )
    if args.vessel_decides and theory_arm_on:
        parser.error("SOLVER_V2_THEORY_ARM falls back to the port's move; under --use-port-client it needs --oracle")

    # g-376-10-b: AYOAI_LANE picks the launch chain the session opens through (unset or
    # prod, or dev for the DEV lane of grant-015). A value it cannot use is refused here,
    # before a scorecard is opened.
    try:
        resolve_lane()
    except AyoaiSessionError as exc:
        parser.error(str(exc))

    # g-376-199: the startup units are built here, before any network call, so a world that cannot be
    # built opens no scorecard. open_ayoai_session refuses them on a lane without Collect's batch lane too.
    startup_batches: list[list[dict[str, Any]]] | None = None
    startup_env_config: dict[str, Any] | None = None
    startup_required_characters: tuple[str, ...] | None = None
    unit_wire_scope: str | None = None
    # g-376-204: the unit wire is the DEV lane's default for a run that can use it; the escapes decide
    # on either lane. main.py's own checks below still refuse a flag the run cannot honor.
    args.startup_units, args.unit_updates = unit_wire_flags(
        args.startup_units,
        args.unit_updates,
        port_client=args.use_port_client,
        live_session=not (args.use_solver_v0 or args.random or args.mock_url),
        has_scope=scope_of(args.game) is not None,
    )
    if args.unit_updates and not args.startup_units:
        parser.error("--unit-updates needs --startup-units (the cells and the cursor it updates are created there)")
    if args.cursor_key is not None and not args.startup_units:
        parser.error("--cursor-key needs --startup-units (the cursor unit carries the key)")
    if args.execute_tree and (args.use_solver_v0 or args.use_solver_v2 or args.random):
        parser.error("--execute-tree wraps the plain AyoAI decider (not --use-solver-v0, --use-solver-v2 or --random)")
    if args.startup_units:
        if args.use_solver_v0 or args.random or args.mock_url:
            parser.error("--startup-units needs a live AyoAI session (not --use-solver-v0, --random or --mock-url)")
        if resolve_lane().name not in STARTUP_UNITS_LANES:
            parser.error(
                "--startup-units needs a lane listed in STARTUP_UNITS_LANES (ayoai_client.py): "
                "Collect's startupUnits lane (g-376-197) is not on this one"
            )
        startup_scope = scope_of(args.game)
        if startup_scope is None:
            parser.error("--startup-units needs a game id")
        # g-391-03: the cursor's key is the run's (--cursor-key, else AYOAI_CURSOR_KEY, else arc_agent).
        try:
            cursor_key = resolve_cursor_key(args.cursor_key, os.environ)
        except ValueError as exc:
            parser.error(str(exc))
        startup_batches = split_batches(build_startup_units(blank_board(), startup_scope, cursor_key=cursor_key))
        startup_env_config = {"gravity": ENV_GRAVITY}
        # g-376-203: the cursor unit names this character; the session reads it through the Characters API
        # before the cold start and stops if it is absent (it would get no behavior streams, silently).
        startup_required_characters = (cursor_key,)
        logger.info(
            f"Startup units: {sum(len(b) for b in startup_batches)} unit(s) in {len(startup_batches)} "
            f"batch(es) of a blank board, key scope {startup_scope}, cursor ayoKey {cursor_key}, "
            f"envConfig {startup_env_config}"
        )
        if args.unit_updates:
            if not args.use_port_client:
                parser.error(
                    "--unit-updates needs the port client (--use-port-client): it is the only player "
                    "that reports on the unit wire"
                )
            unit_wire_scope = startup_scope
            logger.info(f"Unit wire: frames reported as envUnitUpdates, key scope {startup_scope}")

    # --state-graph only takes effect under --use-solver-v2 (the v2 adapter is
    # the sole StateGraphExplorer build site). Warn rather than error so the
    # SOLVER_V2_STATE_GRAPH env-var path and harmless no-op invocations still
    # work unchanged. g-315-253.
    if args.state_graph and not args.use_solver_v2:
        logger.warning(
            "--state-graph has no effect without --use-solver-v2 (the "
            "StateGraphExplorer is only built on the solver-v2 untrusted-"
            "movement route); ignoring the flag this run."
        )

    # House rule 4: refuse a sealed held-out game before any network call, so
    # a refused run opens no scorecard and sends no action (g-376-02).
    refusal = heldout_refusal(args.game, args.exam)
    if refusal is not None:
        logger.error(refusal)
        return EXIT_HELDOUT_REFUSED

    logger.info(f"Connecting to API at: {ROOT_URL}")

    # One guid names this run's recording and its log, so the two pair up (g-376-152)
    run_guid = str(uuid.uuid4())
    artifact_label = _artifact_label(args.game)
    if args.record:
        try:
            logger.info(f"Run log: {_attach_run_log(artifact_label, run_guid, file_handler)}")
        except OSError as e:
            logger.warning(f"Could not keep a per-run log: {e}")

    # Create session that will be used throughout
    session = requests.Session()
    session.headers.update(HEADERS)

    # Get the list of available games from the API
    full_games = []
    try:
        r = session.get(f"{ROOT_URL}/api/games", timeout=10)

        if r.status_code == 200:
            try:
                full_games = [g["game_id"] for g in r.json()]
            except (ValueError, KeyError) as e:
                logger.error(f"Failed to parse games response: {e}")
                logger.error(f"Response content: {r.text[:200]}")
        else:
            logger.error(
                f"API request failed with status {r.status_code}: {r.text[:200]}"
            )

    except requests.exceptions.RequestException as e:
        logger.error(f"Failed to connect to API server: {e}")
        return EXIT_ARC_UPSTREAM

    # Validate the requested game exists
    if args.game not in full_games:
        logger.error(
            f"The specified game '{args.game}' does not exist or is not available with your API key."
        )
        logger.info(f"Available games: {', '.join(full_games)}")
        return EXIT_ARC_UPSTREAM

    logger.info(f"Selected game: {args.game}")

    # Prepare tags for scorecard
    tags = ["game_loop", "random_picker"]
    if args.tags:
        user_tags = [tag.strip() for tag in args.tags.split(",")]
        tags.extend(user_tags)

    # Open scorecard
    logger.info("Opening scorecard...")
    r = session.post(
        f"{ROOT_URL}/api/scorecard/open",
        json={"tags": tags},
        timeout=10,
    )

    if r.status_code != 200:
        logger.error(f"Failed to open scorecard: {r.status_code} - {r.text[:200]}")
        return EXIT_ARC_UPSTREAM

    try:
        card_data = r.json()
        card_id = card_data["card_id"]
        logger.info(f"Scorecard opened: {card_id}")
    except (ValueError, KeyError) as e:
        logger.error(f"Failed to parse scorecard response: {e}")
        return EXIT_ARC_UPSTREAM

    # g-315-03: open AyoAI Environment Server session before starting the
    # action loop. The card_id IS the ayoServerKey (per-game scope, mirrors
    # Roblox per-place server-key). Env key "arc-agi-3" was registered by
    # g-315-02 (see design/integration-design.md Part 9). Per echo/self.md
    # Integration-Goal Constraint Gate: framework-routed (this is the gate).
    #
    # g-315-15: --mock-url skips this live session-open and routes the
    # streaming client at the supplied URL instead. The wire contract is
    # identical (the mock IS the contract); this is how outcomes 1+3 of
    # g-315-04 can be exercised end-to-end before g-315-11 (cold-start
    # chain) lands.
    ayoai_session: AyoaiSessionInfo | None = None
    env_key = os.getenv("AYOAI_ENV_KEY", "arc-agi-3")
    streaming_url: str | None = None
    if args.use_solver_v0:
        # g-315-115: --use-solver-v0 routes decisions through
        # SolverV0StreamingAdapter (in-process HandBuiltPolicy.decide()),
        # bypassing both the live AyoAI session-open and the mock-server
        # HTTP loopback. The adapter preserves the AyoaiStreamingClient
        # public surface (ADD/UPDATE/DELETE shape) so framework-routing
        # per echo/self.md Constraint 2 holds even with a local decision
        # source. ayoai_session stays None -> warm_dns is skipped.
        logger.info(
            "Solver-v0 mode: routing decisions through local "
            "SolverV0StreamingAdapter (--use-solver-v0 set; no live "
            "AyoAI session-open, no --mock-url required)"
        )
    elif args.random:
        # g-315-316: --random routes decisions through the uniform-random
        # RandomStreamingAdapter (in-process, no server, no seed). Like
        # --use-solver-v0 it bypasses the live AyoAI session-open and the
        # mock-server HTTP loopback; ayoai_session stays None -> warm_dns is
        # skipped. This is an OPT-IN diagnostic baseline, NOT a framework-routed
        # decision source (echo/self.md Constraint 2 governs the production
        # path, which this flag is explicitly outside of).
        logger.info(
            "Random-baseline mode: routing decisions through local "
            "RandomStreamingAdapter (--random set; no AyoAI session-open, "
            "no --mock-url required) -- diagnostic per-class coverage baseline"
        )
    elif args.use_solver_v2:
        # g-315-154: --use-solver-v2 now FRAMEWORK-ROUTES through a LIVE AyoAI
        # session (was offline oracle-only under g-315-134-a). Opening the
        # Env-Server session lets the per-episode BitNet seed (alpha's
        # /ArcEpisodeSeed, g-315-156) replace the in-process oracle —
        # ayoai_session.ayoai_hostname builds the seed endpoint at the
        # adapter-construction site below. Per-tick decisions still run locally
        # in the v2 pipeline (tiny-compute-safe, echo/self.md Constraint 1), but
        # the seed now flows through the AyoAI server (Constraint 2). On
        # session-open failure echo MUST abort the play, never fall back to a
        # non-AyoAI path (mission-fail) — identical to the live branch below.
        try:
            logger.info(
                f"Opening AyoAI session for solver-v2 (ayoServerKey={card_id}, "
                f"ayoEnvironmentKey={env_key})..."
            )
            server_stop.arm(card_id, env_key)
            # g-376-53: the vessel-decided player asks the env server for its
            # frontier core stack through the session-open worldFlags, and for the
            # world ingest of each decided frame (g-376-52; DEV default, see --ingest-world).
            session_world_flags: list[str] | None = None
            if args.vessel_decides:
                from port_streaming_client import vessel_world_flags

                session_world_flags = vessel_world_flags(ingest_world=args.ingest_world)
                logger.info(f"Session worldFlags for the vessel decider: {session_world_flags}")
            ayoai_session = open_ayoai_session(
                card_id,
                env_key=env_key,
                world_flags=session_world_flags,
                startup_batches=startup_batches,
                env_config=startup_env_config,
                required_characters=startup_required_characters,
            )
            logger.info(
                f"AyoAI session OPEN (solver-v2): "
                f"hostname={ayoai_session.ayoai_hostname} "
                f"streaming_url={ayoai_session.streaming_url} "
                f"attempts={ayoai_session.attempts} "
                f"elapsed_s={ayoai_session.elapsed_s}"
            )
            streaming_url = ayoai_session.streaming_url
        except AyoaiSessionError as e:
            logger.error(
                f"AyoAI session OPEN FAILED (solver-v2) — aborting play: {e}"
            )
            # Close the scorecard so ARC accounting stays clean (mirrors the
            # live branch's abort).
            try:
                session.post(
                    f"{ROOT_URL}/api/scorecard/close",
                    json={"card_id": card_id},
                    timeout=10,
                )
            except requests.exceptions.RequestException:
                logger.exception(
                    "scorecard close also failed after session-open abort"
                )
            return EXIT_AYOAI_SESSION_OPEN
    elif args.mock_url:
        logger.info(
            f"Mock mode: routing decisions through {args.mock_url} "
            f"(--mock-url set, skipping live AyoAI session-open)"
        )
        streaming_url = args.mock_url
    else:
        try:
            logger.info(
                f"Opening AyoAI session (ayoServerKey={card_id}, "
                f"ayoEnvironmentKey={env_key})..."
            )
            server_stop.arm(card_id, env_key)
            ayoai_session = open_ayoai_session(
                card_id,
                env_key=env_key,
                startup_batches=startup_batches,
                env_config=startup_env_config,
                required_characters=startup_required_characters,
            )
            logger.info(
                f"AyoAI session OPEN: hostname={ayoai_session.ayoai_hostname} "
                f"streaming_url={ayoai_session.streaming_url} "
                f"attempts={ayoai_session.attempts} "
                f"elapsed_s={ayoai_session.elapsed_s}"
            )
            streaming_url = ayoai_session.streaming_url
        except AyoaiSessionError as e:
            # Per echo/self.md "When the streaming contract breaks at runtime
            # THEN abort the play and surface as Investigate (do NOT fall back
            # to a non-AyoAI path; that bypasses the framework and is mission-
            # fail)". Echo MUST NOT run the action loop without AyoAI routing.
            logger.error(f"AyoAI session OPEN FAILED — aborting play: {e}")
            # Close the scorecard so ARC accounting stays clean.
            try:
                session.post(
                    f"{ROOT_URL}/api/scorecard/close",
                    json={"card_id": card_id},
                    timeout=10,
                )
            except requests.exceptions.RequestException:
                logger.exception("scorecard close also failed after session-open abort")
            return EXIT_AYOAI_SESSION_OPEN

    # g-315-15 + g-315-17: instantiate the streaming decision client.
    # g-315-115: when --use-solver-v0 is set, swap in SolverV0StreamingAdapter
    # at this site so run_game_loop() targets the local solver via the
    # same per-tick contract.
    # Replaces the choose_random_action() stub at the call site below.
    # AYOAI_API_KEY may be empty for mock mode (the mock ignores the header).
    # arc_game_id passes args.game so each unit's `arc_game_id` attribute
    # carries the canonical value (integration-design.md §3.2).
    # g-315-134-a: declare the union so each decision-source branch (v0 adapter
    # / v2 adapter / live+mock AyoaiStreamingClient) type-checks against one
    # variable instead of inferring the first branch's concrete type.
    streaming_client: (
        SolverV0StreamingAdapter
        | SolverV2StreamingAdapter
        | PortStreamingClient
        | RandomStreamingAdapter
        | AyoaiStreamingClient
        | ServedTreeStreamingAdapter
    )
    if args.use_solver_v0:
        streaming_client = SolverV0StreamingAdapter(
            ayo_server_key=card_id,
            arc_game_id=args.game,
        )
    elif args.random:
        # g-315-316: uniform-random baseline. No server key, no seed provider --
        # RandomStreamingAdapter samples locally from available_actions.
        streaming_client = RandomStreamingAdapter(arc_game_id=args.game)
    elif args.use_solver_v2:
        # g-315-154: inject the live BitNet seed provider built from the AyoAI
        # session opened above. The seed endpoint shares the streaming host:port
        # (path /ArcEpisodeSeed, alpha's g-315-156 contract); derive it from
        # ayoai_session.streaming_url so the host:port has a single source of
        # truth (no duplicated port literal). AYOAI_API_KEY authenticates it
        # (same AYOAI-API-KEY header as the streaming UPDATE). Site 1 guarantees
        # ayoai_session is set here (or the play already aborted); the
        # None-guard keeps the adapter on its default oracle as a defensive
        # fallback rather than crashing on an unexpected None.
        v2_seed_provider: SeedProvider | None = build_v2_seed_provider(
            ayoai_session,
            resolve_api_key(),
            oracle_fallback=args.seed_oracle_fallback,
        )
        if v2_seed_provider is not None:
            # Endpoint host:port is in the session-open log line above; this
            # confirms the live seed source replaced the in-process oracle.
            logger.info(
                "Solver-v2 seed source: live BitNetSeedProvider "
                "(POST /ArcEpisodeSeed)%s",
                (
                    " + oracle-fallback ON (g-355-15: a degraded seed returns the "
                    "oracle's trusted prior, not unknown/0.0)"
                    if args.seed_oracle_fallback
                    else ""
                ),
            )
        # g-355-13: optional v3 refiner arm. Wraps the v2 seed in the cross-
        # episode RefinerSeedProvider (strict-superset: an empty library is
        # byte-identical to --use-solver-v2). Only wraps a real inner; a None
        # inner (no session) stays None so the adapter keeps its oracle.
        seed_provider_for_adapter: SeedProvider | None = v2_seed_provider
        if args.use_refiner:
            refined = build_v3_refiner_seed_provider(v2_seed_provider)
            if refined is not None:
                lib_path = default_library_path()
                lib_size = len(SkillLibrary.load(lib_path))
                logger.info(
                    "Solver-v3 refiner arm ENABLED: wrapping v2 seed with a "
                    "SkillLibrary(%d skill(s)) from %s (strict-superset; an "
                    "empty library is byte-identical to --use-solver-v2)",
                    lib_size,
                    lib_path,
                )
                seed_provider_for_adapter = refined
            else:
                logger.info(
                    "--use-refiner requested but the inner v2 seed is None (no "
                    "session); refiner not applied — adapter keeps its oracle."
                )
        if args.use_port_client:
            # g-376-30: same session, and the port decides every move
            # (design/g-376-30-route.md). The port does not read the session seed.
            # g-376-40: the session URL lets it report each frame to the session.
            # g-376-53: --vessel-decides hands every move to the session's vessel,
            # the default since g-376-57 (OB-31); the port decides only under --oracle.
            import port_streaming_client

            streaming_client = port_streaming_client.PortStreamingClient(
                streaming_url=streaming_url,
                ayo_server_key=card_id,
                arc_game_id=args.game,
                api_key=resolve_api_key() if not args.mock_url else "",
                decider=(
                    port_streaming_client.DECIDER_VESSEL
                    if args.vessel_decides
                    else port_streaming_client.DECIDER_PORT
                ),
                unit_wire_scope=unit_wire_scope,
            )
        else:
            streaming_client = SolverV2StreamingAdapter(
                ayo_server_key=card_id,
                arc_game_id=args.game,
                seed_provider=seed_provider_for_adapter,
                use_state_graph=args.state_graph,
                config_prior=args.config_prior,
                frontier_nav=args.click_frontier_nav,
                salience_priority=args.click_salience_priority,
                effect_salience_priority=args.click_effect_salience_priority,
                action_value_store=args.action_value_store,
                novel_tie_conditioning=args.novel_tie_conditioning,
                novel_tie_episode_varying=args.novel_tie_episode_varying,
                frontier_coordination=args.frontier_coordination,
                corridor_penalty=args.corridor_penalty,
            )
        # g-315-445: opt-in v4 synthesized-model arm + reward-state win-recognizer.
        # OFF by default (strict-superset floor: an empty recognizer -> never-goal
        # -> v3, byte-identical to plain --use-solver-v2). Enable for the live
        # v2-vs-v4 A/B (design/v4-goal-predicate-win-bridge.md §5/§6). The adapter
        # defaults the goal_predicate to its internal reward recognizer, so no
        # predicate needs threading here -- just enable the arm.
        if os.environ.get("SOLVER_V2_V4_ARM", "").strip().lower() in (
            "1",
            "true",
            "on",
            "yes",
        ):
            from primitives.v4_arm import V4Arm
            from primitives.world_model_synthesizer import (
                make_world_model_synthesizer,
            )

            v4_history_k = int(os.environ.get("SOLVER_V2_V4_HISTORY_K", "3"))
            v4_goal_predicate = None

            # g-315-470: opt-in exploration-target predicate from recorded ls20
            # frames (increment VI zero-positive regime). OFF by default -- when
            # absent the adapter's internal reward-state recognizer is used
            # (unchanged behavior). Enable for the live ls20 A/B that threads
            # the synthesized structural-tail predicate.
            if os.environ.get("SOLVER_V2_V4_EXPLORATION", "").strip().lower() in (
                "1",
                "true",
                "on",
                "yes",
            ):
                from analysis.ls20_exploration import (
                    build_ls20_exploration_predicate,
                )

                # g-315-473: opt-in LLM semantic-prior win-condition arm. When
                # SOLVER_V2_V4_LLM is set, inject LLMHypothesizer so the
                # zero-positive regime evaluates the LLM's semantic proposal
                # against the structural-tail candidates. OFF by default ->
                # hypothesizer=None -> pure structural-tail (byte-identical to
                # the g-315-470 exploration path). The arm reads
                # ANTHROPIC_API_KEY from the environment via the anthropic SDK
                # (source /opt/ayoai-mind/.env.local before launch); it degrades
                # gracefully to a safe default if the SDK or key is absent.
                v4_hypothesizer = None
                if os.environ.get("SOLVER_V2_V4_LLM", "").strip().lower() in (
                    "1",
                    "true",
                    "on",
                    "yes",
                ):
                    from analysis.win_condition_llm import LLMHypothesizer

                    v4_hypothesizer = LLMHypothesizer()

                v4_goal_predicate = build_ls20_exploration_predicate(
                    history_k=v4_history_k,
                    hypothesizer=v4_hypothesizer,
                )
                # guard-1208: log WHICH arm answered (the name, never the key).
                logger.info(
                    "[v4-exploration] threading synthesized ls20 exploration "
                    "predicate (arm=%s)",
                    "llm-semantic-prior"
                    if v4_hypothesizer is not None
                    else "structural-tail",
                )

            # g-315-500: opt-in synthesizer selector. Default "v0" = the
            # TableSynthesizer memorize-floor -- byte-identical to the prior
            # hardcode, so the SOLVER_V2_V4_ARM strict-superset floor (L1019-1024)
            # still holds when the arm is enabled with the default synth. g-315-499
            # found production pinned to v0; "v2" (SlotwiseModalSynthesizer) is the
            # deploy win -- CONTEXT-FREE, +37% over the floor at 1-step, and it holds
            # ABOVE the v0 table at every rollout depth up to the horizon=4 the
            # planner searches (rollout v2 0.199/0.126/0.128 vs table
            # 0.168/0.090/0.106 at steps 1/2/3), with honest-degradation so it is
            # NEVER below v0. The ARC object layout (r,c,wN,wE,wS,wW) is supplied
            # HERE at the composition root; primitives/ stays env-agnostic (self.md
            # gate 3). v0/v2 ignore the layout -- only v3 uses it.
            v4_synth = make_world_model_synthesizer(
                os.environ.get("SOLVER_V2_V4_SYNTH", "v0"),
                period=6,
                dynamic=(0, 1),
                context=(2, 3, 4, 5),
            )
            v4_horizon = int(os.environ.get("SOLVER_V2_V4_HORIZON", "4"))
            # g-315-538: UNCONDITIONAL construction marker. Before this line the
            # whole SOLVER_V2_V4_ARM block emitted exactly ONE logger call -- the
            # [v4-exploration] line above -- and that one sits inside the NESTED
            # exploration opt-in. So enabling the arm ALONE produced a run with
            # zero markers: decided_by reads solver-v2 for every action and
            # nothing in the log, the metrics line, or the recording separates
            # arm-on from arm-off. That is not merely a thin log; it makes any
            # arm-on/arm-off A/B UNFALSIFIABLE, because --solver-name writes its
            # value into the recording FILENAME whether or not the arm did
            # anything, so the artifact asserts provenance the run cannot
            # support (measured g-315-537: two live ls20-9607627b sessions, the
            # arm-on run indistinguishable from arm-off).
            # guard-1208: log WHICH arm answered -- names and selectors only,
            # never an env VALUE that could carry a secret.
            logger.info(
                "[v4-arm] enabled: synth=%s horizon=%d history_k=%d "
                "goal_predicate=%s",
                os.environ.get("SOLVER_V2_V4_SYNTH", "v0"),
                v4_horizon,
                v4_history_k,
                "synthesized-exploration"
                if v4_goal_predicate is not None
                else "adapter-internal-reward-recognizer",
            )
            # main() refuses SOLVER_V2_V4_ARM with --use-port-client.
            assert isinstance(streaming_client, SolverV2StreamingAdapter)
            streaming_client.set_v4_arm(
                V4Arm(
                    v4_synth,
                    horizon=v4_horizon,
                ),
                goal_predicate=v4_goal_predicate,
                history_k=v4_history_k,
            )
        # g-376-09: opt-in theory step (design/theory-step.md). OFF by default. The
        # smallest model writes the game's rules and a win guess as code between
        # moves; plain code checks them and picks every move. Every call goes
        # through spend_meter (reads ANTHROPIC_API_KEY from the environment by the
        # SDK's own lookup). Measures go to a run directory outside the repo.
        if theory_arm_on:
            import spend_meter
            from adapters.arc_theory import THEORY_MODEL, make_theory_arm
            from primitives.theory_arm import ArmConfig

            arm_config = (
                None
                if theory_win_share is None
                else ArmConfig(win_test_share=theory_win_share)
            )

            theory_run_id = f"theory-{args.game}-{int(time.time())}"
            theory_dir = (
                Path(
                    os.environ.get(
                        "ARC_THEORY_RUN_DIR",
                        str(Path.home() / ".ayoai-arc" / "theory-runs"),
                    )
                )
                / theory_run_id
            )
            theory_client = spend_meter.metered_anthropic(
                game_id=args.game, run_id=theory_run_id
            )
            logger.info(
                "[theory-arm] enabled: model=%s run_dir=%s win_test_share=%s",
                THEORY_MODEL,
                theory_dir,
                "default" if arm_config is None else arm_config.win_test_share,
            )
            streaming_client.set_theory_arm(
                lambda grid: make_theory_arm(
                    grid,
                    client=theory_client,
                    game_key=args.game,
                    run_id=theory_run_id,
                    run_dir=theory_dir,
                    config=arm_config,
                )
            )
    else:
        # streaming_url is resolved by this point (live: ayoai_session.streaming_url;
        # mock: args.mock_url). The assert makes that invariant explicit and
        # narrows str | None -> str for the constructor (fails loud if a future
        # branch ever reaches here without resolving a URL).
        assert streaming_url is not None
        streaming_client = AyoaiStreamingClient(
            streaming_url=streaming_url,
            ayo_server_key=card_id,
            arc_game_id=args.game,
            api_key=resolve_api_key() if not args.mock_url else "",
        )
        if args.execute_tree:
            streaming_client = ServedTreeStreamingAdapter(streaming_client)

    # g-315-96: warm DNS for live mode only. Closes the CNAME-propagation
    # window between Lambda READY and first send_add (alpha's g-315-95
    # analysis identified this as a transient lag on dynamic vanity hostnames
    # ec2-X-Y-Z-W.ayoai.com). Mock mode targets localhost / 127.0.0.1, which
    # never needs resolution retry — skip to keep tests fast and deterministic.
    if ayoai_session is not None:
        try:
            resolved_host = streaming_client.warm_dns()
            logger.info(
                "DNS warm-up: streaming hostname=%s resolved", resolved_host
            )
        except AyoaiStreamingDnsError as exc:
            logger.error(
                "DNS warm-up FAILED — aborting play before first send_add: %s", exc
            )
            streaming_client.close()
            return EXIT_AYOAI_STREAMING

    # Setup recorder if requested. Prefix encodes game.solver.level so
    # recordings are self-describing — matches recorder.get_prefix
    # docstring (game.solver.level.guid.recording.jsonl). g-315-44 cutover
    # from 2-segment {game}.{mock|ayoai} to 3-segment form; CLI args
    # --solver-name and --level default-derive from --mock-url + "0" to
    # preserve existing call sites that pass only --game / --mock-url.
    recorder = None
    if args.record:
        solver_name = args.solver_name or (
            "solver-v0" if args.use_solver_v0
            else "vessel" if args.vessel_decides
            else "port" if args.use_port_client
            else "solver-v2" if args.use_solver_v2
            else "random" if args.random
            else "mock" if args.mock_url
            else "ayoai"
        )
        prefix = f"{artifact_label}.{solver_name}.{args.level}"
        recorder = Recorder(prefix=prefix, guid=run_guid)
        logger.info(f"Recording to: {recorder.filename}")
        # Record the session-open evidence (or mock-URL bind) as the first
        # entry — preserves g-315-03 outcome 3 for live mode, documents
        # the mock-bind for mock mode.
        if ayoai_session is not None:
            recorder.record({
                "kind": "ayoai_session_open",
                "lane": ayoai_session.lane,
                "ayo_server_key": ayoai_session.ayo_server_key,
                "ayo_environment_key": ayoai_session.ayo_environment_key,
                "ayoai_hostname": ayoai_session.ayoai_hostname,
                "streaming_url": ayoai_session.streaming_url,
                "env_server_url": ayoai_session.env_server_url,
                "attempts": ayoai_session.attempts,
                "elapsed_s": ayoai_session.elapsed_s,
                "status_log": ayoai_session.status_log,
            })
        else:
            # g-315-211: note text reflects the ACTUAL reason ayoai_session is
            # None. --use-solver-v0 routes decisions locally (no live session
            # by design) — distinct from --mock-url (mock streaming). The prior
            # single "--mock-url set" text mislabeled the v0 case and caused the
            # scorecard-key conflation (the v0 plays' ayo_server_key was read as
            # an ARC card_id). kind kept stable for downstream recording parsers.
            if args.use_solver_v0:
                _open_note = (
                    "no live AyoAI session-open: --use-solver-v0 routes "
                    "decisions locally via SolverV0StreamingAdapter (by design)"
                )
            elif args.mock_url:
                _open_note = (
                    "live AyoAI session-open skipped (--mock-url set); "
                    "g-315-04 outcome 2 (live recording) still gated by g-315-11"
                )
            else:
                _open_note = "no live AyoAI session-open (ayoai_session is None)"
            recorder.record({
                "kind": "ayoai_session_open_mocked",
                "ayo_server_key": card_id,
                "ayo_environment_key": env_key,
                "streaming_url": streaming_url,
                "note": _open_note,
            })

    # Game loop variables
    # CLI-overridable (g-315-253). Defaults to action_budget.DEFAULT_ACTION_BUDGET
    # (g-376-05); a lower --max-actions is for short smoke runs.
    MAX_ACTIONS = args.max_actions

    logger.info(f"Starting game loop for: {args.game}")

    # Game loop extracted to run_game_loop() in g-315-22 so the
    # §3.4 ADD/UPDATE/DELETE lifecycle wire-in is testable in isolation.
    # action_sender wraps send_action so the helper has no requests.Session
    # coupling — the live API call still happens inside the closure.
    def _action_sender(
        action: GameAction,
        guid: str | None,
        x: int | None,
        y: int | None,
    ) -> FrameData | None:
        return send_action(
            session, args.game, card_id, action, guid, x=x, y=y,
        )

    # Multi-episode harness (g-315-266, g-376-254): run_episodes() plays
    # args.episodes episodes through the SAME streaming_client and stops at the
    # first abort. The scorecard (opened above) stays open across all episodes and
    # closes once below, an aborted run included.
    _episodes = max(1, args.episodes)
    action_counter, elapsed, play_exit_code = run_episodes(
        streaming_client,
        _action_sender,
        episodes=_episodes,
        recorder=recorder,
        max_actions=MAX_ACTIONS,
        game_id=args.game,
        log=logger,
    )

    # Log final stats
    fps = action_counter / elapsed if elapsed > 0 else 0
    logger.info(
        f"Exiting: agent reached {action_counter} actions, "
        f"took {elapsed:.1f} seconds ({fps:.2f} average fps)"
    )

    # g-315-282: structured per-run metrics line for the AEVS efficiency 2x2
    # runner (analysis/aevs_2x2_runner.py). Machine-parseable counterpart to the
    # human "[episode ..]" logs above: the runner greps "[ARC-METRICS]" and feeds
    # recording_path to analysis/aevs_efficiency_metrics.extract_run_metrics for
    # post-hoc coverage extraction (the LIVE recording is the closed-loop source,
    # rb-2454 — NOT offline replay). Additive + decision-source-agnostic; emitted
    # unconditionally (recording_path is null when --record was not passed).
    logger.info(
        "[ARC-METRICS] "
        + json.dumps(
            {
                "tag": "arc-metrics",
                "game": args.game,
                "aevs": bool(getattr(args, "action_value_store", False)),
                "novel_tie": bool(getattr(args, "novel_tie_conditioning", False)),
                "novel_tie_ep": bool(getattr(args, "novel_tie_episode_varying", False)),
                "frontier_coord": bool(getattr(args, "frontier_coordination", False)),
                "corridor_penalty": bool(getattr(args, "corridor_penalty", False)),
                "episodes": _episodes,
                "ticks": action_counter,
                "elapsed_s": round(elapsed, 2),
                "recording_path": recorder.filename if recorder else None,
            }
        )
    )

    # Close scorecard. Its response is logged as returned: the Scorecard model
    # reads the pre-0.9 `cards` shape, so its dump of today's payload was all zeros.
    r = read_scorecard_then_close(session, card_id)

    if r.status_code == 200:
        try:
            log_scorecard("SCORECARD REPORT (close response)", r.json())
        except ValueError as e:
            logger.error(f"Failed to parse scorecard report: {e}")
    else:
        logger.error(f"Failed to close scorecard: {r.status_code} - {r.text[:200]}")

    # Provide web link to scorecard
    scorecard_url = f"{ROOT_URL}/scorecards/{card_id}"
    logger.info(f"View your scorecard online: {scorecard_url}")

    # Close session (HTTP) and the AyoAI streaming client
    session.close()
    try:
        streaming_client.close()
    except Exception:
        logger.exception("streaming client close failed (non-fatal)")

    return play_exit_code


def main() -> int:
    """Run one ARC game session. Returns a process exit code (see EXIT_* above).

    Every early return is a FAILURE path and returns a non-zero code; the
    successful path falls through to `return EXIT_OK` at the end. Note that
    "successful" means the game loop ran to completion — a score of 0 is a
    legitimate 0-exit outcome, since losing is not an error.

    However the play ends, the AyoAI server it opened is stopped (g-376-39).
    """
    server_stop = RunServerStop()
    try:
        return _play(server_stop)
    finally:
        server_stop.fire()


if __name__ == "__main__":
    os.environ["TESTING"] = "False"
    sys.exit(main())
