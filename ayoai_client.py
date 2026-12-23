"""AyoAI Environment Server client for ARC-AGI-3.

Python analog of `SendUpdate.server.lua` (Ayoai-Roblox-Integration). Owns the
session-open handshake: given an ayoServerKey + ayoEnvironmentKey, polls
`GetStreamingUrlAndStatus` until the AyoAI Environment Server reports
`isStreamingReady=true`, then returns the resolved streaming URL.

Mirrors the Roblox readiness poll at SendUpdate.server.lua:130-249:
- Same Lambda: https://api.ayoai.com/httpV1/GetStreamingUrlAndStatus
- Same payload: {ayoServerKey, ayoEnvironmentKey}
- Same header: AYOAI-API-KEY
- Same status semantics: response.status in {success, fail};
  success.data.isStreamingReady is the readiness gate
- Same progressive log intervals: 1, 5, 10, 20, 30, 45, 60 attempts
- A higher cap on attempts than Roblox's 90: see DEFAULT_MAX_ATTEMPTS

ARC-specific bindings:
- ayoServerKey  = ARC scorecard card_id (per-session, from /api/scorecard/open)
- ayoEnvironmentKey = "arc-agi-3" (registered by g-315-02; see
  Ayoai-ARC-AGI-3-Integration/design/integration-design.md Part 9)
- AYOAI-API-KEY = AYOAI_API_KEY env var, falling back to AYO_OPERATOR_KEY
  (the fleet's actual value; both separate from ARC_API_KEY)

Scope owner: g-315-03 (game-server analog — session open + readiness poll +
evidence capture). The downstream streaming client (state encoding,
ADD/UPDATE/DELETE ops, decision response parse) lives in g-315-04 onward.
This module deliberately stops at "session is open + streaming URL captured."
"""

from __future__ import annotations

import logging
import os
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import quote

import requests

logger = logging.getLogger(__name__)

# Resolution endpoint owned by GetStreamingUrlAndStatus Lambda. Verbatim from
# Ayoai-Roblox-Integration/.../SendUpdate.server.lua:171. Do not interpolate
# a different hostname here — port :8686 hosts the env-server's ReportApi, NOT
# an env-key router (corrected in g-315-02, see guard-572).
RESOLUTION_URL = "https://api.ayoai.com/httpV1/GetStreamingUrlAndStatus"

# Cold-start entry point — same Lambda Roblox uses (SyncEnvironment.server.lua:152),
# unified by g-315-47 corrective refactor. We POST {ayoServerKey,
# ayoEnvironmentKey, client_type:"arc"} once to initiate; Collect then triggers
# AssignAyoEnvironmentServerInstance → StartAyoServerEnvironment fallback. The
# subsequent RESOLUTION_URL polling reflects readiness state.
COLD_START_URL = "https://api.ayoai.com/httpV1/CollectAyoEnvironmentInBatchesOnStartUp"

# client_type sent on the cold-start POST. Maps to the non-roblox branch in
# the Collect Lambda (env must be DDB-registered + EFS-pre-baked).
CLIENT_TYPE_ARC = "arc"

# The error_code in the body of the 409 Collect answers when an environment has no pre-bake (g-376-382).
# No server is started and none will be, so a readiness poll can only run out its budget. Collect's other
# 409s (startup_in_flight, a 409 with no code) are the duplicate-start answers the poll adjudicates.
ERROR_CODE_PREBAKE_MISSING = "env_prebake_missing"

# The DEV lane (g-376-10-b, grant-015). AYOAI_LANE=dev opens the session through
# the SdlcPlane=dev launch chain: both calls go to the /dev stage, and the cold
# start asks for the dev jar. The two go together: a dev-route launch without
# ayoaiServerVersion boots the PROD jar (measured g-370-04), and only the dev jar
# has routes that are not yet promoted. Unset or
# "prod" keeps the prod URLs and payload above, byte for byte.
DEV_COLD_START_URL = "https://api.ayoai.com/httpV1/dev/CollectAyoEnvironmentInBatchesOnStartUp"
DEV_RESOLUTION_URL = "https://api.ayoai.com/httpV1/dev/GetStreamingUrlAndStatus"
DEV_SERVER_VERSION = "dev"


@dataclass(frozen=True)
class AyoaiLane:
    """Where a session opens: the two Lambda URLs and the jar the cold start asks for."""

    name: str
    cold_start_url: str
    resolution_url: str
    server_version: str | None  # sent as ayoaiServerVersion when set


PROD_LANE = AyoaiLane("prod", COLD_START_URL, RESOLUTION_URL, None)
DEV_LANE = AyoaiLane("dev", DEV_COLD_START_URL, DEV_RESOLUTION_URL, DEV_SERVER_VERSION)

# The lanes that may send the board as startupUnits[] batches (g-376-199). Collect's startupUnits lane
# (CollectAyoEnvironmentInBatchesOnStartUp #82, g-376-197) is on both lanes: dev since 2026-10-17, prod once a
# promotion carried it (lambda_function.py reads byte-identical on origin/main and origin/dev and main's CI is green:
# promotion-lane-probe, 2026-10-27, g-376-204). A lane NOT listed here has a Collect whose non-roblox path (49ff3b9)
# starts the server on the FIRST POST and never reads startupUnits, so a batched cold start would launch a server
# with the first batch's fields only (no worldFlags, no units) and answer every later batch 409. A new lane joins
# this tuple only after the same probe.
STARTUP_UNITS_LANES = ("dev", "prod")


def resolve_lane(lane: str | None = None) -> AyoaiLane:
    """The lane named by ``lane``, else by the AYOAI_LANE env var; prod when unset.

    An unknown name raises rather than falling back to prod, so a mistyped DEV
    run cannot quietly open a prod session.
    """
    name = (lane if lane is not None else os.getenv("AYOAI_LANE", "")).strip().lower()
    if name in ("", "prod"):
        return PROD_LANE
    if name == "dev":
        return DEV_LANE
    raise AyoaiSessionError(f"AYOAI_LANE must be prod or dev, not {name!r}")


def unit_wire_flags(
    startup_units: bool | None,
    unit_updates: bool | None,
    *,
    port_client: bool,
    live_session: bool,
    has_scope: bool,
    lane: str | None = None,
) -> tuple[bool, bool]:
    """The (startup_units, unit_updates) pair a run uses (g-376-204).

    None means the flag was not passed. Then both are on when the lane is in
    STARTUP_UNITS_LANES (the dev and prod lanes) and the run can use the unit wire: the port
    client, a live AyoAI session (not --use-solver-v0, --random or --mock-url) and a
    game id with a key scope. Anything else stays on the operations
    wire. A True or False decides on either lane; a True the run cannot use is refused
    by main.py's own checks. --unit-updates needs --startup-units, so
    --no-startup-units turns the updates off too. lane=None reads AYOAI_LANE.
    """
    usable = resolve_lane(lane).name in STARTUP_UNITS_LANES and port_client and live_session and has_scope
    if startup_units is None:
        startup_units = usable
    if unit_updates is None:
        unit_updates = usable and startup_units
    return startup_units, unit_updates


# Readiness-poll budget (g-376-31). The one-second interval keeps Roblox parity
# (SendUpdate.server.lua:146, :166); the cap no longer does. Roblox's 90
# (SendUpdate.server.lua:140) sat only ~1.4x above an ARC cold start. Measured
# cold opens: READY after 57s / 42 polls (2026-05-22), ~80s / 61 (June, rb-1621),
# 79.5s and 76.8s / 61 (2026-09-24, g-376-06), and one still WARMING when the 90
# polls ran out at 113.4s (~1.26s per poll with the request): exit 3, the card
# never played.
# Giving up early saves little on the AyoAI side: however the run ends, main.py
# stops the server it asked for (stop_ayoai_server, g-376-39). The env server's
# inactivity monitor is only the backstop: nominally STREAM_INACTIVITY_TIMEOUT_S
# (180s), but on DEV on 2026-09-25 an instance outlived its last update by 14m23s
# (alpha, board msg-20260925-194857-alpha-6052). So the costly error is a limit
# that is too LOW: a lost run, and the exam plays each held-out game once, cold. The
# default therefore errs high: 240 polls, ~5 min. That is ~3.8x the typical cold
# start and ~2.6x the slowest seen. The poll rate is unchanged; only the budget
# grew. AYOAI_READY_POLL_ATTEMPTS overrides it, and a bad value falls back here.
DEFAULT_MAX_ATTEMPTS = 240
DEFAULT_RETRY_DELAY_S = 1.0
LOG_INTERVALS = {1, 5, 10, 20, 30, 45, 60}

# Default env key — registered by g-315-02 with taskCount=8.
DEFAULT_ENV_KEY = "arc-agi-3"

# Cold-start resilience (g-315-509). The readiness poll below gets many attempts
# (DEFAULT_MAX_ATTEMPTS), while the cold-start POST that PRECEDES
# it — the call that actually provisions the env-server — was single-shot with
# zero retries. Three consecutive live ls20 runs (2026-07-28, echo) aborted at
# session-open on an identical `ReadTimeout(read timeout=10.0)`; the third came
# after a full 720s rate-limit backoff, which rules out 429 throttling and makes
# it a transport failure. Exit code was 0 on all three (the abort is logged, not
# raised), so they read as successful runs.
#
# Scope note: this fixes the ASYMMETRY, which is established by reading the code.
#
# The default is ALSO measured, not guessed. Observed 2026-07-28 on a live ls20
# run: the HTTP 200 provisioning path took 14.5s end-to-end (session-open
# 16:14:38.474 -> "Cold-start initiated" 16:14:52.991, invocation_type=warm_pool).
# That is ABOVE the former 10.0 default, which is why three consecutive live runs
# died at `ReadTimeout(read timeout=10.0)`.
#
# Retry alone does NOT rescue this: every attempt inherits the same timeout, so a
# systematically-slow endpoint just fails N times instead of once. The timeout
# floor and the retry are complementary — retry covers transient transport blips,
# this default covers steady-state provisioning latency. 30s is ~2x the observed
# warm_pool figure, leaving headroom for a cold pool (which has no measurement
# yet), and is still far below the readiness poll's own budget that follows it.
DEFAULT_HTTP_TIMEOUT_S = 30.0
COLD_START_MAX_ATTEMPTS = 4
COLD_START_RETRY_DELAY_S = 2.0
COLD_START_RETRY_DELAY_CAP_S = 16.0


def _env_float(name: str, default: float) -> float:
    """Read a positive float from env; fall back to `default` on absent/garbage.

    Fail-safe by construction: a malformed override must never break
    session-open, so anything unparseable or non-positive yields the default.
    """
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        val = float(raw.strip())
    except ValueError:
        logger.warning("%s=%r is not a number — using default %s", name, raw, default)
        return default
    if val <= 0:
        logger.warning("%s=%r must be > 0 — using default %s", name, raw, default)
        return default
    return val


def _env_int(name: str, default: int) -> int:
    """Read a positive int from env; fall back to `default` on absent/garbage."""
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        val = int(raw.strip())
    except ValueError:
        logger.warning("%s=%r is not an integer — using default %s", name, raw, default)
        return default
    if val < 1:
        logger.warning("%s=%r must be >= 1 — using default %s", name, raw, default)
        return default
    return val


class AyoaiSessionError(Exception):
    """Raised when the AyoAI session cannot be opened (terminal failure)."""


class AyoaiTimeoutError(AyoaiSessionError):
    """Polling exhausted max_attempts without reaching isStreamingReady."""


class AyoaiApiError(AyoaiSessionError):
    """Lambda returned a non-success status (status='fail' or HTTP error)."""


@dataclass
class AyoaiSessionInfo:
    """Captured evidence from a successful session-open poll."""

    ayo_server_key: str  # echoes the ARC card_id used as server-key
    ayo_environment_key: str  # "arc-agi-3" in practice
    ayoai_hostname: str  # e.g. "ec2-...-compute-1.amazonaws.com"
    streaming_url: str  # f"https://{hostname}:8787/AyoStreamingUpdates"
    env_server_url: str  # f"https://{hostname}:8686" (ReportApi root)
    attempts: int  # number of poll attempts to reach READY
    elapsed_s: float  # wall-clock seconds from first call to READY
    status_log: list[dict[str, Any]] = field(default_factory=list)
    # status_log entries: {"t": elapsed_s, "attempt": n, "status": "STARTING"|...}
    lane: str = "prod"  # the AyoaiLane the session opened through


def _build_streaming_url(hostname: str) -> str:
    """Mirrors SendUpdate.server.lua:236 verbatim."""
    return f"https://{hostname}:8787/AyoStreamingUpdates"


def _build_env_server_url(hostname: str) -> str:
    """Mirrors SendUpdate.server.lua:245 verbatim (ReportApi root, port 8686)."""
    return f"https://{hostname}:8686"


def _post_cold_start(
    card_id: str,
    cold_start_url: str,
    headers: dict[str, str],
    payload: dict[str, Any],
    sess: requests.Session,
    http_timeout_s: float,
) -> requests.Response:
    """POST one cold-start request to Collect, retrying TRANSPORT failures only (g-315-509).

    Every HTTP response is returned for the caller to decide on. Raises AyoaiApiError when no attempt
    got a response.
    """
    max_attempts = _env_int("AYOAI_COLD_START_ATTEMPTS", COLD_START_MAX_ATTEMPTS)
    base_delay = _env_float("AYOAI_COLD_START_RETRY_DELAY_S", COLD_START_RETRY_DELAY_S)
    r = None
    last_exc: Exception | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            r = sess.post(
                cold_start_url, headers=headers, json=payload, timeout=http_timeout_s
            )
            break
        except requests.exceptions.RequestException as e:
            last_exc = e
            if attempt >= max_attempts:
                break
            delay = min(base_delay * (2 ** (attempt - 1)), COLD_START_RETRY_DELAY_CAP_S)
            logger.warning(
                "Cold-start POST transport failure for ayoServerKey=%s "
                "(attempt %d/%d, timeout=%.1fs): %r — retrying in %.1fs",
                card_id,
                attempt,
                max_attempts,
                http_timeout_s,
                e,
                delay,
            )
            time.sleep(delay)
    if r is None:
        raise AyoaiApiError(
            f"Cold-start request to Collect failed (transport) after "
            f"{max_attempts} attempt(s) at timeout={http_timeout_s}s: {last_exc!r}"
        ) from last_exc
    return r


def _raise_if_prebake_missing(r: requests.Response, card_id: str, env_key: str) -> None:
    """Raise AyoaiApiError when a 409 from Collect carries error_code env_prebake_missing (g-376-382).

    That 409 is not the duplicate-start answer its status suggests: Collect started nothing and will not
    until an operator registers the environment, so the readiness poll the caller would fall back to can
    only run out its budget and report a timeout in place of the cause. A 409 with no readable body, a
    body that is not an object, and a code that is absent or any other value return, and the caller's
    duplicate-start handling stands. The text names the environment and leaves out the body: Collect's
    message carries an internal path.
    """
    try:
        body = r.json()
    except ValueError:
        return
    if isinstance(body, dict) and body.get("error_code") == ERROR_CODE_PREBAKE_MISSING:
        raise AyoaiApiError(
            f"Cold-start request to Collect was refused (HTTP 409, {ERROR_CODE_PREBAKE_MISSING}): "
            f"environment {env_key!r} is not pre-baked, so no server will start for "
            f"ayoServerKey={card_id}; an operator has to register the environment first"
        )


def _send_startup_batch(
    number: int,
    total: int,
    payload: dict[str, Any],
    headers: dict[str, str],
    sess: requests.Session,
    http_timeout_s: float,
    lane: AyoaiLane,
) -> bool:
    """POST one startupUnits batch that is NOT the last (g-376-199); True once Collect has saved it.

    Collect answers a saved batch HTTP 200 {"status": "success", "batch_count": N} and starts nothing.
    A repeated batch is saved again and leaves the tree unchanged (g-376-197), so the transport retry of
    _post_cold_start is safe here. False on 409: a server was already started for this key, so further
    batches would only be refused and the readiness poll adjudicates, as for the last batch. A 409 coded
    env_prebake_missing is the exception: no server is started, so it raises (g-376-382).

    Raises AyoaiApiError on any other answer, 504 included: a save the caller gave up on may or may not
    have landed, and the server would start on a world with units missing. A 200 that is not "success"
    means Collect started the server before the last batch (an older Collect, which would ignore the
    units), so the run stops here and not after a 5-minute readiness poll of a server that lacks them.
    """
    card_id = payload["ayoServerKey"]
    r = _post_cold_start(card_id, lane.cold_start_url, headers, payload, sess, http_timeout_s)
    if r.status_code == 200:
        try:
            body = r.json()
        except ValueError:
            body = None
        answer = body.get("status") if isinstance(body, dict) else None
        if answer != "success":
            raise AyoaiApiError(
                f"Cold-start batch {number} of {total} to Collect was answered {answer!r}, not 'success': "
                f"the server may have started before the last batch, so its units are incomplete: {body}"
            )
        logger.info(
            "Cold-start batch %d of %d saved for ayoServerKey=%s (%d unit(s), lane=%s): %s",
            number, total, card_id, len(payload["startupUnits"]), lane.name, body,
        )
        return True
    if r.status_code == 409:
        _raise_if_prebake_missing(r, card_id, payload["ayoEnvironmentKey"])
        logger.info(
            "Cold-start already initiated for ayoServerKey=%s (HTTP 409 on batch %d of %d); "
            "proceeding to readiness poll",
            card_id, number, total,
        )
        return False
    try:
        body_text = r.text[:500]
    except Exception:
        body_text = "<unreadable>"
    raise AyoaiApiError(
        f"Cold-start batch {number} of {total} to Collect failed (HTTP {r.status_code}): {body_text}"
    )


def _initiate_cold_start(
    card_id: str,
    env_key: str,
    api_key: str,
    sess: requests.Session,
    http_timeout_s: float,
    *,
    lane: AyoaiLane = PROD_LANE,
    world_flags: list[str] | None = None,
    startup_batches: Sequence[Sequence[Mapping[str, Any]]] | None = None,
    env_config: Mapping[str, Any] | None = None,
) -> dict[str, Any] | None:
    """POST to Collect with client_type='arc' to start the AyoAI server.

    Idempotent w.r.t. server-side state: 409 (duplicate startup) is treated
    as success — the cold-start may have already been initiated by a prior
    process for the same `card_id`, and the subsequent readiness poll
    captures the current state regardless. A 409 whose body error_code is
    env_prebake_missing is the exception (g-376-382): no server starts and none will, so it is
    terminal. A 504 is the gateway giving up, not Collect's answer, so the poll decides there
    too (g-335-911), except on a batch that is not the last, where it is terminal. All other
    non-200 responses are terminal (env not registered, auth failure).

    Args:
        card_id: ARC scorecard card_id (used as ayoServerKey).
        env_key: AyoAI environment key (e.g. "arc-agi-3").
        api_key: AYOAI-API-KEY value.
        sess: requests.Session for the POST.
        http_timeout_s: Per-request timeout.
        lane: Where to POST, and which jar to ask for (see AyoaiLane).
        world_flags: Env flags for the server process, sent as ``worldFlags``
            (g-376-53). Collect accepts only its allowlist and cold-starts every
            flagged launch; StartAyoServerEnvironment writes ``<FLAG>=true`` into
            the server's env file. None or empty sends no field.
        startup_batches: The environment as AyoaiV1 startupUnits[] batches, parents
            before descendants (g-376-199, spec_units.split_batches). Each batch but the
            last is POSTed alone with isLastBatch false and only saves; the last carries
            isLastBatch true, ``env_config`` and ``world_flags``, and starts the server
            exactly as a request without batches does. None or empty sends no units.
        env_config: The spec's envConfig (gravity), sent with the last batch.

    Returns:
        Parsed response body dict on 200 (with status, server_key,
        instance_id, invocation_type), or None when there is no such body and
        the readiness poll has to decide: 409 (duplicate startup, on any batch),
        504, and a 200 whose body is not JSON.

    Raises:
        AyoaiApiError: Lambda returned 4xx other than 409, a 409 coded
            env_prebake_missing, or 5xx other than the 504 above, or transport
            failure; or a batch before the last got a 200 that is not "success"
            (_send_startup_batch). Terminal for the caller — the env is not in a
            state from which polling can succeed.
    """
    payload: dict[str, Any] = {
        "ayoServerKey": card_id,
        "ayoEnvironmentKey": env_key,
        "client_type": CLIENT_TYPE_ARC,
    }
    if lane.server_version is not None:
        payload["ayoaiServerVersion"] = lane.server_version  # camelCase, unlike client_type
    headers = {
        "Content-Type": "application/json",
        "AYOAI-API-KEY": api_key,
    }
    if startup_batches:
        # Collect starts the server on the batch with isLastBatch and reads the launch fields
        # (worldFlags) from that request, so they ride it alone; ayoaiServerVersion rides every
        # batch (the spec: "send in first batch at least").
        for number, batch in enumerate(startup_batches[:-1], start=1):
            batch_payload = {**payload, "startupUnits": list(batch), "isLastBatch": False}
            if not _send_startup_batch(
                number, len(startup_batches), batch_payload, headers, sess, http_timeout_s, lane
            ):
                return None
        payload["startupUnits"] = list(startup_batches[-1])
        payload["isLastBatch"] = True
        payload["envConfig"] = dict(env_config or {})
    if world_flags:
        payload["worldFlags"] = list(world_flags)
    # Bounded retry on TRANSPORT failures only (g-315-509). MOST HTTP responses
    # are decisions from the server and are handled below verbatim: 200 success,
    # 409 already-initiated, everything else terminal. Retrying a 4xx would be
    # wrong (it will not change) and retrying a non-idempotent write is only safe
    # here because Collect is idempotent per ayoServerKey — a repeat POST returns
    # 409 rather than provisioning twice, which is exactly what the 409 branch
    # below already treats as success.
    #
    # 504 IS THE EXCEPTION, AND IT IS NOT A DECISION FROM THE SERVER (g-335-911).
    # This comment previously said "an HTTP *response* — ANY status — is a
    # decision from the server", and that generalization is what made the 504
    # terminal. API Gateway SYNTHESIZES a 504 when the integration outlives the
    # gateway's own timeout — it is the CALLER giving up, not the server
    # answering. The Lambda behind it most likely SUCCEEDED and is still
    # provisioning. Structurally this is "poll budget exhausted" wearing the
    # clothes of "observed a terminal state" (guard-2539, read from the consumer
    # side), so it gets 409's handling below: return None and let the readiness
    # poll — which has its own far longer budget — adjudicate the real state.
    # It is deliberately NOT retried: a retry would re-POST into a provisioning
    # already under way, and the retry loop here bounds transport failures only
    # (guard-2839 — a per-request timeout cannot bound what a caller upstream
    # already abandoned).
    r = _post_cold_start(card_id, lane.cold_start_url, headers, payload, sess, http_timeout_s)

    if r.status_code == 200:
        body: dict[str, Any] | None
        try:
            body = r.json()
        except ValueError:
            body = None
        logger.info(
            "Cold-start initiated for ayoServerKey=%s envKey=%s lane=%s: %s",
            card_id,
            env_key,
            lane.name,
            body,
        )
        return body

    if r.status_code == 409:
        # Collect also answers 409 for an environment with no pre-bake: that one starts nothing (g-376-382).
        _raise_if_prebake_missing(r, card_id, env_key)
        # State conflict — server-key already has a startup sentinel. Could
        # be a prior crashed run or a concurrent client. Either way, the
        # readiness poll will reveal the actual state.
        logger.info(
            "Cold-start already initiated for ayoServerKey=%s (HTTP 409); "
            "proceeding to readiness poll",
            card_id,
        )
        return None

    if r.status_code == 504:
        # Gateway-synthesized timeout — the caller gave up, the server did not
        # answer (g-335-911). Same adjudication as 409: the readiness poll
        # reveals whether the cold start actually took. WARNING rather than INFO
        # because, unlike 409, this leaves us genuinely not knowing what the
        # backend did.
        logger.warning(
            "Cold-start POST for ayoServerKey=%s returned HTTP 504 (gateway "
            "timeout, not a server decision) — the cold start may well have "
            "succeeded and still be provisioning; proceeding to readiness poll",
            card_id,
        )
        return None

    # All other codes are terminal — surface to the caller.
    try:
        body_text = r.text[:500]
    except Exception:
        body_text = "<unreadable>"
    raise AyoaiApiError(
        f"Cold-start request to Collect failed (HTTP {r.status_code}): "
        f"{body_text}"
    )


def _classify_response(
    http_status: int, body: dict[str, Any] | None
) -> tuple[str, str | None]:
    """Classify a poll response into (status_label, error_msg).

    Returns:
        ("READY", None) when isStreamingReady is true
        ("WARMING", None) when status=success but isStreamingReady is false
        ("API_ERROR", "<msg>") when status=fail or HTTP non-200
        ("API_BROKEN", "<msg>") when response shape is invalid
    """
    if http_status == -1:
        # Sentinel for transport-level failure (DNS, connect, timeout, SSL).
        # The body was synthesized by the caller and carries the transport
        # detail in body.error; preserve it for diagnostics.
        err = (body or {}).get("error") or "transport error"
        return "API_ERROR", err
    if http_status != 200:
        return "API_ERROR", f"HTTP {http_status}"
    if not body or not isinstance(body, dict):
        return "API_BROKEN", "empty or non-dict response body"
    response_status = body.get("status")
    if not response_status:
        return "API_BROKEN", "no responseStatus field"
    if response_status == "fail":
        err = body.get("error") or "unknown error"
        return "API_ERROR", err
    if response_status != "success":
        return "API_BROKEN", f"unexpected status: {response_status}"
    data = body.get("data") or {}
    is_ready = data.get("isStreamingReady")
    if is_ready is True or is_ready == "true":
        if not data.get("ayoaiHostname"):
            return "API_BROKEN", "isStreamingReady=true but ayoaiHostname missing"
        return "READY", None
    return "WARMING", None


def resolve_api_key(api_key: str | None = None) -> str:
    """Resolve the AYOAI-API-KEY value for every outbound AyoAI call.

    AYOAI_API_KEY is a phantom var fleet-wide (g-115-2670); the real value is
    AYO_OPERATOR_KEY. Falling back means live play needs no manual alias
    (g-315-471).

    ABSENT AND EMPTY ARE DIFFERENT, and that distinction is the whole point
    (g-315-540). `None` means "nobody chose a key, resolve one from the env".
    `""` means "the caller deliberately chose no key" -- mock mode, where the
    mock ignores the header -- and is returned unchanged so a mock run can
    never reach for a real operator key.

    This exists as a shared function because it previously lived INLINE in
    open_ayoai_session, which is the one caller that already passed None. The
    two consumers that carry the actual play -- the v2 seed provider and the
    streaming client -- are typed `api_key: str` and were handed
    os.getenv("AYOAI_API_KEY", ""), so with the env var unset they ran the
    whole session UNAUTHENTICATED while the session-open itself succeeded.
    Nothing raised: ayoai_streaming_client omits the header when empty, and
    the seed provider degrades to its in-process oracle, which
    --seed-oracle-fallback then makes silent.
    """
    if api_key is not None:
        return api_key
    return os.getenv("AYOAI_API_KEY") or os.getenv("AYO_OPERATOR_KEY", "")


# The Character Definitions API (AyoaiV1 spec, Get Character). Characters belong to the account, not to a
# lane or an environment, so one URL serves every lane. Limit: 60 requests an hour per account.
CHARACTERS_URL = "https://api.ayoai.com/httpV1/characters"
CHARACTER_CHECK_MAX_ATTEMPTS = 3


def verify_characters(
    ayo_keys: Sequence[str],
    api_key: str,
    sess: requests.Session,
    http_timeout_s: float,
) -> None:
    """Stop with a clear message unless every character in ``ayo_keys`` is registered on the account (g-376-203).

    The spec's Character Definitions prerequisite: "Characters MUST be created via this API BEFORE
    launching a server with character units. If a unit with ayoType "character" has an ayoKey that does
    not match a registered character definition, that character will not receive behavior streams -- the
    server logs the unmatched key and continues without activating it (silent non-activation, not an
    error)." A run on an unregistered cursor plays on and spends its scorecard receiving nothing, so it is
    stopped before the cold start, where the check costs one GET per character.

    Raises AyoaiSessionError when a character is absent (HTTP 404), the key is refused (401/403), the rate
    limit is hit (429) or the answer is not a character; AyoaiApiError when no usable answer came after
    CHARACTER_CHECK_MAX_ATTEMPTS tries (transport failure or HTTP 5xx). A character that cannot be verified
    stops the run like one that is absent: the failure it guards against is silent.
    """
    base_delay = _env_float("AYOAI_COLD_START_RETRY_DELAY_S", COLD_START_RETRY_DELAY_S)
    headers = {"AYOAI-API-KEY": api_key}
    for ayo_key in ayo_keys:
        url = f"{CHARACTERS_URL}/{quote(ayo_key, safe='')}"
        problem = ""
        for attempt in range(1, CHARACTER_CHECK_MAX_ATTEMPTS + 1):
            if attempt > 1:
                delay = min(base_delay * (2 ** (attempt - 2)), COLD_START_RETRY_DELAY_CAP_S)
                logger.warning(
                    "Characters API check for %r (attempt %d/%d): %s — retrying in %.1fs",
                    ayo_key, attempt - 1, CHARACTER_CHECK_MAX_ATTEMPTS, problem, delay,
                )
                time.sleep(delay)
            try:
                r = sess.get(url, headers=headers, timeout=http_timeout_s)
            except requests.exceptions.RequestException as e:
                problem = f"transport failure {e!r}"
                continue
            if r.status_code >= 500:
                problem = f"HTTP {r.status_code}"
                continue
            if r.status_code == 404:
                raise AyoaiSessionError(
                    f"Character {ayo_key!r} is not registered on this AyoAI account (Characters API: HTTP 404). "
                    "A server started with a character unit whose ayoKey matches no registered character gives "
                    "it no behavior streams, without an error (AyoaiV1 spec, Character Definitions). Create the "
                    f"character first (POST {CHARACTERS_URL}) and launch again; nothing was started."
                )
            if r.status_code in (401, 403):
                raise AyoaiSessionError(
                    f"The Characters API refused the API key (HTTP {r.status_code}) while checking character "
                    f"{ayo_key!r}; nothing was started. Check AYOAI_API_KEY / AYO_OPERATOR_KEY."
                )
            if r.status_code == 429:
                raise AyoaiSessionError(
                    f"The Characters API rate limit (60 requests per hour per account) is reached; character "
                    f"{ayo_key!r} could not be verified and nothing was started. Launch again later."
                )
            try:
                body = r.json()
            except ValueError:
                body = None
            character = body.get("character") if isinstance(body, dict) else None
            if not (
                r.status_code == 200
                and isinstance(body, dict)
                and body.get("status") == "success"
                and isinstance(character, dict)
                and character.get("ayoKey", ayo_key) == ayo_key
            ):
                raise AyoaiSessionError(
                    f"The Characters API did not answer with character {ayo_key!r} (HTTP {r.status_code}); "
                    "nothing was started."
                )
            logger.info("Character %r is registered on the account", ayo_key)
            break
        else:
            raise AyoaiApiError(
                f"Character {ayo_key!r} could not be verified after {CHARACTER_CHECK_MAX_ATTEMPTS} attempts "
                f"(last: {problem}); nothing was started."
            )


def open_ayoai_session(
    card_id: str,
    env_key: str = DEFAULT_ENV_KEY,
    api_key: str | None = None,
    *,
    max_attempts: int | None = None,
    retry_delay_s: float = DEFAULT_RETRY_DELAY_S,
    http_timeout_s: float | None = None,
    session: requests.Session | None = None,
    lane: str | None = None,
    world_flags: list[str] | None = None,
    startup_batches: Sequence[Sequence[Mapping[str, Any]]] | None = None,
    env_config: Mapping[str, Any] | None = None,
    required_characters: Sequence[str] | None = None,
) -> AyoaiSessionInfo:
    """Open an AyoAI Environment Server session and wait for streaming-ready.

    Polls `RESOLUTION_URL` with `{ayoServerKey: card_id, ayoEnvironmentKey: env_key}`
    until `data.isStreamingReady == true`, then returns the captured session info.

    Args:
        card_id: The ARC scorecard card_id, used as the AyoAI ayoServerKey.
            Same per-game scope as Roblox's per-place server key.
        env_key: The AyoAI environment key. Default "arc-agi-3" (g-315-02).
        api_key: The AYOAI-API-KEY value. Defaults to env var AYOAI_API_KEY,
            falling back to AYO_OPERATOR_KEY (the fleet's actual value).
        max_attempts: Cap on poll attempts. None (default) resolves from
            AYOAI_READY_POLL_ATTEMPTS, else DEFAULT_MAX_ATTEMPTS (240, sized
            against measured cold starts above). main.py calls this without
            the argument, so the env var is how a run changes it (g-376-31).
        retry_delay_s: Seconds between poll attempts (default 1.0, Roblox parity).
        http_timeout_s: Per-request timeout in seconds. None (default) resolves
            from AYOAI_HTTP_TIMEOUT_S, else DEFAULT_HTTP_TIMEOUT_S (30.0, set
            above the 14.5s provisioning latency measured 2026-07-28).
            main.py calls this without the argument, so before g-315-509 the
            default was unreachable from the outside — the env override is what
            makes a slow-cold-start box tunable without a code change.
        session: Optional requests.Session for connection reuse / test injection.
        lane: "prod" or "dev" (see resolve_lane). None (default) reads the
            AYOAI_LANE env var, and prod when that is unset.
        world_flags: Env flags for the server process, passed to the cold
            start as ``worldFlags`` (see _initiate_cold_start). None (default)
            sends none.
        startup_batches: The environment as AyoaiV1 startupUnits[] batches (see
            _initiate_cold_start). None (default) sends the cold start without units, as
            before. Refused unless the lane is in STARTUP_UNITS_LANES.
        env_config: The spec's envConfig, sent with the last batch. Required, with a
            gravity, whenever ``startup_batches`` is given.
        required_characters: ayoKeys of the character definitions the units name (the cursor,
            ``arc_agent``). Each is read through the Characters API BEFORE the cold start, and the
            session stops (AyoaiSessionError) if one is absent: see verify_characters. None (default)
            checks nothing.

    Returns:
        AyoaiSessionInfo with hostname, URLs, attempts, elapsed, status_log.

    Raises:
        AyoaiApiError: Lambda returned status="fail" or HTTP non-200 (terminal,
            not retried — Roblox client does retry rate-limits, but for the
            single-shot session-open we surface the error to the caller).
        AyoaiTimeoutError: max_attempts exhausted without reaching READY.
        AyoaiSessionError: Other terminal protocol failures.
    """
    if not card_id:
        raise AyoaiSessionError("card_id is required (use ARC scorecard card_id)")
    if not env_key:
        raise AyoaiSessionError("env_key is required (default 'arc-agi-3')")
    if http_timeout_s is None:
        http_timeout_s = _env_float("AYOAI_HTTP_TIMEOUT_S", DEFAULT_HTTP_TIMEOUT_S)
    if max_attempts is None:
        max_attempts = _env_int("AYOAI_READY_POLL_ATTEMPTS", DEFAULT_MAX_ATTEMPTS)
    resolved_lane = resolve_lane(lane)
    if startup_batches is not None:
        # Refused before any request: sent to a Collect without the lane, the first batch would start
        # the server and the rest would be refused (see STARTUP_UNITS_LANES).
        if resolved_lane.name not in STARTUP_UNITS_LANES:
            raise AyoaiSessionError(
                f"startupUnits are sent on the {'/'.join(STARTUP_UNITS_LANES)} lane only (Collect's "
                f"startupUnits lane is not on {resolved_lane.name} yet, g-376-197), not on {resolved_lane.name}"
            )
        if not startup_batches or not all(startup_batches):
            raise AyoaiSessionError("startup_batches needs at least one batch, each of at least one unit")
        if not env_config or "gravity" not in env_config:
            raise AyoaiSessionError("env_config with a gravity is required with startup_batches (the spec: Set Environment Configurations)")
    resolved_api_key = resolve_api_key(api_key)
    if not resolved_api_key:
        raise AyoaiSessionError(
            "Neither AYOAI_API_KEY nor AYO_OPERATOR_KEY set — pass api_key= "
            "or set one of the env vars (see .env.example)"
        )

    payload = {"ayoServerKey": card_id, "ayoEnvironmentKey": env_key}
    headers = {
        "Content-Type": "application/json",
        "AYOAI-API-KEY": resolved_api_key,
    }
    owned_session = session is None
    sess = session or requests.Session()

    status_log: list[dict[str, Any]] = []
    start_t = time.time()
    last_status: str | None = None

    try:
        if required_characters:
            verify_characters(required_characters, resolved_api_key, sess, http_timeout_s)
        # Initiate cold-start before polling. This was the missing wire-up:
        # GetStreamingUrlAndStatus only REPORTS readiness — something has to
        # tell the backend to provision the server first. Unified with the
        # Roblox path via g-315-47 corrective refactor: same Collect Lambda,
        # client_type='arc' selects the non-batch branch.
        cold_start_body = _initiate_cold_start(
            card_id, env_key, resolved_api_key, sess, http_timeout_s,
            lane=resolved_lane, world_flags=world_flags,
            startup_batches=startup_batches, env_config=env_config,
        )
        status_log.append({
            "t": round(time.time() - start_t, 3),
            "attempt": 0,
            "status": "INITIATED",
            "invocation_type": (cold_start_body or {}).get("invocation_type"),
            "instance_id": (cold_start_body or {}).get("instance_id"),
        })

        for attempt in range(1, max_attempts + 1):
            if attempt > 1:
                time.sleep(retry_delay_s)

            elapsed = time.time() - start_t
            try:
                r = sess.post(
                    resolved_lane.resolution_url,
                    headers=headers,
                    json=payload,
                    timeout=http_timeout_s,
                )
                http_status = r.status_code
                try:
                    body = r.json()
                except ValueError:
                    body = None
            except requests.exceptions.RequestException as e:
                http_status = -1
                body = {"status": "fail", "error": f"transport: {e!r}"}

            status, err_msg = _classify_response(http_status, body)
            entry = {
                "t": round(elapsed, 3),
                "attempt": attempt,
                "status": status,
            }
            if err_msg:
                entry["error"] = err_msg
            status_log.append(entry)

            # Log on interval changes OR on status transitions (mirrors
            # SendUpdate.server.lua:166-167 shouldLogAtInterval + status transition)
            should_log = (attempt in LOG_INTERVALS) or (status != last_status)
            if should_log:
                if status == "READY":
                    logger.info(
                        "AyoAI session READY after %d attempts (%.1fs); hostname=%s lane=%s",
                        attempt,
                        elapsed,
                        (body or {}).get("data", {}).get("ayoaiHostname"),
                        resolved_lane.name,
                    )
                elif status == "WARMING":
                    logger.info(
                        "AyoAI session warming (attempt %d, %.1fs elapsed)",
                        attempt,
                        elapsed,
                    )
                else:
                    logger.warning(
                        "AyoAI poll attempt %d (%.1fs): %s — %s",
                        attempt,
                        elapsed,
                        status,
                        err_msg,
                    )
            last_status = status

            if status == "READY":
                hostname = body["data"]["ayoaiHostname"]
                final_elapsed = time.time() - start_t
                return AyoaiSessionInfo(
                    ayo_server_key=card_id,
                    ayo_environment_key=env_key,
                    ayoai_hostname=hostname,
                    streaming_url=_build_streaming_url(hostname),
                    env_server_url=_build_env_server_url(hostname),
                    attempts=attempt,
                    elapsed_s=round(final_elapsed, 3),
                    status_log=status_log,
                    lane=resolved_lane.name,
                )

            if status == "API_ERROR":
                # Terminal — surface immediately. Roblox client retries on
                # rate-limit; for our single-shot session-open we let the
                # caller decide (they have card_id context to retry).
                raise AyoaiApiError(
                    f"GetStreamingUrlAndStatus returned API_ERROR after "
                    f"{attempt} attempts ({elapsed:.1f}s elapsed): {err_msg}"
                )

            if status == "API_BROKEN":
                raise AyoaiSessionError(
                    f"GetStreamingUrlAndStatus returned invalid response after "
                    f"{attempt} attempts ({elapsed:.1f}s elapsed): {err_msg}"
                )

            # status == "WARMING" → continue polling
    finally:
        if owned_session:
            sess.close()

    elapsed = time.time() - start_t
    raise AyoaiTimeoutError(
        f"AyoAI session did not reach READY in {max_attempts} attempts "
        f"({elapsed:.1f}s elapsed); last status={last_status}"
    )


# Per-server stop (g-376-39): the public route Vinheim's gateway and the Mind's
# env-session teardown already use, DELETE {stage}/environments/{env}/servers/{key}.
# It terminates the caller's own instance, found by its AccountId, Environment and
# ServerKey tags. Each lane stops on its own stage, the one its two Lambda URLs sit
# on. Probed 2026-09-25 with a never-launched key: /httpV1 and /httpV1/dev both
# answered with the stop Lambda's own 404, so both routes exist.
SERVER_STOP_TIMEOUT_S = 20.0


def stop_ayoai_server(
    server_key: str,
    env_key: str = DEFAULT_ENV_KEY,
    api_key: str | None = None,
    *,
    lane: str | None = None,
    session: requests.Session | None = None,
    http_timeout_s: float = SERVER_STOP_TIMEOUT_S,
) -> bool:
    """Stop the run's AyoAI server now instead of leaving it to the idle timer.

    Returns True when the server is stopped: HTTP 200 (terminated now) or 404 (no
    running server by that key, so already gone). Anything else returns False and
    is logged. Nothing raises, because this runs as a play ends and the env
    server's inactivity monitor stays the backstop: a failed stop costs idle
    time, not the run's result. A 429 is not retried. The teardown API's rate
    limit outlasts any retry a run end can afford, and it leaves the instance
    running (guard-6862).

    ``lane`` and ``api_key`` resolve the way open_ayoai_session resolves them.
    """
    resolved_api_key = resolve_api_key(api_key)
    if not (server_key and env_key and resolved_api_key):
        logger.warning("AyoAI server stop skipped: no server key, env key or API key")
        return False
    try:
        stage = resolve_lane(lane).resolution_url.rsplit("/", 1)[0]
    except AyoaiSessionError as e:
        logger.warning("AyoAI server stop skipped: %s", e)
        return False
    url = (
        f"{stage}/environments/{quote(env_key, safe='')}"
        f"/servers/{quote(server_key, safe='')}"
    )
    owned_session = session is None
    sess = session or requests.Session()
    try:
        r = sess.delete(
            url, headers={"AYOAI-API-KEY": resolved_api_key}, timeout=http_timeout_s
        )
    except requests.exceptions.RequestException as e:
        logger.warning("AyoAI server stop FAILED: %r (the idle timer remains)", e)
        return False
    finally:
        if owned_session:
            sess.close()
    if r.status_code == 200:
        logger.info("AyoAI server stopped: %s", server_key)
        return True
    if r.status_code == 404:
        logger.info("AyoAI server stop: %s was not running (already gone)", server_key)
        return True
    logger.warning(
        "AyoAI server stop FAILED: HTTP %d %s (the idle timer remains)",
        r.status_code,
        r.text[:200],
    )
    return False
