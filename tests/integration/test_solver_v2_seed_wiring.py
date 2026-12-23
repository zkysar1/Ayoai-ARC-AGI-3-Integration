"""Integration test: main.py solver-v2 seed-provider wiring (g-315-158).

Closes the integration-path gap surfaced by the g-315-154 live litmus: the
unit tests in ``tests/unit/test_solver_v2_seed_provider.py`` cover
``BitNetSeedProvider`` in ISOLATION (fake HTTP session), and
``tests/integration/test_solver_v2_mock_game.py`` covers the adapter's
game-loop with the DEFAULT oracle — but neither exercises the main.py wiring
that builds the live BitNet provider from an open AyoAI session and injects it
into ``SolverV2StreamingAdapter`` (replacing the in-process oracle). That
wiring was verified only by the manual live litmus until now.

The seam under test is ``main.build_v2_seed_provider`` (extracted from the
inline construction at the adapter-construction site for exactly this
testability) plus the adapter's ``seed_provider`` injection point.

Asserts:
  - No session  -> None  -> adapter keeps its DeterministicOracleSeedProvider.
  - Open session -> BitNetSeedProvider with the /ArcEpisodeSeed endpoint
    derived from streaming_url (single source of truth, no port literal) and
    the AYOAI-API-KEY forwarded -> adapter's oracle is REPLACED.

``main.build_v3_refiner_seed_provider`` (--use-refiner, g-355-13), which wraps
that provider in the skill library, is pinned at the end of the file.
"""

from __future__ import annotations

import logging
from dataclasses import replace
from pathlib import Path

import pytest

from ayoai_client import AyoaiSessionInfo
from main import build_v2_seed_provider, build_v3_refiner_seed_provider
from solver_v2.episode import OBJECTIVE_ALIGN_TO_CELL, EpisodeContext, EpisodePrior
from solver_v2.refiner import EpisodeRecord, SkillLibrary, frame_signature
from solver_v2.seed_provider import (
    BitNetSeedProvider,
    DeterministicOracleSeedProvider,
)
from solver_v2.streaming_adapter import SolverV2StreamingAdapter
from structs import FrameData, GameState

_HOST = "ec2-test.example.com"
_STREAMING_URL = f"https://{_HOST}:8787/AyoStreamingUpdates"
_EXPECTED_SEED_ENDPOINT = f"https://{_HOST}:8787/ArcEpisodeSeed"


def _fake_session(streaming_url: str = _STREAMING_URL) -> AyoaiSessionInfo:
    return AyoaiSessionInfo(
        ayo_server_key="card-test",
        ayo_environment_key="arc-agi-3",
        ayoai_hostname=_HOST,
        streaming_url=streaming_url,
        env_server_url=f"https://{_HOST}:8686",
        attempts=1,
        elapsed_s=0.0,
    )


def test_build_returns_none_without_session() -> None:
    """No open session -> None, so the adapter falls back to its oracle."""
    assert build_v2_seed_provider(None) is None
    assert build_v2_seed_provider(None, "any-key") is None


def test_build_returns_bitnet_provider_with_derived_endpoint() -> None:
    """An open session yields a BitNetSeedProvider whose endpoint is derived
    from streaming_url (shared host:port, path /ArcEpisodeSeed) — no port
    literal duplicated in main.py."""
    provider = build_v2_seed_provider(_fake_session(), "")
    assert isinstance(provider, BitNetSeedProvider)
    assert provider.SEED_SOURCE == "bitnet"
    assert provider._endpoint_url == _EXPECTED_SEED_ENDPOINT


def test_build_forwards_api_key() -> None:
    """The AYOAI-API-KEY is forwarded to the provider (authenticates the POST,
    same header as the streaming UPDATE)."""
    no_key = build_v2_seed_provider(_fake_session(), "")
    with_key = build_v2_seed_provider(_fake_session(), "SECRET-KEY")
    assert isinstance(no_key, BitNetSeedProvider)
    assert isinstance(with_key, BitNetSeedProvider)
    assert no_key._api_key == ""
    assert with_key._api_key == "SECRET-KEY"


def test_endpoint_derivation_uses_streaming_host_port() -> None:
    """Endpoint derivation is host:port-agnostic — a different host:port in
    streaming_url flows through to the seed endpoint unchanged except the path
    swap. Guards against a future hard-coded host:port regression."""
    alt_url = "https://other-host:9999/AyoStreamingUpdates"
    provider = build_v2_seed_provider(_fake_session(alt_url), "")
    assert isinstance(provider, BitNetSeedProvider)
    assert provider._endpoint_url == "https://other-host:9999/ArcEpisodeSeed"


def test_adapter_oracle_replaced_when_session_present() -> None:
    """The wiring that the live litmus exercised: an open session -> the
    adapter's seed_provider IS the live BitNetSeedProvider, NOT the default
    in-process oracle."""
    provider = build_v2_seed_provider(_fake_session(), "")
    adapter = SolverV2StreamingAdapter(
        ayo_server_key="card-test",
        arc_game_id="ls20-test",
        seed_provider=provider,
    )
    assert isinstance(adapter.seed_provider, BitNetSeedProvider)
    assert adapter.seed_provider.SEED_SOURCE == "bitnet"
    assert not isinstance(
        adapter.seed_provider, DeterministicOracleSeedProvider
    )


def test_adapter_keeps_oracle_when_no_session() -> None:
    """The None-fallback: no session -> adapter retains its in-process
    DeterministicOracleSeedProvider (byte-identical to the pre-g-315-154
    offline behavior)."""
    provider = build_v2_seed_provider(None)
    adapter = SolverV2StreamingAdapter(
        ayo_server_key="card-test",
        arc_game_id="ls20-test",
        seed_provider=provider,
    )
    assert isinstance(adapter.seed_provider, DeterministicOracleSeedProvider)
    assert adapter.seed_provider.SEED_SOURCE == "deterministic-oracle"


# ---------- --use-refiner: the same provider behind the skill library ---------- #


def _episode() -> EpisodeContext:
    """An opening frame with one rare cell, so the inner prior has a goal cell a skill can refine."""
    return EpisodeContext(
        episode_id=1,
        game_class="ls20",
        available_actions=(1, 2, 3, 4),
        boundary_reason="initial-episode",
        frame=FrameData(
            game_id="ls20-test",
            frame=[[[0, 0, 0], [0, 0, 0], [0, 5, 0]]],
            state=GameState.NOT_FINISHED,
            score=0,
            guid="g-1",
        ),
    )


class _CornerOracle(DeterministicOracleSeedProvider):
    """Puts the goal in a corner, so its priors cannot be taken for those of another provider."""

    def seed(self, ctx: EpisodeContext) -> EpisodePrior:
        return replace(super().seed(ctx), goal_cell=(0, 2))


def _library_file(directory: Path) -> Path:
    """A library with one skill, won often enough on that opening frame to be trusted."""
    episode = _episode()
    assert episode.frame is not None
    signature = frame_signature(episode.frame.frame, episode.available_actions)
    library = SkillLibrary()
    for _ in range(4):
        library.observe(EpisodeRecord(signature, OBJECTIVE_ALIGN_TO_CELL, won=True))
    path = directory / "skill_library.json"
    library.save(path)
    return path


@pytest.mark.parametrize("named_by", ["the-caller", "the-environment"])
def test_the_refiner_wrapper_consults_the_library_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, named_by: str
) -> None:
    """A trusted skill in the file refines the inner prior. main.py names no file, so
    SOLVER_V2_SKILL_LIBRARY (default_library_path) says which one a run reads."""
    path = _library_file(tmp_path)
    inner = _CornerOracle()
    if named_by == "the-caller":
        provider = build_v3_refiner_seed_provider(inner, library_path=path)
    else:
        monkeypatch.setenv("SOLVER_V2_SKILL_LIBRARY", str(path))
        provider = build_v3_refiner_seed_provider(inner)
    assert provider is not None
    prior = provider.seed(_episode())
    assert (prior.seed_source, prior.objective) == ("refiner", OBJECTIVE_ALIGN_TO_CELL)
    assert prior.goal_cell == (0, 2)


def test_the_refiner_wrapper_logs_the_library_it_read(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    """The run's log says how many skills the arm plays with, and from which file."""
    path = _library_file(tmp_path)
    with caplog.at_level(logging.INFO):
        build_v3_refiner_seed_provider(DeterministicOracleSeedProvider(), library_path=path)
    assert f"SkillLibrary(1 skill(s)) from {path} " in caplog.text


def test_the_refiner_wrapper_with_no_library_file_changes_nothing(tmp_path: Path) -> None:
    """A first run has no library yet: every prior is the inner provider's own."""
    inner = _CornerOracle()
    provider = build_v3_refiner_seed_provider(inner, library_path=tmp_path / "missing.json")
    assert provider is not None
    prior = provider.seed(_episode())
    assert prior == inner.seed(_episode())
    assert prior.goal_cell == (0, 2)


def test_the_refiner_wrapper_has_nothing_to_wrap_without_a_session(tmp_path: Path) -> None:
    """No session, no inner provider: None, and the adapter keeps its oracle."""
    assert build_v3_refiner_seed_provider(None, library_path=tmp_path / "missing.json") is None
