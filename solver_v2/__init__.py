"""solver_v2 — episode-seeded deterministic ARC-AGI-3 solver (spine).

Per g-315-134-a (offline-executable v2 spine). solver_v2 inverts solver_v0's
"decide every tick from scratch" model with a two-tier architecture:

  - ONCE PER EPISODE: a SeedProvider produces an EpisodePrior (the "seed").
    The real seed (g-315-134-d) is a BitNet/LLM pass; the spine ships a
    DETERMINISTIC ORACLE stub so the whole pipeline runs + is testable
    offline in-process, exactly like solver_v0's --use-solver-v0.
  - PER TICK: deterministic code consumes the EpisodePrior and the current
    FrameFeatures to choose an action: the executor, solver_v0's policy or an
    explorer, whichever suits the episode's seed and actions. NO LLM is in the
    per-tick hot path — that is the entire point of the v2 design
    (tiny-compute-safe per echo/self.md Constraint 1; the expensive seed is
    amortized across an episode). The one exception is opt-in: the theory arm
    (design/theory-step.md).

Modules (filed under asp-315), first the spine:
- episode (episode.py) — EpisodePrior, EpisodeContext, EpisodeBoundaryDetector
- seed_provider (seed_provider.py) — SeedProvider interface, the deterministic
  oracle stub and the BitNet provider
- executor (executor.py) — deterministic per-tick executor
- streaming_adapter (streaming_adapter.py) — SolverV2StreamingAdapter,
  conforming to the AyoaiStreamingClient public surface (framework-routed
  per echo/self.md Constraint 2), wired via main.py --use-solver-v2. Its
  _route_episode picks the decider each episode starts with.

Added since:
- calibration, toggle_probe — probes at the start of a steered episode: how
  each action moves the cursor, and which one toggles the cell under it
- frontier_explorer, state_graph — the explorers for episodes whose seed is
  not trusted
- cc_segment, cc_assembly, dock_classifier — the object perception
  frontier_explorer uses
- action6_explore, click_prior — where to click when the seed names no cell:
  a coverage sweep, and an opt-in learned ranking (SOLVER_V2_CLICK_PRIOR)
- refiner — a skill library learned across episodes (main.py --use-refiner)
- bt_executor, bt_streaming_adapter, bt_reporting — play and report the
  behavior trees AyoAI serves
- frame_coordinate_state — a frame as object coordinates, for the world-model
  studies in analysis/

Perception is SHARED with solver_v0 (solver_v0.perception.extract) — feature
extraction is decision-source-agnostic, so the spine reuses it rather than
duplicating (single source of truth).

Offline-testable: pure in-process Python by default. What makes requests: the
BitNet provider, through an injectable session; ServedTreeStreamingAdapter
(bt_streaming_adapter), through the client it wraps; and the opt-in theory arm
(adapters/arc_theory.py), through its model client.
"""
