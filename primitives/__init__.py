"""primitives/ -- env-AGNOSTIC exploration primitives shared across environments.

Home for the reusable, environment-independent cores of AyoAI's exploration
behavior, carved out of the ARC-specific solver so the SAME primitive can drive
exploration in any environment (2D ARC grids, 3D Roblox, virtual Vinheim).
Zachary's generalization directive (g-315-236): the exploration techniques the
ARC vertical discovers "should be baked into ayoai, and be applicable for all
environment types."

A primitive in this package knows NOTHING about ARC FrameData, cursors, or any
environment's perception. It operates on opaque
integer coordinates and action ids plus INJECTED seams (e.g. a projection
callable that maps an action to the cell it would land on). Environment-specific
perception stays in the environment's solver, which COMPOSES the primitive and
supplies the seam.

Members:
  - frontier_coverage.FrontierCoverage (g-315-236-c): usage-balanced
    novelty-seeking turn selection over a visit-count map.
  - sticky_latch.StickyLatch (g-315-250): flicker-robust sticky-latch
    target selector with median-baseline staticness, consecutive-drift
    declassify, and nearest-to-last-known re-select.
  - reachability_nav.ReachabilityNav (g-315-251): path-distance-aware
    navigation toward a target with BFS routing, greedy fallback, and
    knowledge-conditional stall/abandon/exhaust.
  - cluster_commitment.ClusterCommitment (g-315-250): windowed-cluster-
    commitment target selector with sliding-window accumulation,
    single-linkage clustering, and persistence/vanish signals.
  - action_effect_value_store.ActionEffectValueStore (g-315-277): what each
    action did across attempts, ranked by its learned value.
  - corridor_penalty.CorridorPenalty: a bounded, late tie-break away from
    regions the run keeps crossing.
  - learned_displacement.LearnedDisplacementModel (g-315-449): the cell delta
    each action was seen to cause, replayed as a projection.
  - ascii_render.render_grid: a 2D grid as text, for a model to read.
  - The v4 arm (design/v4-synthesized-world-model.md): v4_arm.V4Arm over
    synthesized_world_model, world_model_synthesizer and model_planner.
    reward_state_recognizer gives it a goal; ontology_uncertainty scores where
    to explore.
  - The theory step (design/theory-step.md): theory_arm.TheoryArm over
    theory_synthesizer and theory_sandbox. The one part that names an ARC
    action: a click is ("ACTION6", row, col).
"""
