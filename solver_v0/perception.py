"""solver_v0/perception.py — Feature extractor for ARC-AGI-3 frames.

Per g-315-64 (decomposition of g-315-05 solver v0): maps a raw frame plus
recent history into a structured FrameFeatures dataclass that the policy
layer can reason about. Derives:

- palette frequency Counter across all layers
- per-cell value + role (static/mobile/rare/unknown) + churn ratio
- aggregate static_cells set (positions whose value never changed in the
  observed history)
- available_actions list (legal action ids this frame)
- multi_layer flag for tick-56-style frames where len(frame) > 1

The role-hint classification is offline-derived from churn (no LLM
involvement). It matches the dual-role finding documented in the
ls20-class knowledge tree node: high-churn cells are mobile actors,
zero-churn cells are static anchors, and a low but non-zero churn band
captures rare-event cells.

Offline-testable: extract() and role_hint() are pure functions taking
plain Python lists / iterables, with no Lambda or HTTP dependency.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from itertools import chain, pairwise
from operator import add, ne
from typing import Iterable, Iterator, Optional


@dataclass(frozen=True)
class CellAttribute:
    """Per-cell attribute derived from current value plus history churn."""

    value: int
    role: str  # "static" | "mobile" | "rare" | "unknown"
    churn: float  # 0.0 (never changed) .. 1.0 (changed every observed tick)


class _CellRowView:
    """Lazy per-row view over FrameFeatures parallel arrays. Materializes a
    CellAttribute only when a specific column is indexed or iterated, so the
    legacy ``cells[r][c].role`` API survives without storing height*width
    dataclass instances."""

    __slots__ = ("_ff", "_r")

    def __init__(self, ff: "FrameFeatures", r: int) -> None:
        self._ff = ff
        self._r = r

    def __len__(self) -> int:
        return self._ff.width

    def __getitem__(self, c: int) -> CellAttribute:
        ff = self._ff
        if c < 0:
            c += ff.width
        if not (0 <= c < ff.width):
            raise IndexError(c)
        i = self._r * ff.width + c
        return CellAttribute(value=ff.values[i], role=ff.roles[i], churn=ff.churns[i])

    def __iter__(self) -> Iterator[CellAttribute]:
        ff = self._ff
        base = self._r * ff.width
        for c in range(ff.width):
            i = base + c
            yield CellAttribute(value=ff.values[i], role=ff.roles[i], churn=ff.churns[i])


class _CellGridView:
    """Lazy 2D view preserving the historical ``FrameFeatures.cells`` API
    (``cells[r][c]``, ``for row in cells: for cell in row``, ``isinstance(cell,
    CellAttribute)``, truthiness) over the flat parallel arrays. Constructing a
    CellAttribute on demand keeps extract()'s peak allocation to three flat
    lists instead of height*width frozen-dataclass instances (g-315-97)."""

    __slots__ = ("_ff",)

    def __init__(self, ff: "FrameFeatures") -> None:
        self._ff = ff

    def __len__(self) -> int:
        return self._ff.height

    def __bool__(self) -> bool:
        return self._ff.height > 0 and self._ff.width > 0

    def __getitem__(self, r: int) -> "_CellRowView":
        ff = self._ff
        if r < 0:
            r += ff.height
        if not (0 <= r < ff.height):
            raise IndexError(r)
        return _CellRowView(ff, r)

    def __iter__(self) -> Iterator["_CellRowView"]:
        for r in range(self._ff.height):
            yield _CellRowView(self._ff, r)


@dataclass
class FrameFeatures:
    """Aggregated features for one frame in the context of recent history.

    Per-cell attributes are stored as three flat parallel arrays
    (``values`` / ``roles`` / ``churns``), each indexed by ``r * width + c``,
    rather than a ``list[list[CellAttribute]]``. This drops the per-frame peak
    from ~480 KiB (4096 frozen-dataclass instances at 64x64) toward ~100 KiB
    (g-315-97). The legacy ``cells[r][c].role`` API is preserved via the
    ``cells`` property, which returns a lazy view that builds a CellAttribute
    only on access.
    """

    palette: Counter[int]
    available_actions: list[int]
    n_layers: int
    height: int
    width: int
    values: list[int]  # flat palette values, indexed r * width + c
    roles: list[str]  # flat role labels: "static"|"mobile"|"rare"|"unknown"
    churns: list[float]  # flat churn ratios 0.0..1.0
    multi_layer: bool
    # Raw env score for this frame (FrameData.score, 0-254), or None when the
    # caller did not supply it. Threaded through so the policy can prefer
    # score-advancing actions over merely-frame-changing ones (g-315-108).
    score: Optional[int] = None

    @property
    def cells(self) -> "_CellGridView":
        """Lazy 2D view preserving the ``cells[r][c].role/.value/.churn`` API.

        Does NOT materialize ``height * width`` CellAttribute instances — each
        is built on demand during indexing or iteration. The parallel arrays
        (``values`` / ``roles`` / ``churns``) are the canonical storage;
        aggregate consumers should iterate those directly (see role_hint)."""
        return _CellGridView(self)

    @property
    def static_cells(self) -> set[tuple[int, int]]:
        """Lazy set of (row, col) positions whose value never changed across
        observed history (role == "static"), derived on access from the flat
        ``roles`` array rather than stored.

        ``roles`` already encodes staticness — ``_classify_role`` returns
        "static" exactly when ``churn <= 0.0`` with history, which is the same
        membership condition the old stored ``static_set`` accumulated — so the
        explicit set was fully redundant. Deriving it on demand keeps one (r,c)
        tuple per static cell OUT of extract()'s peak (g-315-102: ~226 KiB at a
        4036-cell static background, the dominant consumer there). Iterates the
        flat array and builds only int tuples — no CellAttribute — per
        guard-629; the sole consumer (the API test) is not on a per-tick path."""
        w = self.width
        return {
            (i // w, i % w)
            for i, role in enumerate(self.roles)
            if role == "static"
        }


# Churn band thresholds — values match the dual-role finding documented in
# the ls20-class tree node (high-churn = mobile actor, zero = static anchor).
# A narrow rare-event band sits between for cells that flip occasionally.
_MOBILE_THRESHOLD = 0.5
_RARE_LOWER = 1e-9  # strictly > 0


def _classify_role(churn: float, has_history: bool) -> str:
    """Pure churn → role mapping. Isolated for test-targeted edge cases."""
    if not has_history:
        return "unknown"
    if churn <= 0.0:
        return "static"
    if churn >= _MOBILE_THRESHOLD:
        return "mobile"
    return "rare"


def extract(
    current_frame: list[list[list[int]]],
    available_actions: Iterable[int],
    history: Optional[list[list[list[list[int]]]]] = None,
    score: Optional[int] = None,
) -> FrameFeatures:
    """Extract FrameFeatures from a frame plus optional recent history.

    Args:
        current_frame: 3D layered grid (layers × rows × cols), cell values
            are palette indices (ints). An empty frame yields a fully-zero
            FrameFeatures (defensive — keeps the policy layer happy on
            initial/empty responses).
        available_actions: iterable of legal action ids for this frame
            (e.g., [0, 1, 2, 3, 4, 5, 6, 7]); per sig-12 the policy MUST
            consult this list before issuing any action.
        history: optional list of recent prior frames (same shape as
            current_frame). When supplied, per-cell churn is computed
            against the primary layer (current_frame[0]) and the primary
            layers of each history entry. Each history entry is allowed
            to be a shorter grid — missing positions are treated as
            "no observation" rather than synthetic zero values.
        score: optional raw env score for this frame (FrameData.score,
            0-254). Stored verbatim on FrameFeatures.score; None when the
            caller has no score signal. The policy derives score-deltas
            from the score it observes per tick (g-315-108).

    Returns:
        FrameFeatures populated with palette, cells, static set, and
        multi_layer flag.
    """
    history = history or []

    if not current_frame:
        return FrameFeatures(
            palette=Counter(),
            available_actions=list(available_actions),
            n_layers=0,
            height=0,
            width=0,
            values=[],
            roles=[],
            churns=[],
            multi_layer=False,
            score=score,
        )

    n_layers = len(current_frame)
    # frame[0] is the PRIMARY / base layer for per-cell churn and cursor-centroid
    # features.  INTENTIONAL DIVERGENCE from adapters/arc.py _top_layer (which
    # uses frame[-1] = most-recent layer for unit-position segmentation).  Each
    # picks the layer correct for its purpose: solver=displacement calibration
    # (validated by the 142b6807 suite: g-315-185 UP-quarantine + g-315-193
    # Fix-B; switching to frame[-1] regresses UP reliable=False / g-315-172
    # row-21 unreachability), adapter=settled/current unit positions.  See
    # g-315-308 option-b for full analysis and rb-2561 for the refuted swap.
    primary = current_frame[0]
    height = len(primary)
    width = len(primary[0]) if height else 0

    # Palette frequency — count every cell across every layer.
    palette = Counter(chain.from_iterable(chain.from_iterable(current_frame)))

    n_cells = height * width
    # Preallocate flat parallel arrays (avoids append-driven list-growth
    # reallocation spikes). Initial fillers reference shared singletons:
    # cached int 0, the interned "unknown" literal, the shared 0.0 float.
    values: list[int] = [0] * n_cells
    roles: list[str] = ["unknown"] * n_cells
    churns: list[float] = [0.0] * n_cells
    # churn is n_changes / transitions with transitions bounded by the history
    # depth, so only a handful of distinct ratios occur per frame. For each
    # number of transitions, keep the churn and the role of 0, 1, 2 ... changes:
    # the arrays then hold references to a few shared objects rather than
    # height*width freshly-allocated floats (keeps the peak near ~100 KiB).
    bands: dict[int, tuple[list[float], list[str]]] = {}

    for r in range(height if width else 0):
        row = primary[r]
        row[width - 1]  # a row shorter than the first one raises IndexError
        base = r * width
        values[base : base + width] = row[:width]
        if not history:
            continue
        # The row now, then in each history frame that has it, in history order.
        rows = [row, *(prev[0][r] for prev in history if prev and len(prev[0]) > r)]
        # A cell counts only the rows that reach it, so cut the columns where a
        # row ends. Rows of equal length, as a real game's are, make one piece.
        left = 0
        for right in sorted({min(len(cells), width) for cells in rows}):
            seen = [
                cells if len(cells) == right - left else cells[left:right]
                for cells in rows
                if len(cells) >= right
            ]
            n_changes = [0] * (right - left)
            for one, other in pairwise(seen):
                if one != other:  # most rows of a real frame are equal
                    n_changes = list(map(add, n_changes, map(ne, one, other)))
            transitions = max(len(seen) - 1, 1)
            if transitions not in bands:
                ratios = [n / transitions for n in range(transitions + 1)]
                bands[transitions] = ratios, [_classify_role(x, True) for x in ratios]
            churn_of, role_of = bands[transitions]
            churns[base + left : base + right] = [churn_of[n] for n in n_changes]
            roles[base + left : base + right] = [role_of[n] for n in n_changes]
            left = right

    return FrameFeatures(
        palette=palette,
        available_actions=list(available_actions),
        n_layers=n_layers,
        height=height,
        width=width,
        values=values,
        roles=roles,
        churns=churns,
        multi_layer=n_layers > 1,
        score=score,
    )


def role_hint(features: FrameFeatures) -> dict[str, int]:
    """Aggregate role counts across all cells.

    Returns:
        Dict mapping role label → cell count, e.g.
        {"static": 50, "mobile": 12, "rare": 8} or {"unknown": 70} when
        extract() was called without history.
    """
    # Iterate the flat roles array directly (not the lazy cells view), so this
    # aggregate constructs no CellAttribute instances (g-315-97).
    return dict(Counter(features.roles))
