"""The first moves of the recorded games this repo holds, for tests that want real frames.

A recording of a live game lies in recordings/, which is gitignored, so a test that needs
one does not run on a fresh clone. eval/parity holds 2,001 moves of each of the first dev
games, played offline (format: eval/decision-parity.md), and these run everywhere.
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path
from typing import Any

from structs import GameAction

PARITY_DIR = Path(__file__).resolve().parents[2] / "eval" / "parity"


def recorded_frames(game: str, moves: int) -> list[dict[str, Any]]:
    """The frame before the first move and the one each of the first ``moves`` moves led to.

    ``action_input`` holds the move that led to the frame: its id, 0 (RESET) for the first, and
    the x and y of a click. The engine's own offline frames read 0 there throughout; the moves are
    recorded beside them.
    """
    frames: list[dict[str, Any]] = []
    with gzip.open(PARITY_DIR / f"{game}.jsonl.gz", "rt", encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            if row["kind"] != "step":
                continue
            if not frames:
                frames.append({**row["latest"], "action_input": {"id": 0}})
            move = row["action"]
            clicked = {axis: move[axis] for axis in ("x", "y") if axis in move}
            frames.append({**row["appended"], "action_input": {"id": GameAction[move["name"]].value, "data": clicked}})
            if len(frames) > moves:
                break
    return frames
