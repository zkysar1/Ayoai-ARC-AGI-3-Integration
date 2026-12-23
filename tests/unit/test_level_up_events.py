"""eval/level_up_events.py: which screens stand for a level-up, and when two runs saw the same ones."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "eval"))

from level_up_events import events, load_frames, screen_hash  # noqa: E402

A = [[0, 1], [2, 3]]
B = [[0, 1], [2, 4]]
C = [[5, 5], [5, 5]]


def recording(path: Path, frames: list[list[list[list[int]]]]) -> str:
    """One line a frame, with a scorecard line that holds none at the end."""
    rows: list[dict[str, Any]] = [{"data": {"frame": f}} for f in frames]
    path.write_text("".join(json.dumps(r) + "\n" for r in [*rows, {"data": {"score": 1}}]))
    return str(path)


def test_a_recording_is_read_frame_by_frame_and_layer_by_layer(tmp_path: Path) -> None:
    frames = load_frames(recording(tmp_path / "a", [[A], [B, C]]))
    assert frames == [[((0, 1), (2, 3))], [((0, 1), (2, 4)), ((5, 5), (5, 5))]]


def test_the_screen_hash_covers_every_layer(tmp_path: Path) -> None:
    def hashed(*frames: list[list[list[int]]]) -> str:
        return screen_hash(load_frames(recording(tmp_path / "r", list(frames))))

    assert hashed([A], [B, C]) == hashed([A], [B, C])
    assert len({hashed([A], [B, C]), hashed([A], [C, B]), hashed([A, B], [C]), hashed([A], [B])}) == 4


def test_a_level_up_is_shown_from_the_screen_before_its_move(tmp_path: Path) -> None:
    """level_up_at_action counts the placeholder frame, so action 3 made the recording's third frame."""
    merged = []
    for run, last in (("one", C), ("two", C), ("three", B)):
        game = {"game": "g", "level_up_at_action": [3], "recording": recording(tmp_path / run, [[A], [A, B], [C, last]])}
        merged.append(tmp_path / f"{run}.json")
        merged[-1].write_text(json.dumps({"run": run, "games": [game, {"game": "h"}]}))
    found = list(events([str(p) for p in merged]).values())
    assert len(found) == 1, "same screen before, same first screen after: one event"
    # eval/g37625-causes.json holds such keys, and win_guesses.py skips an event whose key it does not find.
    assert found[0]["event"] == "g-L0-90ed22d9b91e-2830434d1dbb"
    assert found[0]["before"] == tuple(map(tuple, B))
    assert (found[0]["after_first"], found[0]["after_last"]) == (tuple(map(tuple, C)), tuple(map(tuple, C)))
    assert [s["run"] for s in found[0]["seen_in"]] == ["one", "two", "three"]
