"""The part of the house rules (HOUSE_RULES.md) that is enforced while code runs.

House rule 4: a sealed held-out exam game (eval/heldout.json) is not played until
the exam. Every way this repo starts a game refuses one unless the exam flag was
passed:

- local games: make_game() is the only place that calls the simulator's
  arc.make(); main code and analysis scripts all go through it.
- live games: main.py checks heldout_refusal() before it connects, and
  adapters/live_arc_transport.run_live_arc_episode() calls refuse_heldout()
  before it opens a scorecard.

None of this code shows the id of a held-out game that the caller did not ask for:
without_heldout() takes those games out of a list before it is printed, mask_heldout()
masks them where the API answers with something else and the text of that is printed,
make_game() keeps them off the simulator's own list, and a refusal does not repeat the id.

tests/test_house_rules.py checks that no other code creates a game and pins the
seal file's hash; tests/unit/test_heldout_ids_are_not_printed.py checks the output.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable
from pathlib import Path
from typing import Any

HELDOUT_FILE = Path(__file__).resolve().parent / "eval" / "heldout.json"


class HeldOutRefused(RuntimeError):
    """A sealed held-out exam game was requested outside the exam run."""


def heldout_ids() -> set[str]:
    """Short ids (the part before the first '-') of the sealed held-out games."""
    data = json.loads(HELDOUT_FILE.read_text())
    return set(data["heldout"])


def without_heldout(games: Iterable[str]) -> list[str]:
    """The games that may be printed or logged: all of `games` but the held-out ones."""
    sealed = heldout_ids()
    return [game for game in games if game.split("-")[0] not in sealed]


def mask_heldout(text: str) -> str:
    """`text` with every held-out id in it masked, for an answer of the API that is shown as text."""
    for game in heldout_ids():
        text = re.sub(rf"{game}(-\w+)?", "(held-out)", text, flags=re.IGNORECASE)
    return text


def heldout_refusal(game: str, exam: bool) -> str | None:
    """Why `game` may not be played, or None when it may.

    A held-out game is refused unless `exam` is true. Matching is on the short
    id, so a bare short id and a full '<short>-<suffix>' id are treated alike.
    The text leaves the id out: a caller may have taken it from a list, so whoever
    reads the refusal may never have typed it.
    """
    if exam or game.split("-")[0] not in heldout_ids():
        return None
    return (
        "refused: a sealed held-out exam game (house rule 4); "
        "only the exam run may pass --exam"
    )


def refuse_heldout(game: str, exam: bool) -> None:
    """Raise HeldOutRefused when `game` may not be played."""
    refusal = heldout_refusal(game, exam)
    if refusal is not None:
        raise HeldOutRefused(refusal)


def make_game(arc: Any, game: str, exam: bool = False) -> Any:
    """arc.make(game) for an arc_agi.Arcade, refusing a held-out game unless `exam`.

    The only call to arc.make() in this repo outside tests/.
    """
    refuse_heldout(game, exam)
    # Asked for a game it does not have, the simulator logs every game it has. So the
    # held-out ones, all but `game` itself, are off its list while it looks.
    listed = arc.available_environments
    hidden = heldout_ids() - {game.split("-")[0]}
    arc.available_environments = [env for env in listed if env.game_id.split("-")[0] not in hidden]
    try:
        return arc.make(game)
    finally:
        arc.available_environments = listed
