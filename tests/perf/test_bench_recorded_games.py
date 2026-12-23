"""bench_recorded_games.py still runs, and the same frames give the same digests every time."""

from __future__ import annotations

import re

import pytest

from tests.perf import bench_recorded_games


def test_the_digests_do_not_depend_on_the_run(capsys: pytest.CaptureFixture[str]) -> None:
    runs = []
    for _ in range(2):
        bench_recorded_games.main(["--moves", "2"])
        runs.append(re.findall(r"^(\w+) +([\w ]+?) +[\d.]+  ([0-9a-f]{16})$", capsys.readouterr().out, re.M))
    assert runs[0] == runs[1]
    assert len(runs[0]) == 4 * len(bench_recorded_games.ARMS), runs[0]
    wires = [digest for _, row, digest in runs[0] if row.endswith("wire")]
    assert len(wires) == len(set(wires)) == 8, "a wire that sends nothing has one digest for every game"
