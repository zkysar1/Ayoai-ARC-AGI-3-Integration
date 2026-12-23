"""`mypy .` has to pass on a plain `uv sync`, with no optional extra installed.

mypy reports a missing package only on a machine that lacks it. Code that imports
a package only an extra installs therefore passes for whoever has the extra, and
fails the required `uv run mypy .` for everyone else, unless pyproject.toml gives
the package an ignore_missing_imports override. numpy did exactly that from
2026-11-06 (aa1786d): it arrives with [offline], through arcengine.

This reads uv.lock, pyproject.toml and the imports. It runs no mypy and needs no
extra, so it gives the same answer on every machine.
"""

from __future__ import annotations

import ast
import tomllib
from pathlib import Path
from typing import Any

from tests.test_house_rules import python_files

REPO = Path(__file__).resolve().parents[1]
PROJECT = "ayoai-arc-agi-3-integration"


def _toml(name: str) -> dict[str, Any]:
    with (REPO / name).open("rb") as f:
        return tomllib.load(f)


def packages_only_in_extras(lock: dict[str, Any]) -> set[str]:
    """Import names of the packages a plain `uv sync` leaves out.

    The import name is taken to be the package name with "-" as "_". A package
    imported under another name (pillow, as PIL) is not recognised."""
    packages = {p["name"]: p for p in lock["package"]}
    root = packages[PROJECT]

    def closure(dependencies: list[dict[str, Any]]) -> set[str]:
        found: set[str] = set()
        queue = [d["name"] for d in dependencies]
        while queue:
            name = queue.pop()
            if name not in found:
                found.add(name)
                queue += [d["name"] for d in packages[name].get("dependencies", [])]
        return found

    always = closure(root["dependencies"] + root["dev-dependencies"]["dev"])
    extras = closure([d for deps in root["optional-dependencies"].values() for d in deps])
    return {name.replace("-", "_") for name in extras - always}


def uncovered_imports(
    root: Path, lock: dict[str, Any], pyproject: dict[str, Any]
) -> list[str]:
    """'path:line: package' for each import, outside tests/, of a package only an
    extra installs that has no ignore_missing_imports override."""
    optional = packages_only_in_extras(lock)
    covered: set[str] = set()
    for override in pyproject["tool"]["mypy"]["overrides"]:
        if override.get("ignore_missing_imports"):
            module = override["module"]
            covered.update([module] if isinstance(module, str) else module)
    out: list[str] = []
    for path in python_files(root):
        rel = path.relative_to(root)
        if rel.parts[0] == "tests":
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
                names = [node.module]
            else:
                continue
            for package in {name.partition(".")[0] for name in names}:
                if package in optional and package not in covered:
                    out.append(f"{rel.as_posix()}:{node.lineno}: {package}")
    return out


def test_every_import_from_an_extra_has_an_override() -> None:
    assert uncovered_imports(REPO, _toml("uv.lock"), _toml("pyproject.toml")) == []


def test_control_import_without_an_override_is_caught(tmp_path: Path) -> None:
    (tmp_path / "agent").mkdir()
    (tmp_path / "agent" / "uses.py").write_text(
        "import json\n\ndef load():\n    from numpy.linalg import norm\n    return norm\n"
    )
    lock, pyproject = _toml("uv.lock"), _toml("pyproject.toml")
    assert "numpy" in packages_only_in_extras(lock)
    assert "requests" not in packages_only_in_extras(lock)
    assert uncovered_imports(tmp_path, lock, pyproject) == []
    pyproject["tool"]["mypy"]["overrides"] = [
        o for o in pyproject["tool"]["mypy"]["overrides"] if "numpy" not in o["module"]
    ]
    assert uncovered_imports(tmp_path, lock, pyproject) == ["agent/uses.py:4: numpy"]
