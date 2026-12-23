"""`mypy .` has to pass on a plain `uv sync`, with no optional extra installed.

mypy reports a missing package only on a machine that lacks it. When checked code
imports one that only an extra installs, `mypy .` can pass for whoever has the
extra and fail for everyone else, unless pyproject.toml gives the package an
ignore_missing_imports override. numpy did exactly that from 2026-11-06
(aa1786d): it arrives with [offline], through arcengine.

This reads uv.lock, pyproject.toml and the imports. It runs no mypy and needs no
extra, so it gives the same answer on every machine. It covers missing imports
only: without the extra such a package's types are Any, and what strict mypy says
about that shows only when mypy runs without the extra.
"""

from __future__ import annotations

import ast
import re
import tomllib
from pathlib import Path
from typing import Any

import pytest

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


def _imports(path: Path) -> list[ast.Import | ast.ImportFrom]:
    return [
        node
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
        if isinstance(node, ast.Import)
        or (isinstance(node, ast.ImportFrom) and node.module and not node.level)
    ]


def files_mypy_checks(root: Path, exclude: list[str]) -> list[Path]:
    """The files `mypy .` starts from, then the excluded ones their imports lead to."""
    files = {
        ".".join(path.relative_to(root).with_suffix("").parts): path
        for path in python_files(root)
    }
    checked = [
        path
        for path in files.values()  # mypy looks for each entry anywhere in the path
        if not any(re.search(e, path.relative_to(root).as_posix()) for e in exclude)
    ]
    for path in checked:  # grows while it runs
        for node in _imports(path):
            names = [alias.name for alias in node.names]
            if isinstance(node, ast.ImportFrom):
                names = [str(node.module), *(f"{node.module}.{name}" for name in names)]
            checked += [files[n] for n in names if n in files and files[n] not in checked]
    return checked


def uncovered_imports(
    root: Path, lock: dict[str, Any], pyproject: dict[str, Any]
) -> list[str]:
    """'path:line: module' for each import, in a file mypy checks, of a package only
    an extra installs that no ignore_missing_imports override matches."""
    optional = packages_only_in_extras(lock)
    patterns: list[str] = []
    for override in pyproject["tool"]["mypy"]["overrides"]:
        if override.get("ignore_missing_imports"):
            module = override["module"]
            patterns += [module] if isinstance(module, str) else module

    def covered(module: str) -> bool:  # as mypy matches: "a.*" is a and all below it
        return any(
            module == p or (p.endswith(".*") and f"{module}.".startswith(p[:-1]))
            for p in patterns
        )

    def modules(node: ast.Import | ast.ImportFrom) -> list[str]:
        if isinstance(node, ast.ImportFrom):
            return [str(node.module)]
        # `import a.b` needs an override for a as well as for a.b
        parts = [alias.name.split(".") for alias in node.names]
        return [".".join(p[:n]) for p in parts for n in range(1, len(p) + 1)]

    return [
        f"{path.relative_to(root).as_posix()}:{node.lineno}: {module}"
        for path in files_mypy_checks(root, pyproject["tool"]["mypy"]["exclude"])
        for node in _imports(path)
        for module in modules(node)
        if module.partition(".")[0] in optional and not covered(module)
    ]


def test_every_import_from_an_extra_has_an_override() -> None:
    assert uncovered_imports(REPO, _toml("uv.lock"), _toml("pyproject.toml")) == []


# The controls below use an invented lock file: numpy comes only with the extra,
# through arcengine, and requests comes with both.
LOCK = {
    "package": [
        {
            "name": PROJECT,
            "dependencies": [{"name": "requests"}],
            "dev-dependencies": {"dev": [{"name": "pytest"}]},
            "optional-dependencies": {"offline": [{"name": "arcengine"}]},
        },
        {"name": "arcengine", "dependencies": [{"name": "numpy"}, {"name": "requests"}]},
        {"name": "numpy"},
        {"name": "pytest"},
        {"name": "requests"},
    ]
}


def test_control_the_lock_file_tells_the_extras_packages_apart() -> None:
    assert packages_only_in_extras(LOCK) == {"arcengine", "numpy"}


@pytest.mark.parametrize(
    ("patterns", "missing"),
    [
        ([], ["agent/uses.py:4: numpy.linalg", "analysis/used.py:1: numpy", "analysis/used.py:1: numpy.fft"]),
        (["numpy"], ["agent/uses.py:4: numpy.linalg", "analysis/used.py:1: numpy.fft"]),
        (["numpy.linalg", "numpy.fft"], ["analysis/used.py:1: numpy"]),
        (["numpy.*"], []),
        (["numpy", "numpy.*"], []),
    ],
)
def test_control_an_import_without_an_override_is_caught(
    tmp_path: Path, patterns: list[str], missing: list[str]
) -> None:
    for name, text in {
        "agent/uses.py": "import requests\n\ndef load():\n    from numpy.linalg import norm\n    return norm\n",
        "agent/tests/test_more.py": "import numpy\n",  # excluded wherever it is
        "agent/more.py": "from analysis import step\n",
        "analysis/step.py": "from analysis.used import x\n",
        "analysis/used.py": "import numpy.fft\n",  # excluded, but checked code leads to it
        "analysis/probe.py": "import numpy\n",  # excluded and imported by nothing
        "tests/test_it.py": "import numpy\n",
    }.items():
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(text)
    override = {"module": patterns, "ignore_missing_imports": True}
    config = {"tool": {"mypy": {"exclude": ["tests", "analysis"], "overrides": [override]}}}
    assert uncovered_imports(tmp_path, LOCK, config) == missing
