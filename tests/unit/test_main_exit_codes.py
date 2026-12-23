"""Regression guard: main.py must report failures through its EXIT CODE — g-315-512.

Every abort path in main() used to `return` from a `-> None` function that
__main__ called bare, so a run that never played a single tick exited 0. A
failed run was indistinguishable from a clean one to any automated caller.
That is not hypothetical: it masked three consecutive real failures on
2026-07-28 (AyoAI cold-start ReadTimeouts, g-315-509), each of which looked
like a successful run.

`world/conventions/arc-agi-3-api.md` documented the workaround — "check for the
`AyoAI session OPEN FAILED` line rather than the exit code" — but that requires
a HUMAN reading the log. These runs are backgrounded, where the exit code IS
the completion signal, so the workaround never covered the real invocation
shape.

Two tests, deliberately different in kind:

  1. A FUNCTIONAL test that runs the real entry point against a closed local
     port and asserts a specific non-zero code. It exercises the actual
     `sys.exit(main())` plumbing end to end. Hermetic — 127.0.0.1:9 refuses
     instantly, so there is no network dependency and no ARC rate-limit cost.

  2. A STRUCTURAL test that walks the AST of every main.py function that returns
     an exit code (main() and _play(), which holds the abort paths) and asserts
     no `return` inside them is bare or gives None. This is the durable guard:
     the functional test covers ONE path, but the defect class is "someone adds
     a new abort path and writes a bare `return`".

Verified before trusting these (guard-1475 — prove a regression test fails with
the fix removed): with `sys.exit(main())` reverted to `main()`, the functional
case below exits 0 instead of 2.
"""

from __future__ import annotations

import ast
import os
import subprocess
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
_MAIN_PY = _REPO_ROOT / "main.py"

# Mirrors the EXIT_* constants in main.py. Deliberately duplicated as literals
# rather than imported: importing them would make this test pass for ANY value,
# including a regression back to 0 (the exact blindness that let the sibling
# DEFAULT_HTTP_TIMEOUT_S test pass at a broken value in g-315-509).
_EXIT_OK = 0
_EXIT_ARC_UPSTREAM = 2


def test_main_exits_nonzero_when_arc_upstream_unreachable(tmp_path: Path) -> None:
    """The real entry point must surface an unreachable ARC API as a non-zero code.

    127.0.0.1:9 (discard) refuses immediately, so this drives the abort path for
    an ARC API that is down — `requests.exceptions.RequestException` ->
    EXIT_ARC_UPSTREAM — without touching the network or consuming an ARC scorecard. It runs from an
    empty directory: main.py loads .env from the working directory over the
    environment below, and writes logs.log there.
    """
    env = os.environ.copy()
    env.update(
        {
            "SCHEME": "http",
            "HOST": "127.0.0.1",
            "PORT": "9",
            "ARC_API_KEY": "dummy-key-unused-connection-refused",
        }
    )
    proc = subprocess.run(
        [sys.executable, str(_MAIN_PY), "--game", "ls20-test"],
        cwd=str(tmp_path),
        capture_output=True,
        text=True,
        timeout=120,
        env=env,
    )

    assert proc.returncode != _EXIT_OK, (
        "main.py exited 0 after failing to reach the ARC API — a failed run is "
        "reporting success to its caller. Check that __main__ does "
        "`sys.exit(main())`, not a bare `main()`. stderr tail: "
        + proc.stderr[-400:]
    )
    assert proc.returncode == _EXIT_ARC_UPSTREAM, (
        f"expected EXIT_ARC_UPSTREAM={_EXIT_ARC_UPSTREAM} for an unreachable "
        f"ARC API, got {proc.returncode}. stderr tail: " + proc.stderr[-400:]
    )


def _main_function_node() -> ast.FunctionDef:
    tree = ast.parse(_MAIN_PY.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "main":
            return node
    raise AssertionError("main() not found in main.py")


def _functions_that_return_an_int() -> list[ast.FunctionDef]:
    """main.py's top-level `-> int` functions: main() and what it takes its exit code from.

    Read from the annotations and not named here: the abort paths moved from
    main() to _play() once, and a guard that named main() went on passing over a
    body with none of them in it.
    """
    tree = ast.parse(_MAIN_PY.read_text(encoding="utf-8"))
    return [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and node.returns is not None
        and ast.unparse(node.returns) == "int"
    ]


def _returns_directly_inside(fn: ast.FunctionDef) -> list[ast.Return]:
    """Every `return` lexically in `fn`, EXCLUDING nested function bodies.

    A nested helper is allowed to `return` bare — it is not a process exit
    path. Only the function's own returns become the exit code.
    """
    found: list[ast.Return] = []

    def walk(node: ast.AST) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
                continue  # nested scope — its returns are not exit codes
            if isinstance(child, ast.Return):
                found.append(child)
            walk(child)

    walk(fn)
    return found


def test_no_bare_return_in_main() -> None:
    """No abort path of main.py may `return` without a code.

    This is the guard that scales: the functional test above reaches ONE abort
    path, but a bare `return` added to any of the others silently reintroduces
    the exit-0 defect on that path alone. A partially truthful exit code is worse
    than a uniformly untruthful one, because a caller that learns to trust it
    gets misled by whichever path was missed.
    """
    returns = [
        (fn.name, r)
        for fn in _functions_that_return_an_int()
        for r in _returns_directly_inside(fn)
    ]
    aborts = [
        r
        for _, r in returns
        if isinstance(r.value, ast.Name) and r.value.id.startswith("EXIT_")
    ]
    assert aborts, (
        "no `-> int` function of main.py returns an EXIT_* constant: the abort "
        "paths have moved, and this test checks nothing. Point it at them."
    )
    bare = [
        f"{name}() line {r.lineno}"
        for name, r in returns
        if r.value is None or ast.unparse(r.value) == "None"
    ]
    assert not bare, (
        "`return` without a code in " + ", ".join(bare)
        + " — that makes the abort path exit 0, so a failed run reports "
        "success. Return one of the EXIT_* constants instead."
    )


def test_main_is_annotated_to_return_an_exit_code() -> None:
    """main() must be `-> int`, and __main__ must pass it to sys.exit().

    Either half alone is inert: returning codes nobody reads changes nothing,
    and `sys.exit(main())` on a `-> None` function always exits 0.
    """
    fn = _main_function_node()
    assert fn.returns is not None and getattr(fn.returns, "id", None) == "int", (
        "main() must be annotated `-> int` so its return value is understood "
        "as a process exit code"
    )

    source = _MAIN_PY.read_text(encoding="utf-8")
    assert "sys.exit(main())" in source, (
        "__main__ must call `sys.exit(main())` — a bare `main()` discards the "
        "exit code and always exits 0 (this is exactly the g-315-512 defect)"
    )


# ---------- g-376-254: the codes of the play loop's own aborts ---------- #


def test_each_exit_code_is_its_own_number_and_one_is_the_crash() -> None:
    """guard-4563: a code two failures share cannot be told apart by its reader.

    The table is duplicated here as literals (see the top of this file). The last
    assertion makes a NEW EXIT_* constant fail this test until it is added to the
    table, so a later abort path cannot quietly reuse a number.

    1 is EXIT_CRASHED, on purpose the number Python itself exits with on an
    uncaught traceback (g-376-337): a caller reads one "crashed" whether or not the
    loop caught the exception, and a failure the client diagnosed never takes it.
    130 is 128 plus SIGINT, the number a shell reports for a command stopped by Ctrl-C.
    """
    import main

    expected = {
        "EXIT_OK": 0,
        "EXIT_CRASHED": 1,
        "EXIT_ARC_UPSTREAM": 2,
        "EXIT_AYOAI_SESSION_OPEN": 3,
        "EXIT_AYOAI_STREAMING": 4,
        "EXIT_HELDOUT_REFUSED": 5,
        "EXIT_PLAY_ABORTED": 6,
        "EXIT_INTERRUPTED": 130,
    }
    assert {name: getattr(main, name) for name in expected} == expected
    assert len(set(expected.values())) == len(expected)
    diagnosed = set(expected) - {"EXIT_OK", "EXIT_CRASHED"}
    assert all(expected[name] >= 2 for name in diagnosed)  # 1 belongs to the crash alone
    assert {n for n in vars(main) if n.startswith("EXIT_")} == set(expected)


def _play_function_node() -> ast.FunctionDef:
    tree = ast.parse(_MAIN_PY.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "_play":
            return node
    raise AssertionError("_play() not found in main.py")


def test_play_ends_by_returning_the_exit_code_run_episodes_reported() -> None:
    """_play's last statement hands back what the episodes reported, not EXIT_OK.

    A `return EXIT_OK` as its last line would turn every aborted run back into a
    success (g-376-254). test_main_play_exit_codes.py runs _play to its return
    for every way a run ends, but only with the --random decider (g-376-428).
    This reads the source instead, so it also holds for the branches --random
    never takes: the returned name is bound exactly once, by the run_episodes()
    unpack, so a `play_exit_code = EXIT_OK` added under another decider's flag
    fails here.
    """
    fn = _play_function_node()
    last = fn.body[-1]
    assert isinstance(last, ast.Return) and isinstance(last.value, ast.Name), (
        "_play must end with `return <name>`"
    )
    assert not last.value.id.startswith("EXIT_"), (
        f"_play ends with `return {last.value.id}`, a fixed code: an aborted "
        "run would exit as that code whatever the episodes reported"
    )
    reported = {
        elt.id
        for node in ast.walk(fn)
        if isinstance(node, ast.Assign)
        and isinstance(node.value, ast.Call)
        and isinstance(node.value.func, ast.Name)
        and node.value.func.id == "run_episodes"
        for target in node.targets
        if isinstance(target, ast.Tuple)
        for elt in target.elts
        if isinstance(elt, ast.Name)
    }
    assert last.value.id in reported, (
        f"_play returns {last.value.id!r}, which is not unpacked from run_episodes()"
    )
    bindings = [
        node
        for node in ast.walk(fn)
        if isinstance(node, ast.Name)
        and node.id == last.value.id
        and isinstance(node.ctx, ast.Store)
    ]
    assert len(bindings) == 1, (
        f"_play binds {last.value.id!r} {len(bindings)} times; it must be bound "
        "once, by the run_episodes() unpack, so nothing between the call and the "
        "return can overwrite what the episodes reported"
    )
