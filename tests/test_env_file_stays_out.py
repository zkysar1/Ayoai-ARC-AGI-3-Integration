"""A developer's .env must not decide what the tests see.

main.py loads .env over the environment when it is imported, and test modules import it, so
the keys and switches in a checkout's .env reached every test: SOLVER_V2_STATE_GRAPH=1 there
failed 20 of them. tests/conftest.py turns the loading off.
"""

import os
import runpy
from pathlib import Path

import dotenv

import main

MAIN_PY = Path(__file__).resolve().parents[1] / "main.py"


def test_loading_main_reads_no_env_file(tmp_path, monkeypatch):
    (tmp_path / ".env").write_text("ARC_API_KEY=from-the-env-file\n")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("ARC_API_KEY", "")
    runpy.run_path(str(MAIN_PY))
    assert os.environ["ARC_API_KEY"] == ""
    # The copy of main that the test modules import was loaded with the loading off, too.
    assert main.load_dotenv is dotenv.load_dotenv
