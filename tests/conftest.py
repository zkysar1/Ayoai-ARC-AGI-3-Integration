import logging
import os

import pytest

from structs import FrameData, GameState
from tests.fixtures.mock_ayoai_server import MockAyoaiServer


@pytest.fixture(scope="session", autouse=True)
def clean_test_recordings(tmp_path_factory):
    """Point RECORDINGS_DIR at a directory of this session's own.

    It was tests/recordings, deleted at the start of every session: two sessions in
    one checkout (the suite run in parts, say) deleted each other's files.
    """
    test_recordings_dir = str(tmp_path_factory.mktemp("recordings"))
    os.environ["RECORDINGS_DIR"] = test_recordings_dir
    yield test_recordings_dir


@pytest.fixture
def temp_recordings_dir(tmp_path, monkeypatch):
    test_recordings_dir = str(tmp_path / "recordings")
    os.makedirs(test_recordings_dir)
    monkeypatch.setenv("RECORDINGS_DIR", test_recordings_dir)
    return test_recordings_dir


@pytest.fixture
def play_in_tmp_dir(tmp_path, monkeypatch):
    """Run main() for real without touching the checkout.

    _play opens logs.log with mode "w" in the working directory, so run from the repo
    root it erases the log of the last real run there, and it adds handlers to the root
    logger and leaves them, so every later test's log lines follow into that file.
    """
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("RECORDINGS_DIR", str(tmp_path / "recordings"))
    root = logging.getLogger()
    handlers, level = list(root.handlers), root.level
    yield tmp_path
    for handler in list(root.handlers):
        if handler not in handlers:
            root.removeHandler(handler)
            handler.close()
    root.setLevel(level)


@pytest.fixture
def sample_frame():
    return FrameData(
        game_id="test-game",
        frame=[[[1, 2], [3, 4]]],
        state=GameState.NOT_FINISHED,
        score=5,
    )


@pytest.fixture
def use_env_vars(monkeypatch):
    try:
        from dotenv import load_dotenv

        load_dotenv()
    except ImportError:
        pass

    if not os.environ.get("ARC_API_KEY"):
        monkeypatch.setenv("ARC_API_KEY", "test-key")
    if not os.environ.get("OPENAI_API_KEY"):
        monkeypatch.setenv("OPENAI_API_KEY", "test-openai-key")
    if not os.environ.get("SCHEME"):
        monkeypatch.setenv("SCHEME", "https")
    if not os.environ.get("HOST"):
        monkeypatch.setenv("HOST", "three.arcprize.org")
    if not os.environ.get("PORT"):
        monkeypatch.setenv("PORT", "443")


@pytest.fixture
def mock_ayoai_server():
    """Yields a started MockAyoaiServer bound to a free localhost port.

    g-315-12: lets streaming-decision tests run without the real AyoAI
    backend. The server speaks the AyoaiV1 surface
    (POST /AyoStreamingUpdates) and replays scripted responses queued by
    the test. Stopped automatically on fixture teardown.
    """
    server = MockAyoaiServer()
    server.start()
    try:
        yield server
    finally:
        server.stop()
