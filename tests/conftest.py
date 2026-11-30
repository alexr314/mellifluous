"""Shared test fixtures.

The default detector pipeline includes a LexiconDetector that, in normal use,
applies built-in defaults plus the user's editable lexicon at
~/.mellifluous/lexicon.txt. We don't want the test suite's expected outputs to
depend on either, so for the whole session we point the file at an empty path
*and* clear the built-in defaults. The hyphen rule (pure and env-independent)
stays active and tested.
"""
import os

import pytest

from mellifluous.detect import lexicon as _lexicon


@pytest.fixture(autouse=True)
def _isolated_runtime(tmp_path, monkeypatch):
    """Give every test its own empty runtime dir so the daemon's queue
    persistence never touches the real ~/.mellifluous or leaks between tests."""
    monkeypatch.setenv("MELLIFLUOUS_RUNTIME_DIR", str(tmp_path))


@pytest.fixture(scope="session", autouse=True)
def _isolated_lexicon(tmp_path_factory):
    empty = tmp_path_factory.mktemp("lexicon") / "lexicon.txt"
    empty.write_text("# intentionally empty for deterministic tests\n")
    old_env = os.environ.get("MELLIFLUOUS_LEXICON")
    os.environ["MELLIFLUOUS_LEXICON"] = str(empty)
    old_defaults = dict(_lexicon.DEFAULT_LEXICON)
    _lexicon.DEFAULT_LEXICON.clear()
    yield
    _lexicon.DEFAULT_LEXICON.update(old_defaults)
    if old_env is None:
        os.environ.pop("MELLIFLUOUS_LEXICON", None)
    else:
        os.environ["MELLIFLUOUS_LEXICON"] = old_env
