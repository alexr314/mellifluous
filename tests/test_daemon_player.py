"""Unit tests for the daemon's _Player cursor logic (no audio device needed).

We drive the audio callback `_cb` directly against a hand-set buffer, so these
exercise pause/seek math without opening a sounddevice stream.
"""
import numpy as np

from mellifluous.daemon import _Player


def _out(frames):
    return np.zeros((frames, 1), dtype=np.float32)


def _player(n=100, sr=10):
    p = _Player()
    p._sr = sr
    p._pcm = np.arange(n, dtype=np.float32)
    return p


def test_cursor_advances_then_pause_freezes_then_resumes():
    p = _player()
    out = _out(10)
    p._cb(out, 10, None, None)
    assert list(out[:, 0]) == list(range(0, 10))
    assert p._pos == 10

    # pause: callback emits silence and the cursor does not move
    assert p.toggle_pause()["paused"] is True
    out = _out(10)
    p._cb(out, 10, None, None)
    assert not out.any()
    assert p._pos == 10

    # resume: playback continues from where it paused
    assert p.toggle_pause()["paused"] is False
    out = _out(10)
    p._cb(out, 10, None, None)
    assert list(out[:, 0]) == list(range(10, 20))
    assert p._pos == 20


def test_seek_clamps_both_ends():
    p = _player()
    p._pos = 50
    p.seek(-10)            # -100 samples -> clamp to 0
    assert p._pos == 0
    p.seek(10)             # +100 samples -> clamp to len
    assert p._pos == 100
    p._pos = 0
    st = p.seek(3)         # +30 samples
    assert p._pos == 30
    assert st["position"] == 3.0
    assert st["duration"] == 10.0


def test_seek_to_end_finishes_when_producer_done():
    p = _player()
    p._producer_done = True
    assert not p._done.is_set()
    p.seek(100)            # jump to the end
    assert p._pos == 100
    assert p._done.is_set()


def test_seek_back_after_end_unfinishes():
    p = _player()
    p._producer_done = True
    p._pos = 100
    p._done.set()
    p.seek(-5)             # -50 samples -> 50, there's more to play
    assert p._pos == 50
    assert not p._done.is_set()
