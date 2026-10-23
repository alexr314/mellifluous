"""Resident TTS daemon: keeps the model warm and serializes playback.

A single long-running process holds the Qwen3-TTS model in memory (loading it
costs ~1.5 s, so we pay that once) and owns the audio output device. Clients
(`mellifluous-say`) connect over a Unix socket and enqueue short messages; the
daemon plays them one at a time, in order, never overlapping.

Design notes
------------
- **One model, many voices.** A voice is a clone reference (a WAV clip), not a
  separate set of weights, so all voices share the single loaded model. We keep
  one warmed `Reader` per voice in a dict; the first use of a voice pays a small
  one-time clone cost.
- **Serialized playback.** A worker thread drains a queue and calls `speak()`
  (which blocks until the audio finishes). Concurrent requests from multiple
  Claude Code sessions therefore queue instead of colliding.
- **Gap between messages.** We leave a configurable silence (default 5 s)
  between consecutive messages so a burst doesn't run together. Isolated
  messages arriving after a lull are not delayed.
- **Announce on change.** When the speaker `name` differs from the previous
  message's, we prepend "Message from <name>." so you can tell sessions apart;
  within a run from the same source it stays quiet.
- **Hold mode.** When `hold` is on, nothing auto-plays: messages pile up in the
  queue until something is explicitly played (e.g. from the menu-bar app). This
  lets messages accumulate quietly while you're away. Off by default, so the
  daemon's standalone behaviour is unchanged.
- **Pause / seek.** The message currently being voiced runs in a `_Player` that
  plays from a movable cursor over a growing buffer, so `toggle` pauses/resumes
  it and `seek` jumps ±N seconds — all without re-synthesizing.

Protocol: newline-delimited JSON over a Unix socket. One request per line:
  {"cmd": "say", "text": "...", "voice": "scott", "name": "backend",
   "cwd": "/path", "play": false}
                       -> enqueue (play=true plays it now, even in hold mode);
                          reply {"ok": true, "id": N, "queued": M}
  {"cmd": "list"}      -> {"ok": true, "hold": bool, "playing": id|null,
                           "items": [{"id", "name", "text", "cwd", "state"}, ...]}
  {"cmd": "play", "id": N}      -> play that message next; {"ok": bool}
  {"cmd": "play_all", "ids": [N, ...]} -> play those in order, even in hold
                          mode (menu-bar "Play all from <focus>"); {"ok", "playing": K}
  {"cmd": "dismiss", "id": N}   -> drop one message (aborts it if playing); {"ok": bool}
  {"cmd": "dismiss_many", "ids": [N, ...]} -> drop a set ("Dismiss all from
                          <focus>"); {"ok": true, "dismissed": K}
  {"cmd": "dismiss_all"}        -> clear the queue; {"ok": true, "dismissed": N}
  {"cmd": "hold", "hold": bool} -> set hold mode; {"ok": true, "hold": bool}
  {"cmd": "stop"}      -> cut off the current message; the queue is kept
  {"cmd": "next"}      -> skip to the next message (⌘⌥N); forward through review
                          history if reviewing, else the next queued one
  {"cmd": "back"}      -> replay the previous message (⌘⌥B); repeat walks further back
  {"cmd": "toggle"}    -> play/pause the current message; {"ok", "paused", "position", "duration"}
  {"cmd": "seek", "seconds": N} -> move the cursor ±N s; {"ok", "paused", "position", "duration"}
  {"cmd": "status"}    -> {"ok": true, "queued": N, "hold": bool, "paused": bool, "voices": [...]}
  {"cmd": "ping"}      -> {"ok": true}
Response is a single JSON line.
"""
from __future__ import annotations

import json
import logging
import os
import socket
import sys
import threading
import time
from pathlib import Path
from typing import Iterable, Optional

import numpy as np


def runtime_dir() -> Path:
    d = Path(os.environ.get("MELLIFLUOUS_RUNTIME_DIR", Path.home() / ".mellifluous"))
    d.mkdir(parents=True, exist_ok=True)
    return d


def socket_path() -> Path:
    return runtime_dir() / "daemon.sock"


DEFAULT_VOICE = os.environ.get("MELLIFLUOUS_VOICE", "scott")
GAP_SECONDS = float(os.environ.get("MELLIFLUOUS_GAP", "5"))
HISTORY_MAX = int(os.environ.get("MELLIFLUOUS_HISTORY", "30"))  # replayable back-history depth
# Dev/test: skip model load + audio, simulate playback duration instead.
_FAKE_AUDIO = bool(os.environ.get("MELLIFLUOUS_FAKE_AUDIO"))
# Hold-by-default: incoming messages queue silently instead of auto-playing.
# This is the point of the menu-bar workflow (auto-play is the thing we're
# replacing). Set MELLIFLUOUS_HOLD=0 to restore immediate auto-play.
_HOLD_DEFAULT = os.environ.get("MELLIFLUOUS_HOLD", "1").lower() not in ("0", "false", "no", "off", "")

log = logging.getLogger("mellifluous.daemon")


def _refresh_audio_devices() -> Optional[str]:
    """Re-read the current audio device list and system default output.

    PortAudio enumerates devices once at initialization and caches the default,
    so a long-running daemon that started before you connected AirPods keeps
    routing to the old default (the built-in speakers) — the newly-connected
    device may not even be in its list. Cycling terminate/initialize refreshes
    that view so the next stream follows whatever the system default is *now*.

    Safe only when no stream is open; playback is serialized, so we call this
    between messages (at the top of a fresh playback). Returns the resolved
    output device name for logging, or None on failure (we then fall back to
    PortAudio's current default rather than crash playback).
    """
    import sounddevice as sd
    try:
        try:
            sd._terminate()
        except Exception:
            pass
        sd._initialize()
        return sd.query_devices(kind="output").get("name")
    except Exception:
        log.exception("audio device refresh failed; using current default")
        return None


class Speaker:
    """Owns the warmed Readers and the serialized playback queue."""

    def __init__(self, *, default_voice: str = DEFAULT_VOICE, gap: float = GAP_SECONDS,
                 hold: bool = False):
        self.default_voice = default_voice
        self.gap = gap
        self._readers: dict[str, object] = {}
        self._readers_lock = threading.Lock()
        # Queue model: an ordered list of items, each
        #   {"id": int, "text": str, "voice": str|None, "name": str|None,
        #    "state": "queued"|"playing"}
        # guarded by a Condition so the worker can sleep until there's something
        # to do — a fresh item (live mode) or an explicit play request.
        self._items: list[dict] = []
        self._next_id = 0
        self._cv = threading.Condition()
        self._hold = hold                       # don't auto-play; wait to be driven
        self._play_now: Optional[int] = None     # id explicitly requested to play next
        self._play_batch: list[int] = []         # ids to play in order ("Play all from <focus>")
        self._playing_id: Optional[int] = None
        # Recently-played messages, oldest first, for the ⌘⌥B/⌘⌥N "back / next"
        # review. In-memory only (not persisted), capped at _HISTORY_MAX.
        self._history: list[dict] = []
        self._hist_cursor: Optional[int] = None   # None = live; else an index into _history
        self._replay: Optional[dict] = None       # a synthetic (history) item to play next
        self._skip_gap = False                    # skip the inter-message gap once (for skips/replays)
        self._last_name: Optional[str] = None
        self._last_finished = 0.0
        # Set by stop/dismiss: aborts the in-flight message's playback (and the
        # gap-wait before it). Cleared when the worker pulls the next message.
        self._stop = threading.Event()
        # The player for the message currently being voiced, so pause/seek
        # controls can reach it. None when nothing is playing.
        self._current_player: Optional["_Player"] = None
        self._player_lock = threading.Lock()
        self._last_device: Optional[str] = None   # last logged output device
        self._load_persisted()                    # restore the queue across restarts
        self._worker = threading.Thread(target=self._run, name="speaker", daemon=True)

    def start(self) -> None:
        self._worker.start()

    def enqueue(self, *, text: str, voice: Optional[str], name: Optional[str],
                cwd: Optional[str] = None, play_now: bool = False) -> dict:
        with self._cv:
            self._next_id += 1
            item = {"id": self._next_id, "text": text, "voice": voice,
                    "name": name, "cwd": cwd, "state": "queued"}
            self._items.append(item)
            if play_now:
                # Deliberate "say this now" (e.g. ⌘⌥R clipboard read): play it
                # even in hold mode, ahead of anything else queued.
                self._play_now = item["id"]
            queued = sum(1 for x in self._items if x["state"] == "queued")
            self._persist()
            self._cv.notify_all()
        return {"id": item["id"], "queued": queued, "playing_now": play_now}

    def play(self, msg_id: int) -> bool:
        """Request that a specific message be played next (now, if idle)."""
        with self._cv:
            if not any(x["id"] == msg_id for x in self._items):
                return False
            self._play_now = msg_id
            self._cv.notify_all()
            return True

    def play_all(self, ids: list[int]) -> int:
        """Queue a batch of messages to play in the given order (e.g. "Play all
        from <focus>"). Filters to ids still queued; plays even in hold mode."""
        with self._cv:
            queued = {x["id"] for x in self._items if x["state"] == "queued"}
            self._play_batch = [i for i in ids if i in queued]
            self._cv.notify_all()
            return len(self._play_batch)

    # --- back / next review (⌘⌥B / ⌘⌥N) ---

    def _synthetic(self, h: dict) -> dict:
        """A one-off 'play this text now' item (a history replay), not in the queue."""
        return {"_synthetic": True, "id": -1, "text": h.get("text", ""),
                "voice": h.get("voice"), "name": h.get("name"), "cwd": h.get("cwd"),
                "state": "playing"}

    def _push_history(self, item: dict) -> None:
        self._history.append({k: item.get(k) for k in ("text", "voice", "name", "cwd")})
        if len(self._history) > HISTORY_MAX:
            del self._history[:-HISTORY_MAX]

    def back(self) -> dict:
        """Replay the previous message; repeated calls walk further back."""
        with self._cv:
            if not self._history:
                return {"ok": False, "error": "no history"}
            if self._hist_cursor is None:
                self._hist_cursor = len(self._history) - 1
            else:
                self._hist_cursor = max(0, self._hist_cursor - 1)
            self._replay = self._synthetic(self._history[self._hist_cursor])
            self._skip_gap = True
            self._stop.set()                      # interrupt whatever's playing
            self._cv.notify_all()
            return {"ok": True, "index": self._hist_cursor, "of": len(self._history)}

    def next(self) -> dict:
        """Skip to the next message. While reviewing history, step forward through
        it and then resume the live queue; otherwise skip the current queued
        message and play the next queued one."""
        with self._cv:
            if self._hist_cursor is not None:
                self._hist_cursor += 1
                if self._hist_cursor <= len(self._history) - 1:
                    self._replay = self._synthetic(self._history[self._hist_cursor])
                    self._skip_gap = True
                    self._stop.set()
                    self._cv.notify_all()
                    return {"ok": True, "index": self._hist_cursor, "of": len(self._history)}
                self._hist_cursor = None           # walked past the newest — back to live
            nxt = next((x for x in self._items if x["state"] == "queued"), None)
            self._skip_gap = True
            self._stop.set()                       # cut the current one short
            if nxt is not None:
                self._play_now = nxt["id"]
            self._cv.notify_all()
            return {"ok": True, "next": nxt["id"] if nxt else None}

    def dismiss(self, msg_id: int) -> bool:
        """Drop one message. If it's currently playing, cut it off."""
        with self._cv:
            item = next((x for x in self._items if x["id"] == msg_id), None)
            if item is None:
                return False
            if item["state"] == "playing":
                self._stop.set()              # worker aborts + removes it
            else:
                self._items = [x for x in self._items if x["id"] != msg_id]
                if self._play_now == msg_id:
                    self._play_now = None
                self._play_batch = [i for i in self._play_batch if i != msg_id]
            self._persist()
            self._cv.notify_all()
            return True

    def dismiss_many(self, ids: list[int]) -> int:
        """Drop a set of messages (e.g. "Dismiss all from <focus>"). Cuts off
        the current message if it's in the set; the worker then removes it."""
        with self._cv:
            idset = set(ids)
            if any(x["id"] in idset and x["state"] == "playing" for x in self._items):
                self._stop.set()
            before = len(self._items)
            # Remove queued targets now; leave a playing target for the worker.
            self._items = [x for x in self._items
                           if x["id"] not in idset or x["state"] == "playing"]
            self._play_batch = [i for i in self._play_batch if i not in idset]
            if self._play_now in idset:
                self._play_now = None
            self._persist()
            self._cv.notify_all()
            return before - len(self._items)

    def dismiss_all(self) -> int:
        """Clear the whole queue (and cut off anything playing)."""
        with self._cv:
            n = len(self._items)
            if any(x["state"] == "playing" for x in self._items):
                self._stop.set()
            self._items = []
            self._play_now = None
            self._play_batch = []
            self._persist()
            self._cv.notify_all()
        return n

    def stop(self) -> None:
        """Cut off the currently-playing message ("stop talking").

        Aborts the in-flight audio; the worker removes that one message and, in
        hold mode, goes back to waiting. The queued backlog is left intact —
        clearing the queue is the separate, deliberate ``dismiss_all``.
        """
        self._stop.set()
        with self._cv:
            self._play_now = None      # also cancel any pending explicit play
            self._play_batch = []      # ...and cancel the rest of a "Play all" run
            self._cv.notify_all()

    def set_hold(self, hold: bool) -> bool:
        with self._cv:
            self._hold = bool(hold)
            self._cv.notify_all()
            return self._hold

    def toggle_pause(self) -> Optional[dict]:
        """Toggle play/pause on the current message. None if nothing is playing."""
        with self._player_lock:
            p = self._current_player
        return p.toggle_pause() if p is not None else None

    def play_pause_or_next(self) -> dict:
        """⌘⌥P semantics: pause/resume what's playing; if nothing is playing,
        start the next queued message (so the hotkey is never a no-op)."""
        st = self.toggle_pause()
        if st is not None:
            return {"ok": True, **st}
        with self._cv:
            item = next((x for x in self._items if x["state"] == "queued"), None)
            if item is None:
                return {"ok": False, "error": "nothing playing or queued"}
            self._play_now = item["id"]
            self._cv.notify_all()
            played = item["id"]
        return {"ok": True, "played": played}

    def seek(self, seconds: float) -> Optional[dict]:
        """Move the playback cursor by `seconds` (signed). None if nothing playing."""
        with self._player_lock:
            p = self._current_player
        return p.seek(seconds) if p is not None else None

    def _is_paused(self) -> bool:
        with self._player_lock:
            p = self._current_player
        return bool(p and p.is_paused())

    def list_items(self) -> dict:
        with self._cv:
            return {
                "ok": True,
                "hold": self._hold,
                "playing": self._playing_id,
                "paused": self._is_paused(),
                "items": [
                    {"id": x["id"], "name": x["name"], "text": x["text"],
                     "cwd": x.get("cwd"), "state": x["state"]}
                    for x in self._items
                ],
            }

    def status(self) -> dict:
        with self._cv:
            queued = sum(1 for x in self._items if x["state"] == "queued")
            hold = self._hold
        with self._readers_lock:
            voices = sorted(self._readers)
        return {"ok": True, "queued": queued, "hold": hold,
                "paused": self._is_paused(), "voices": voices}

    # --- persistence (survive daemon restarts + crashes) ---

    def _queue_path(self) -> Path:
        return runtime_dir() / "queue.json"

    def _persist(self) -> None:
        """Write the queue to disk. Caller must hold self._cv.

        Only the durable fields are saved (not transient play/pause state); an
        atomic temp-write + replace avoids leaving a half-written file.
        """
        data = {
            "next_id": self._next_id,
            "items": [{k: x.get(k) for k in ("id", "text", "voice", "name", "cwd")}
                      for x in self._items],
        }
        path = self._queue_path()
        tmp = path.with_name(path.name + ".tmp")
        try:
            tmp.write_text(json.dumps(data))
            tmp.replace(path)
        except OSError:
            log.exception("failed to persist queue to %s", path)

    def _load_persisted(self) -> None:
        """Restore the queue saved by a previous run. Everything comes back as
        'queued' (nothing is mid-play after a restart)."""
        try:
            data = json.loads(self._queue_path().read_text())
        except (OSError, ValueError):
            return
        loaded = []
        for x in data.get("items", []):
            if isinstance(x, dict) and "id" in x:
                loaded.append({"id": int(x["id"]), "text": x.get("text", ""),
                               "voice": x.get("voice"), "name": x.get("name"),
                               "cwd": x.get("cwd"), "state": "queued"})
        self._items = loaded
        self._next_id = max(int(data.get("next_id", 0)),
                            max((it["id"] for it in loaded), default=0))
        if loaded:
            log.info("restored %d queued message(s) from %s", len(loaded), self._queue_path())

    def _reader_for(self, voice: str):
        with self._readers_lock:
            r = self._readers.get(voice)
        if r is not None:
            return r
        # Build + warm outside the lock could double-load on a race; keep it
        # simple and load under the lock. Warming is cheap once the model is
        # cached process-wide (all voices share one model).
        with self._readers_lock:
            r = self._readers.get(voice)
            if r is None:
                from mellifluous import Reader

                log.info("loading voice %r", voice)
                t = time.time()
                r = Reader(engine="local", voice=voice)
                r.warm()
                log.info("  voice %r ready in %.1fs", voice, time.time() - t)
                self._readers[voice] = r
            return r

    def _run(self) -> None:
        # Warm the default voice up front so the very first message is snappy.
        if not _FAKE_AUDIO:
            try:
                self._reader_for(self.default_voice)
            except Exception:
                log.exception("failed to warm default voice %r", self.default_voice)

        while True:
            item = self._take_next()
            synthetic = item.get("_synthetic")     # a ⌘⌥B history replay, not a queue item
            # Fresh message: a stop from the past does not pre-empt it.
            self._stop.clear()
            with self._cv:
                if not synthetic:
                    item["state"] = "playing"
                    self._playing_id = item["id"]
                    self._hist_cursor = None        # playing live queue content exits review
                self._cv.notify_all()
            try:
                self._play(item)
            except Exception:
                log.exception("playback failed for item %r", item)
            with self._cv:
                self._playing_id = None
                if not synthetic:
                    self._items = [x for x in self._items if x["id"] != item["id"]]
                    self._push_history(item)        # now replayable via ⌘⌥B
                    self._persist()
                self._last_finished = time.time()
                self._cv.notify_all()

    def _take_next(self) -> dict:
        """Block until there's a message to play; return it (still in the list).

        An explicit play request (set via ``play``) wins; otherwise, in live
        mode, the first queued message. In hold mode with no explicit request,
        we wait.
        """
        with self._cv:
            while True:
                if self._replay is not None:        # ⌘⌥B / ⌘⌥N history replay wins
                    item, self._replay = self._replay, None
                    return item
                if self._play_now is not None:
                    target, self._play_now = self._play_now, None
                    item = next((x for x in self._items if x["id"] == target), None)
                    if item is not None and item["state"] == "queued":
                        return item
                    # requested item vanished or is already playing; fall through
                # Batch ("Play all from <focus>"): take the next still-queued id,
                # skipping any that vanished. Plays even in hold mode.
                while self._play_batch:
                    target = self._play_batch.pop(0)
                    item = next((x for x in self._items if x["id"] == target), None)
                    if item is not None and item["state"] == "queued":
                        return item
                if not self._hold:
                    item = next((x for x in self._items if x["state"] == "queued"), None)
                    if item is not None:
                        return item
                self._cv.wait()

    def _play(self, item: dict) -> None:
        text = (item.get("text") or "").strip()
        if not text:
            return
        voice = item.get("voice") or self.default_voice
        name = item.get("name") or None

        # Gap between consecutive messages (skip if we've been idle a while, or
        # if a skip/replay asked to jump straight in). A stop during the gap
        # drops this message too.
        if self._skip_gap:
            self._skip_gap = False
        elif self._last_finished:
            since = time.time() - self._last_finished
            remaining = self.gap - since
            if remaining > 0 and self._stop.wait(remaining):
                return

        if name and name != self._last_name:
            text = f"Message from {name}. {text}"
        self._last_name = name

        if _FAKE_AUDIO:
            # Dev/test: simulate playback length without loading the model.
            dur = min(8.0, 0.6 + 0.05 * len(text))
            log.info("[fake-audio] (%s) %s", name or "-", text[:70])
            self._stop.wait(dur)
            return

        reader = self._reader_for(voice)
        self._play_chunks(reader.synthesize(text))

    def _play_chunks(self, chunks: Iterable) -> None:
        """Stream chunks to the output device via a `_Player`.

        The player keeps a position cursor over a growing buffer, so it can be
        paused (stop advancing the cursor) and seeked (move it ±N seconds) by
        the control commands while it plays. We feed chunks as they synthesize
        — checking `self._stop` to abort — and register the player so
        `toggle_pause`/`seek` can find it.
        """
        # Follow the current system default output (AirPods, Bluetooth speaker,
        # etc.) rather than whatever was default when the daemon started.
        device = _refresh_audio_devices()
        if device != self._last_device:
            log.info("audio output: %s", device)
            self._last_device = device
        player = _Player()
        with self._player_lock:
            self._current_player = player
        try:
            for c in chunks:
                if self._stop.is_set():
                    break
                player.feed(c)
            if not self._stop.is_set():
                player.add_tail()
                player.start()        # in case prebuffer was never reached
            player.producer_finished()
            if not self._stop.is_set():
                # Block until the cursor reaches the end (honouring pause), or a
                # stop arrives. Then let the OS audio pipeline flush.
                if player.wait_until_done(self._stop):
                    time.sleep(player.drain_latency())
        finally:
            if self._stop.is_set():
                player.abort()        # discard buffered audio immediately
            player.close()
            with self._player_lock:
                self._current_player = None


class _Player:
    """One message's audio playback, with pause and seek.

    Audio is synthesized into a growing PCM buffer while a callback-driven
    `sd.OutputStream` reads from it at a movable position cursor `_pos`:

      - **pause**: the callback emits silence and leaves `_pos` put.
      - **seek**: `_pos` jumps ±N seconds, clamped to what's synthesized so far.

    Only the producer thread appends to `_pcm` (build-then-swap, so the lock is
    never held across the O(n) concatenate); the callback and control commands
    only read it and move `_pos`. The growing-buffer design keeps streaming
    latency (we start before synthesis finishes) while allowing scrubbing.
    """

    _PREBUFFER_S = 0.2     # audio buffered before we start the stream
    _TAIL_S = 0.6          # trailing silence so the last word isn't clipped
    _BLOCK_S = 0.02

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._pcm = np.zeros(0, dtype=np.float32)
        self._pos = 0
        self._paused = False
        self._sr: Optional[int] = None
        self._stream = None
        self._started = False
        self._producer_done = False
        self._done = threading.Event()

    # --- producer side (worker thread) ---

    def feed(self, chunk) -> None:
        import sounddevice as sd

        if self._sr is None:
            self._sr = chunk.sample_rate
            blocksize = max(1, int(self._BLOCK_S * self._sr))
            self._stream = sd.OutputStream(
                samplerate=self._sr, channels=1, dtype="float32",
                blocksize=blocksize, callback=self._cb,
            )
        pcm = np.ascontiguousarray(chunk.pcm, dtype=np.float32)
        with self._lock:
            old = self._pcm
        new = np.concatenate((old, pcm))    # O(n) outside the lock
        with self._lock:
            self._pcm = new                 # only the producer appends; swap is safe
        self._maybe_start()

    def add_tail(self) -> None:
        if self._sr is None:
            return
        tail = np.zeros(int(self._TAIL_S * self._sr), dtype=np.float32)
        with self._lock:
            old = self._pcm
        new = np.concatenate((old, tail))
        with self._lock:
            self._pcm = new

    def _maybe_start(self) -> None:
        if self._started or self._stream is None:
            return
        with self._lock:
            have = len(self._pcm)
        if have >= int(self._PREBUFFER_S * (self._sr or 1)):
            self.start()

    def start(self) -> None:
        if self._stream is not None and not self._started:
            self._stream.start()
            self._started = True

    def producer_finished(self) -> None:
        with self._lock:
            self._producer_done = True
            if self._pos >= len(self._pcm):
                self._done.set()

    def wait_until_done(self, stop: threading.Event, poll: float = 0.05) -> bool:
        """Block until the cursor reaches the end (True) or `stop` fires (False).

        While paused, `_done` never sets, so this simply waits — which is the
        point: a paused message holds the queue until resumed or stopped.
        """
        while True:
            if stop.is_set():
                return False
            if self._done.wait(poll):
                return True

    def drain_latency(self) -> float:
        if self._stream is not None:
            return max(self._stream.latency or 0.0, 0.05) + 0.25
        return 0.0

    def abort(self) -> None:
        if self._stream is not None:
            try:
                self._stream.abort()
            except Exception:
                pass

    def close(self) -> None:
        if self._stream is not None:
            try:
                self._stream.stop()
            except Exception:
                pass
            try:
                self._stream.close()
            except Exception:
                pass

    # --- control side (handler threads) ---

    def is_paused(self) -> bool:
        with self._lock:
            return self._paused

    def toggle_pause(self) -> dict:
        with self._lock:
            self._paused = not self._paused
            return self._state_locked()

    def seek(self, seconds: float) -> dict:
        with self._lock:
            if self._sr:
                self._pos = max(0, min(self._pos + int(seconds * self._sr), len(self._pcm)))
                if self._pos < len(self._pcm):
                    self._done.clear()     # gave it more to play; un-finish
                elif self._producer_done:
                    self._done.set()       # seeked to the end -> finish now
            return self._state_locked()

    def _state_locked(self) -> dict:
        sr = self._sr or 1
        return {
            "paused": self._paused,
            "position": round(self._pos / sr, 2),
            "duration": round(len(self._pcm) / sr, 2),
        }

    # --- audio thread ---

    def _cb(self, outdata, frames, time_info, status) -> None:
        with self._lock:
            if self._paused:
                outdata[:] = 0.0
                return
            avail = len(self._pcm)
            n = min(frames, max(0, avail - self._pos))
            if n > 0:
                outdata[:n, 0] = self._pcm[self._pos:self._pos + n]
                self._pos += n
            if n < frames:
                outdata[n:, 0] = 0.0
                if self._producer_done and self._pos >= avail:
                    self._done.set()


def _handle(conn: socket.socket, speaker: Speaker) -> None:
    with conn:
        conn.settimeout(5.0)
        buf = b""
        try:
            while b"\n" not in buf:
                chunk = conn.recv(65536)
                if not chunk:
                    return
                buf += chunk
        except socket.timeout:
            return
        line = buf.split(b"\n", 1)[0]
        try:
            req = json.loads(line.decode("utf-8"))
        except Exception as e:
            _reply(conn, {"ok": False, "error": f"bad request: {e}"})
            return

        cmd = req.get("cmd", "say")
        if cmd == "ping":
            _reply(conn, {"ok": True})
        elif cmd == "status":
            _reply(conn, speaker.status())
        elif cmd == "list":
            _reply(conn, speaker.list_items())
        elif cmd == "stop":
            speaker.stop()
            _reply(conn, {"ok": True})
        elif cmd == "next":
            _reply(conn, speaker.next())
        elif cmd == "back":
            _reply(conn, speaker.back())
        elif cmd == "toggle":
            _reply(conn, speaker.play_pause_or_next())
        elif cmd == "seek":
            st = speaker.seek(float(req.get("seconds", 0)))
            _reply(conn, {"ok": st is not None, **(st or {"error": "nothing playing"})})
        elif cmd == "hold":
            h = speaker.set_hold(bool(req.get("hold", True)))
            _reply(conn, {"ok": True, "hold": h})
        elif cmd == "play":
            _reply(conn, {"ok": speaker.play(int(req.get("id", -1)))})
        elif cmd == "play_all":
            ids = [int(i) for i in req.get("ids", [])]
            _reply(conn, {"ok": True, "playing": speaker.play_all(ids)})
        elif cmd == "dismiss":
            _reply(conn, {"ok": speaker.dismiss(int(req.get("id", -1)))})
        elif cmd == "dismiss_many":
            ids = [int(i) for i in req.get("ids", [])]
            _reply(conn, {"ok": True, "dismissed": speaker.dismiss_many(ids)})
        elif cmd == "dismiss_all":
            _reply(conn, {"ok": True, "dismissed": speaker.dismiss_all()})
        elif cmd == "say":
            r = speaker.enqueue(text=req.get("text", ""), voice=req.get("voice"),
                                name=req.get("name"), cwd=req.get("cwd"),
                                play_now=bool(req.get("play")))
            _reply(conn, {"ok": True, **r})
        else:
            _reply(conn, {"ok": False, "error": f"unknown cmd {cmd!r}"})


def _reply(conn: socket.socket, obj: dict) -> None:
    try:
        conn.sendall((json.dumps(obj) + "\n").encode("utf-8"))
    except OSError:
        pass


def serve() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    sock_path = socket_path()

    # Bind first so clients can connect ~immediately; the model warms in the
    # worker thread. If another daemon already owns the socket, bow out.
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        srv.bind(str(sock_path))
    except OSError:
        # Stale socket? Probe it; if nobody answers, reclaim it.
        if _probe(sock_path):
            log.info("another daemon is already running at %s", sock_path)
            return 0
        try:
            sock_path.unlink()
        except FileNotFoundError:
            pass
        srv.bind(str(sock_path))
    srv.listen(64)
    # Remember our socket's identity so that, on shutdown, we only remove the
    # file if it's still ours — a daemon that restarted and rebound the same
    # path must not have its fresh socket deleted out from under it.
    try:
        my_ino = os.stat(sock_path).st_ino
    except OSError:
        my_ino = None
    # Handle SIGTERM (what `pkill` sends) and SIGINT (Ctrl-C) as a clean
    # shutdown so `finally` runs and we unlink our own socket. We log which
    # signal arrived first — so if playback ever "quits on its own", the log
    # says whether it was a deliberate signal (logged here) or a hard kill /
    # crash (no line at all -> SIGKILL or a native crash).
    import signal

    def _term(signum, frame):
        log.warning("received signal %s (%s) — shutting down (pid %d)",
                    signum, signal.Signals(signum).name, os.getpid())
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, _term)
    signal.signal(signal.SIGINT, _term)
    log.info("listening on %s (pid=%d, default voice=%s, gap=%.1fs)",
             sock_path, os.getpid(), DEFAULT_VOICE, GAP_SECONDS)

    speaker = Speaker(hold=_HOLD_DEFAULT)
    speaker.start()

    try:
        while True:
            conn, _ = srv.accept()
            threading.Thread(target=_handle, args=(conn, speaker), daemon=True).start()
    except KeyboardInterrupt:
        pass
    finally:
        srv.close()
        try:
            if my_ino is not None and os.stat(sock_path).st_ino == my_ino:
                sock_path.unlink()
        except FileNotFoundError:
            pass
    return 0


def _probe(sock_path: Path) -> bool:
    """True if a live daemon answers on the socket."""
    try:
        c = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        c.settimeout(1.0)
        c.connect(str(sock_path))
        c.sendall(b'{"cmd": "ping"}\n')
        c.recv(1024)
        c.close()
        return True
    except OSError:
        return False


def main() -> int:
    return serve()


if __name__ == "__main__":
    sys.exit(main())
