"""`mellifluous-menubar`: a menu-bar view + alerter for the daemon's speech queue.

A small always-there control panel. It polls the resident daemon over its Unix
socket and shows queued messages (agent name + a snippet). The daemon holds
messages instead of auto-playing them; when a new one arrives this app alerts
you — a configurable sound plus a banner — and you play it from the menu when
you're ready.

From the menu you can:
  - Play or Dismiss any one message
  - Hold incoming messages (on by default) or let them auto-play
  - Stop the current message / Dismiss all
  - Choose the notification sound (persisted)

Run:  mellifluous-menubar      (installed by `mellifluous[menubar]`)

The title shows the queue depth: "◉ 3". Transport controls (pause / ±15s) are
left for later — they need seekable playback in the daemon.
"""
from __future__ import annotations

import glob
import json
import os
import subprocess

import rumps

from .client import request
from .daemon import runtime_dir

REFRESH = 1.2        # seconds between queue polls
SNIPPET = 40         # max chars of message text shown per menu row
BANNER_SNIPPET = 90  # max chars shown in the notification banner
SOUND_DIR = "/System/Library/Sounds"
DEFAULT_SOUND = "Submarine"
NO_SOUND = "None"


def _snip(s: str, n: int = SNIPPET) -> str:
    s = " ".join((s or "").split())
    return s if len(s) <= n else s[: n - 1] + "…"


def _system_sounds() -> list[str]:
    names = sorted(os.path.splitext(os.path.basename(p))[0]
                   for p in glob.glob(f"{SOUND_DIR}/*.aiff"))
    return names or [DEFAULT_SOUND]


def _origin(it: dict) -> tuple[str, str]:
    """(focus key, display label) for a message's sender — the agent's --name.

    We group and label by name, not by cwd: many agents share a working
    directory, so the folder collapses distinct agents together, while --name is
    the actual identity ("backend", "scinet", ...). Key and label are the same.
    """
    name = it.get("name") or "agent"
    return name, name


def _label_for_key(key):
    """Display label for a focus key. The key *is* the agent name, so it's the
    label itself — works even when that agent has nothing queued right now."""
    return key or None


def _origins(items: list[dict]) -> list[tuple[str, str]]:
    """Distinct (key, label) origins across items, in first-seen order."""
    seen, out = set(), []
    for it in items:
        key, label = _origin(it)
        if key not in seen:
            seen.add(key)
            out.append((key, label))
    return out


class MellifluousMenu(rumps.App):
    def __init__(self):
        # quit_button=None: we render our own Quit each rebuild so it survives
        # menu.clear().
        super().__init__("mellifluous", title="◉", quit_button=None)
        self._sig = None
        self._seen = None            # ids seen so far; None until first poll
        self._focus = None           # origin key to focus on, or None for all
        self._sounds = _system_sounds()
        self._settings = self._load_settings()
        self._timer = rumps.Timer(self._tick, REFRESH)
        self._timer.start()
        self._tick(None)

    # ---- settings ---------------------------------------------------------
    def _settings_path(self):
        return runtime_dir() / "menubar.json"

    def _load_settings(self) -> dict:
        try:
            data = json.loads(self._settings_path().read_text())
            if isinstance(data, dict):
                return {"sound": data.get("sound", DEFAULT_SOUND)}
        except (OSError, ValueError):
            pass
        return {"sound": DEFAULT_SOUND}

    def _save_settings(self):
        try:
            self._settings_path().write_text(json.dumps(self._settings))
        except OSError:
            pass

    # ---- polling + new-message detection ----------------------------------
    def _tick(self, _):
        state = request({"cmd": "list"})
        self._detect_new(state)
        sig = self._signature(state)
        if sig == self._sig:
            return                       # unchanged — don't disturb an open menu
        self._sig = sig
        self._render(state)

    def _detect_new(self, state):
        if state.get("offline"):
            return
        items = state.get("items", [])
        current = {i["id"] for i in items}
        if self._seen is None:           # first poll: seed, don't alert
            self._seen = current
            return
        new = [i for i in items if i["id"] not in self._seen and i["state"] == "queued"]
        self._seen = current
        # Only alert for messages that will sit and wait (hold on). In live
        # mode they auto-play, so a banner would just be noise.
        if new and state.get("hold"):
            self._alert(new)

    def _alert(self, new_items):
        self._play_sound()
        if len(new_items) == 1:
            it = new_items[0]
            self._banner(f"from {it.get('name') or 'agent'}",
                         _snip(it.get("text", ""), BANNER_SNIPPET))
        else:
            self._banner("messages waiting", f"{len(new_items)} new messages in the queue")

    def _play_sound(self):
        sound = self._settings.get("sound", DEFAULT_SOUND)
        if not sound or sound == NO_SOUND:
            return
        path = f"{SOUND_DIR}/{sound}.aiff"
        if os.path.exists(path):
            subprocess.Popen(["afplay", path],
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def _banner(self, subtitle, message):
        # argv form avoids any AppleScript string-quoting pitfalls.
        subprocess.Popen(
            ["osascript",
             "-e", "on run {m, t, s}",
             "-e", "display notification m with title t subtitle s",
             "-e", "end run",
             message, "mellifluous", subtitle],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def _signature(self, state):
        if state.get("offline"):
            return ("offline", self._settings.get("sound"))
        return (
            state.get("hold"),
            state.get("playing"),
            state.get("paused"),
            self._settings.get("sound"),
            tuple((i["id"], i["state"], i.get("name"), i.get("text"))
                  for i in state.get("items", [])),
        )

    def _refresh_soon(self):
        self._sig = None                 # force a rebuild on the next tick

    # ---- rendering --------------------------------------------------------
    def _render(self, state):
        self.menu.clear()

        if state.get("offline"):
            self.title = "◉ ?"
            self._add_label("daemon not running")
            self._add_settings()
            self._add_quit()
            return

        items = state.get("items", [])
        hold = state.get("hold")
        paused = state.get("paused")

        # Focus is sticky: it persists until you Unfocus (or pick another),
        # even after you've played/dismissed everything from that agent — so it
        # keeps catching new arrivals from there rather than silently dropping.
        origins = _origins(items)
        focus_label = _label_for_key(self._focus)

        def in_focus(it):
            return self._focus is None or _origin(it)[0] == self._focus

        queued = [i for i in items if i["state"] == "queued"]
        focused_queued = [i for i in queued if in_focus(i)]
        self.title = f"◉ {len(items)}" if items else "◉"

        if self._focus is None:
            self._add_label(f"{len(queued)} queued" + ("   ·   holding" if hold else ""))
        else:
            self._add_label(f"{len(focused_queued)}/{len(queued)} queued   ·   focus: {focus_label}")

        # Focus picker — shown when there's a choice (>1 origin) or a focus is
        # active (so you can switch or it stays discoverable while filtering).
        if len(origins) > 1 or self._focus is not None:
            fmenu = rumps.MenuItem("Focus")
            everything = rumps.MenuItem("Everything", callback=self._set_focus(None))
            everything.state = 1 if self._focus is None else 0
            fmenu.add(everything)
            for key, label in origins:
                n = sum(1 for i in queued if _origin(i)[0] == key)
                entry = rumps.MenuItem(f"{label}  ({n})", callback=self._set_focus(key))
                entry.state = 1 if key == self._focus else 0
                fmenu.add(entry)
            self.menu.add(fmenu)

        # Unfocus — a one-click clear, right under the Focus dropdown.
        if self._focus is not None:
            self.menu.add(rumps.MenuItem(f"Unfocus ({focus_label})", callback=self._set_focus(None)))

        # Play all (respects focus): play the queued messages in order, even in
        # hold mode. This is the "get all updates from what I'm focused on" verb.
        if focused_queued:
            verb = f"▶  Play all from {focus_label}" if self._focus else "▶  Play all"
            ids = [i["id"] for i in focused_queued]
            self.menu.add(rumps.MenuItem(f"{verb}  ({len(ids)})", callback=self._play_all(ids)))

        self.menu.add(rumps.separator)

        # Item rows: focused items, plus whatever's playing so transport always
        # has context. The rest is summarised.
        shown = [it for it in items if in_focus(it) or it["state"] == "playing"]
        if not items:
            self._add_label("  (nothing waiting)")
        elif not shown:
            self._add_label("  (nothing in this focus)")
        for it in shown:
            playing = it["state"] == "playing"
            glyph = ("⏸  " if paused else "▶  ") if playing else ""
            label = glyph + f"{_origin(it)[1]}:  {_snip(it.get('text', ''))}"
            row = rumps.MenuItem(label)
            row.add(rumps.MenuItem("Play", callback=self._play(it["id"])))
            row.add(rumps.MenuItem("Dismiss", callback=self._dismiss(it["id"])))
            self.menu.add(row)
        hidden = len(items) - len(shown)
        if hidden > 0:
            self._add_label(f"  +{hidden} elsewhere — Focus ▸ Everything to see")

        # Transport — only while something is playing; drives the daemon's
        # toggle/seek (time-based ±15s over the growing buffer).
        if state.get("playing") is not None:
            self.menu.add(rumps.separator)
            self.menu.add(rumps.MenuItem("Resume" if paused else "Pause",
                                         callback=self._toggle_pause))
            self.menu.add(rumps.MenuItem("Back 15s", callback=self._seek(-15)))
            self.menu.add(rumps.MenuItem("Forward 15s", callback=self._seek(15)))
            self.menu.add(rumps.MenuItem("Start over", callback=self._restart))
            self.menu.add(rumps.MenuItem("Stop", callback=self._stop))

        self.menu.add(rumps.separator)
        hold_item = rumps.MenuItem("Hold incoming (pile up)", callback=self._toggle_hold)
        hold_item.state = 1 if hold else 0
        self.menu.add(hold_item)
        # Dismiss all is focus-aware: when focused (and that agent has items),
        # it clears only that agent; otherwise it clears everything.
        focused_ids = [i["id"] for i in items if in_focus(i)] if self._focus else []
        if self._focus is not None and focused_ids:
            self.menu.add(rumps.MenuItem(f"Dismiss all from {focus_label}  ({len(focused_ids)})",
                                         callback=self._dismiss_many(focused_ids)))
        else:
            self.menu.add(rumps.MenuItem("Dismiss all", callback=self._dismiss_all))
        self._add_settings()
        self._add_quit()

    def _add_label(self, text):
        item = rumps.MenuItem(text)
        item.set_callback(None)          # non-clickable, greyed
        self.menu.add(item)

    def _add_settings(self):
        self.menu.add(rumps.separator)
        sound_menu = rumps.MenuItem("Notification sound")
        current = self._settings.get("sound", DEFAULT_SOUND)
        for name in [NO_SOUND] + self._sounds:
            entry = rumps.MenuItem(name, callback=self._set_sound(name))
            entry.state = 1 if name == current else 0
            sound_menu.add(entry)
        self.menu.add(sound_menu)

    def _add_quit(self):
        self.menu.add(rumps.separator)
        self.menu.add(rumps.MenuItem("Quit", callback=lambda _: rumps.quit_application()))

    # ---- actions ----------------------------------------------------------
    def _set_focus(self, key):
        def cb(_):
            self._focus = key
            self._refresh_soon()
        return cb

    def _play_all(self, ids):
        def cb(_):
            if ids:
                request({"cmd": "play_all", "ids": ids})
                self._refresh_soon()
        return cb

    def _dismiss_many(self, ids):
        def cb(_):
            if ids:
                request({"cmd": "dismiss_many", "ids": ids})
                self._refresh_soon()
        return cb

    def _play(self, mid):
        def cb(_):
            request({"cmd": "play", "id": mid})
            self._refresh_soon()
        return cb

    def _dismiss(self, mid):
        def cb(_):
            request({"cmd": "dismiss", "id": mid})
            self._refresh_soon()
        return cb

    def _set_sound(self, name):
        def cb(_):
            self._settings["sound"] = name
            self._save_settings()
            if name != NO_SOUND:
                self._play_sound()       # preview the choice
            self._refresh_soon()
        return cb

    def _toggle_pause(self, _):
        request({"cmd": "toggle"})
        self._refresh_soon()

    def _seek(self, secs):
        def cb(_):
            request({"cmd": "seek", "seconds": secs})
            self._refresh_soon()
        return cb

    def _restart(self, _):
        request({"cmd": "seek", "seconds": -100000})   # clamps to 0 = start over
        self._refresh_soon()

    def _toggle_hold(self, sender):
        request({"cmd": "hold", "hold": sender.state == 0})
        self._refresh_soon()

    def _stop(self, _):
        request({"cmd": "stop"})
        self._refresh_soon()

    def _dismiss_all(self, _):
        request({"cmd": "dismiss_all"})
        self._refresh_soon()


def main():
    MellifluousMenu().run()


if __name__ == "__main__":
    main()
