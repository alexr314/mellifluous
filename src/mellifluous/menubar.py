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


class MellifluousMenu(rumps.App):
    def __init__(self):
        # quit_button=None: we render our own Quit each rebuild so it survives
        # menu.clear().
        super().__init__("mellifluous", title="◉", quit_button=None)
        self._sig = None
        self._seen = None            # ids seen so far; None until first poll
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
        queued = [i for i in items if i["state"] == "queued"]
        self.title = f"◉ {len(items)}" if items else "◉"

        self._add_label(f"{len(queued)} queued" + ("   ·   holding" if hold else ""))
        self.menu.add(rumps.separator)

        if not items:
            self._add_label("  (nothing waiting)")
        for it in items:
            playing = it["state"] == "playing"
            glyph = ("⏸  " if paused else "▶  ") if playing else ""
            label = glyph + f"{it.get('name') or 'agent'}:  {_snip(it.get('text', ''))}"
            row = rumps.MenuItem(label)
            row.add(rumps.MenuItem("Play", callback=self._play(it["id"])))
            row.add(rumps.MenuItem("Dismiss", callback=self._dismiss(it["id"])))
            self.menu.add(row)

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
