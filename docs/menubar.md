# Speech queue: daemon, menu-bar app & hotkeys

This is the "spoken notifications" workflow built on top of the mellifluous
library: long-running tools (LLM agents, scripts) push short messages with
`mellifluous-say`, and instead of interrupting you with audio, the messages
**queue silently** and you play them on your own schedule — from a menu-bar
app, from global hotkeys, or programmatically.

The design principle throughout: **deliberate actions play immediately;
passive arrivals wait.** You reached for the clipboard key → speak now. An
agent finished a task in the background → queue it and chime.

```
  agent ──mellifluous-say──▶  daemon (resident)  ──audio──▶  speakers
                                  ▲   │
                     socket cmds  │   │ list / state
                                  │   ▼
                          menu-bar app  ◀── you click Play / Pause / Dismiss
                          skhd hotkeys  ◀── ⌘⌥R / ⌘⌥P / ⌘⌥, / ⌘⌥. / ⌘⌥S
```

## Components

| Piece | File | Role |
|---|---|---|
| Daemon | `mellifluous/daemon.py` | Resident process: holds the model warm, owns the audio device, keeps the **queue**, plays via a seekable `_Player`. |
| Say client | `mellifluous/say.py` | `mellifluous-say` — enqueue text / clipboard, and send control commands. |
| Socket client | `mellifluous/client.py` | Minimal request helper for tools that inspect/steer the queue (used by the menu-bar app). Never boots a daemon. |
| Menu-bar app | `mellifluous/menubar.py` | `mellifluous-menubar` — a `rumps` menu-bar panel showing the queue, with play/dismiss/transport, a sound picker, and arrival alerts. |

## Hold mode (no auto-play)

The daemon runs **hold-by-default**: a `say` enqueues the message but does **not**
auto-play it. Messages accumulate quietly until you play them. This is the whole
point — auto-play is interrupting and unwanted when you're heads-down.

- Toggle at runtime from the menu bar ("Hold incoming"), or via `{"cmd":"hold"}`.
- Restore the old immediate-playback behaviour with `MELLIFLUOUS_HOLD=0`.
- **Deliberate** plays bypass hold: `mellifluous-say --now`, the menu's Play, the
  `play`/`toggle` socket commands, and the hotkeys.

## The menu-bar app

Install the extra and run it:

```bash
pip install 'mellifluous[menubar]'      # or: uv tool install 'mellifluous[menubar]'
mellifluous-menubar
```

The title shows the queue depth (`◉ 3`). The dropdown has:

- **One row per message** — `agent: snippet…` — each with a **Play** / **Dismiss** submenu.
  The playing row is marked `▶` (or `⏸` when paused).
- **Transport** (only while something is playing): Pause/Resume, Back 15s,
  Forward 15s, Start over, Stop.
- **Hold incoming (pile up)** — toggles hold mode (checkmark shows state).
- **Dismiss all** — clears the whole queue.
- **Notification sound** — pick the arrival sound (persisted to
  `~/.mellifluous/menubar.json`); choosing one previews it.

### Arrival alerts

When a new message arrives **while holding**, the app:

1. plays a configurable system sound (`afplay` of `/System/Library/Sounds/<name>.aiff`,
   default **Submarine**), and
2. posts a banner (`osascript display notification`) showing the agent + snippet.

The banner has **no clickable Play button** — you play from the menu bar (or a
hotkey). Action-button notifications would require packaging the app as a signed
`.app` bundle; `terminal-notifier` was evaluated and rejected (it silently fails
to display on current macOS). See "Future work".

To autostart the app at login, use the LaunchAgent template in
[`examples/menubar/com.mellifluous.menubar.plist`](../examples/menubar/com.mellifluous.menubar.plist).

## Transport (pause / seek)

The message currently being voiced runs in a `_Player` that plays from a movable
cursor over a **growing** PCM buffer: synthesis streams in (low latency, no
waiting for the whole clip) while the cursor can be paused or moved.

- **Pause** freezes the cursor (the audio callback emits silence).
- **Seek** moves the cursor ±N seconds, clamped to what's been synthesized so far
  — no re-synthesis.

Exposed as `{"cmd":"toggle"}` and `{"cmd":"seek","seconds":N}`; both report
`paused`/`position`/`duration`.

## `mellifluous-say` CLI

```
mellifluous-say "text…"            enqueue (held unless MELLIFLUOUS_HOLD=0)
mellifluous-say --now "text…"      enqueue and play immediately (bypass hold)
mellifluous-say -c | --clipboard   speak the clipboard (pair with --now)
echo "text" | mellifluous-say      text from stdin

# control commands (never boot a daemon; act on the running one or no-op):
mellifluous-say --toggle           play/pause current; if idle, play next queued
mellifluous-say --back             rewind  (default 15s; --seconds N to change)
mellifluous-say --forward          skip forward (default 15s)
mellifluous-say --stop             cut off the current message (queue is KEPT)
mellifluous-say --clear            clear the whole queue (deliberate flush)
mellifluous-say --status           daemon status JSON
```

## Global hotkeys (skhd)

Copy [`examples/menubar/skhdrc`](../examples/menubar/skhdrc) into `~/.config/skhd/skhdrc`
and `skhd --reload`:

| Keys | Action |
|---|---|
| ⌘⌥R | read clipboard aloud **now** (bypasses hold) |
| ⌘⌥P | play/pause current; **play next queued** if idle |
| ⌘⌥, | rewind 15s |
| ⌘⌥. | forward 15s |
| ⌘⌥S | stop current message (queue kept) |

## Socket protocol

Newline-delimited JSON over a Unix socket (`~/.mellifluous/daemon.sock`). One
request per line, one JSON-line reply. Full list in the `daemon.py` module
docstring; summary:

`say` (with optional `play`), `list`, `play {id}`, `dismiss {id}`,
`dismiss_all`, `hold {hold}`, `toggle`, `seek {seconds}`, `stop`, `status`,
`ping`.

## Environment variables

| Var | Default | Effect |
|---|---|---|
| `MELLIFLUOUS_HOLD` | `1` (hold on) | `0`/`false`/`no`/`off` → auto-play immediately |
| `MELLIFLUOUS_VOICE` | `scott` | default voice |
| `MELLIFLUOUS_GAP` | `5` | seconds of silence between consecutive auto-played messages |
| `MELLIFLUOUS_SEEK_SECONDS` | `15` | `--back`/`--forward` step |
| `MELLIFLUOUS_RUNTIME_DIR` | `~/.mellifluous` | socket + settings + logs location (use a temp dir to run an isolated dev daemon) |
| `MELLIFLUOUS_FAKE_AUDIO` | unset | dev/test: skip model load + audio, simulate playback duration (lets you exercise the queue logic without a GPU or sound) |

## Future work

- **In-banner Play button.** Needs the menu-bar app packaged as a signed `.app`
  bundle (then native `UNUserNotification` action buttons work). `terminal-notifier`
  is a dead end on current macOS.
- **Optional interrupt-on-`--now`.** Today `--now` (⌘⌥R) plays *next* if something
  is already speaking; an interrupt-and-play-now variant is a small addition.
- **Tests.** `tests/test_daemon_player.py` covers the `_Player` cursor math. The
  queue/hold/stop/`play_now` state machine in `Speaker` is currently covered only
  by ad-hoc checks — worth promoting to `tests/`.
