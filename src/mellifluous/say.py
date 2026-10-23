"""`mellifluous-say`: speak text through the resident daemon.

A thin client. It connects to the daemon over a Unix socket and enqueues a
message, returning immediately (playback happens in the daemon, so this does
not block for the audio's duration). If no daemon is running it spawns one and
waits for it to come up.

Usage:
  mellifluous-say "Tests pass, PR is up for review."
  mellifluous-say --voice katia --name backend "Need your call on the schema."
  echo "long text" | mellifluous-say          # text from stdin
  mellifluous-say --stop                       # cut off the current message (queue kept)
  mellifluous-say --clear                      # clear the whole queue
  mellifluous-say --status
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

from .daemon import socket_path


def _connect(timeout: float = 2.0) -> socket.socket:
    c = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    c.settimeout(timeout)
    c.connect(str(socket_path()))
    return c


def _spawn_daemon() -> None:
    log_path = socket_path().parent / "daemon.log"
    logf = open(log_path, "a")
    subprocess.Popen(
        [sys.executable, "-m", "mellifluous.daemon"],
        stdout=logf,
        stderr=logf,
        stdin=subprocess.DEVNULL,
        start_new_session=True,  # detach: survives this client exiting
    )


def _ensure_connection(start_timeout: float = 40.0) -> socket.socket:
    try:
        return _connect()
    except (FileNotFoundError, ConnectionRefusedError):
        pass
    _spawn_daemon()
    deadline = time.time() + start_timeout
    while time.time() < deadline:
        try:
            return _connect()
        except (FileNotFoundError, ConnectionRefusedError):
            time.sleep(0.1)
    raise SystemExit("mellifluous-say: daemon did not come up in time")


def _request(req: dict, *, spawn: bool = True) -> dict:
    # Control commands (stop/toggle/seek/status) shouldn't boot a whole daemon
    # (and load the model) just to act on nothing — only `say`/`clipboard` do.
    try:
        conn = _ensure_connection() if spawn else _connect()
    except (FileNotFoundError, ConnectionRefusedError):
        return {"ok": False, "error": "daemon not running"}
    with conn:
        conn.sendall((json.dumps(req) + "\n").encode("utf-8"))
        buf = b""
        try:
            while b"\n" not in buf:
                chunk = conn.recv(65536)
                if not chunk:
                    break
                buf += chunk
        except socket.timeout:
            return {"ok": False, "error": "timeout waiting for daemon"}
    if not buf:
        return {"ok": True}
    try:
        return json.loads(buf.split(b"\n", 1)[0].decode("utf-8"))
    except Exception as e:
        return {"ok": False, "error": f"bad reply: {e}"}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="mellifluous-say", description="Speak text via the mellifluous daemon.")
    p.add_argument("text", nargs="*", help="text to speak (or pipe via stdin)")
    p.add_argument("--voice", default=os.environ.get("MELLIFLUOUS_VOICE"), help="voice name (default: daemon's default)")
    p.add_argument("--name", default=os.environ.get("MELLIFLUOUS_NAME"), help="speaker label; announced when it changes")
    p.add_argument("--stop", action="store_true", help="cut off the current message (the queue is kept)")
    p.add_argument("--clear", action="store_true", help="clear the whole queue (dismiss all messages)")
    p.add_argument("--toggle", action="store_true", help="play/pause the current message")
    p.add_argument("--next", action="store_true", help="skip to the next message")
    p.add_argument("--previous", action="store_true", help="replay the previous message (walk back through history)")
    p.add_argument("--back", action="store_true", help="rewind the current message")
    p.add_argument("--forward", action="store_true", help="skip forward in the current message")
    p.add_argument("--seconds", type=float, default=float(os.environ.get("MELLIFLUOUS_SEEK_SECONDS", "15")),
                   help="seek amount in seconds for --back/--forward (default 15)")
    p.add_argument("--status", action="store_true", help="print daemon status")
    p.add_argument("-c", "--clipboard", action="store_true", help="speak the current clipboard contents (macOS pbpaste)")
    p.add_argument("--now", action="store_true",
                   help="play this message immediately, bypassing hold mode (a deliberate read)")
    args = p.parse_args(argv)

    if args.stop:
        print(json.dumps(_request({"cmd": "stop"}, spawn=False)))
        return 0
    if args.clear:
        print(json.dumps(_request({"cmd": "dismiss_all"}, spawn=False)))
        return 0
    if args.toggle:
        print(json.dumps(_request({"cmd": "toggle"}, spawn=False)))
        return 0
    if args.next:
        print(json.dumps(_request({"cmd": "next"}, spawn=False)))
        return 0
    if args.previous:
        print(json.dumps(_request({"cmd": "back"}, spawn=False)))
        return 0
    if args.back or args.forward:
        secs = -args.seconds if args.back else args.seconds
        print(json.dumps(_request({"cmd": "seek", "seconds": secs}, spawn=False)))
        return 0
    if args.status:
        print(json.dumps(_request({"cmd": "status"}, spawn=False)))
        return 0

    if args.clipboard:
        # Absolute path: hotkey daemons (skhd) run with a minimal launchd PATH.
        pbpaste = "/usr/bin/pbpaste" if os.path.exists("/usr/bin/pbpaste") else "pbpaste"
        try:
            text = subprocess.run(
                [pbpaste], capture_output=True, text=True, timeout=5
            ).stdout.strip()
        except (OSError, subprocess.SubprocessError) as e:
            print(f"mellifluous-say: could not read clipboard: {e}", file=sys.stderr)
            return 1
        if not text:
            print("mellifluous-say: clipboard is empty", file=sys.stderr)
            return 1
    else:
        text = " ".join(args.text).strip()
        if not text and not sys.stdin.isatty():
            text = sys.stdin.read().strip()
        if not text:
            p.error("no text given (pass as arguments, via stdin, or with --clipboard)")

    # Capture the origin folder so the menu bar can focus/play by where a
    # message came from. (For the ⌘⌥R hotkey this is skhd's cwd, which is fine.)
    try:
        cwd = os.getcwd()
    except OSError:
        cwd = None
    resp = _request({"cmd": "say", "text": text, "voice": args.voice,
                     "name": args.name, "play": args.now, "cwd": cwd})
    if not resp.get("ok"):
        print(f"mellifluous-say: {resp.get('error', 'unknown error')}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
