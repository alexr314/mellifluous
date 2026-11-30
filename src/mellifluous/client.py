"""Minimal Unix-socket client for the mellifluous daemon.

A thin request/response helper for tools that want to inspect or steer the
daemon's speech queue (e.g. the menu-bar app). Unlike ``say``, it never spawns
a daemon: if none is listening it returns ``{"ok": False, "offline": True}``
so callers can show an offline state instead of blocking.
"""
from __future__ import annotations

import json
import socket

from .daemon import socket_path


def request(req: dict, timeout: float = 1.5) -> dict:
    """Send one JSON request to the daemon; return its JSON reply.

    Returns ``{"ok": False, "offline": True}`` if no daemon is listening, or
    ``{"ok": False, "error": ...}`` on any other transport/parse failure.
    """
    try:
        conn = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        conn.settimeout(timeout)
        conn.connect(str(socket_path()))
    except OSError:
        return {"ok": False, "offline": True, "error": "daemon not running"}
    try:
        with conn:
            conn.sendall((json.dumps(req) + "\n").encode("utf-8"))
            buf = b""
            while b"\n" not in buf:
                chunk = conn.recv(65536)
                if not chunk:
                    break
                buf += chunk
        if not buf:
            return {"ok": True}
        return json.loads(buf.split(b"\n", 1)[0].decode("utf-8"))
    except (OSError, ValueError) as e:
        return {"ok": False, "error": str(e)}
