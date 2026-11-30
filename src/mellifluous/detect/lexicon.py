"""User-editable pronunciation lexicon + hyphen normalization.

An always-on detector with two jobs:

1. **Pronunciation substitutions.** A simple, hand-editable dictionary of
   ``text => spoken`` rules for words the TTS model reliably mangles. Matching
   is case-insensitive and word-bounded.

2. **Hyphen removal.** The Qwen3-TTS model handles hyphenated composite words
   poorly ("well-known", "context-aware"), so we drop the hyphen between two
   alphabetic runs of >=2 letters: ``well-known`` -> ``well known``. The
   letters-only, two-on-each-side rule deliberately leaves number ranges
   ("12-3", "2024-2025") and single-letter forms ("x-axis", "e-mail") alone.

The lexicon file lives at ``~/.mellifluous/lexicon.txt`` by default (override
with ``$MELLIFLUOUS_LEXICON``). Format:

    # comment lines start with '#'
    SQLite => SQL
    Ollama => O Llama
    todo   => to do

The built-in defaults (universal fixes like the Mac modifier glyphs) always
apply; the file extends and overrides them, so a fresh install works out of the
box and your edits layer on top. To suppress a built-in default, override it
with an identity rule (e.g. ``todo => todo``). The file's mtime is checked on
each scan, so manual edits take effect on the next message without restarting
the daemon.

Ordering note: this detector sits at priority 65 in ``default_pipeline`` —
after the structural detectors (URL/code/date/phone/number, whose claims it
won't touch) but before ``SymbolDetector`` (which claims the whole span when it
fires and would otherwise mask us).
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from .builtin import _scan_regex
from .types import Claimed, Segment, Unclaimed


# Built-in seeds: used only when no lexicon file exists, so the feature does
# something sensible out of the box. The file, once present, fully overrides.
DEFAULT_LEXICON: dict[str, str] = {
    "SQLite": "SQL",
    "Ollama": "O llama",
    "todo": "to do",
    "todos": "to do's", # hillariously used to sound like "toe-doughs"
    "readme": "reed me", # my model doesn't get the tense of read right sometimes, reading it as "red me"

    # Mac modifier keys, which the TTS model doesn't recognise
    "⌘": "command",
    "⌥": "option",
    "⌃": "control", # distinct from "^" believe it or not
    
    "§": "section",
    "_": " ", # most of the time I just want these ignored

    # Math stuff
    "→": "goes to",
    "←": "arrow from",
    "#": "number",
    "%": "percent",
    "±": "plus or minus",
    "∓": "minus or plus",
    "≈": "approximately equals",
    "≠": "not equals",
    "≡": "equiv",
    "≅": "congruent to",
    "≤": "less than or equal to",
    "≥": "greater than or equal to",
    "<": "less than",
    ">": "greater than",
    "≪": "much less than",
    "≫": "much greater than",

    # Logic / set theory stuff
    "≺": "precedes",
    "≻": "succeeds",
    "⊂": "is a subset of",
    "⊃": "is a superset of",
    "⊆": "is a subset of or equal to",
    "⊇": "is a superset of or equal to",
    "∈": "element of",
    "∉": "is not an element of",
    "¬": "not",
    "∅": "empty set",
    # "∪": "union",
    # "∩": "intersection",
    # "∧": "logical and",
    # "∨": "logical or",
    "∴": "therefore",
    "∵": "because",

    # Equations should really be in latex and handled sperately...

}

# A hyphen flanked by >=2 letters on each side. Fixed-width lookbehind keeps it
# letters-only so digit ranges and single-letter prefixes are left intact.
_HYPHEN = re.compile(r"(?<=[A-Za-z]{2})-(?=[A-Za-z]{2})")


def _key_pattern(key: str) -> str:
    """Escaped key with a word boundary only on edges that are word chars.

    ``\\b`` only anchors at a word/non-word transition, so it never matches
    next to a symbol glyph (``⌘``, ``⌥``). Word keys ("todo") keep their
    boundaries to avoid sub-word hits; symbol keys get none so they match even
    when packed together ("⌘⌥R").
    """
    esc = re.escape(key)
    left = r"\b" if key[:1].isalnum() or key[:1] == "_" else ""
    right = r"\b" if key[-1:].isalnum() or key[-1:] == "_" else ""
    return f"{left}{esc}{right}"


def lexicon_path() -> Path:
    env = os.environ.get("MELLIFLUOUS_LEXICON")
    if env:
        return Path(env).expanduser()
    base = Path(os.environ.get("MELLIFLUOUS_RUNTIME_DIR", Path.home() / ".mellifluous"))
    return base / "lexicon.txt"


def load_lexicon(path: Optional[Path] = None) -> dict[str, str]:
    """Parse the lexicon file into a ``{text: spoken}`` dict.

    The built-in defaults form the base; file entries are layered on top (the
    file wins on conflicts). A missing file just yields the defaults.
    """
    entries: dict[str, str] = dict(DEFAULT_LEXICON)
    p = path or lexicon_path()
    try:
        text = p.read_text(encoding="utf-8")
    except OSError:
        return entries
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=>" not in line:
            continue
        key, val = line.split("=>", 1)
        key = key.strip()
        if key:
            entries[key] = val.strip()
    return entries


@dataclass
class LexiconDetector:
    """Pronunciation-dictionary substitutions plus hyphen removal."""

    path: Optional[Path] = None
    strip_hyphens: bool = True
    name: str = "lexicon"
    priority: int = 65

    def __post_init__(self) -> None:
        self._mtime: Optional[float] = None
        self._pat: Optional[re.Pattern] = None
        self._map: dict[str, str] = {}
        self._load()

    # --- loading / live reload ---

    def _resolved_path(self) -> Path:
        return self.path or lexicon_path()

    def _current_mtime(self) -> Optional[float]:
        try:
            return self._resolved_path().stat().st_mtime
        except OSError:
            return None

    def _load(self) -> None:
        entries = load_lexicon(self._resolved_path())
        # Lowercase keys for case-insensitive lookup back to the spoken form.
        self._map = {k.lower(): v for k, v in entries.items()}
        if entries:
            keys = sorted(entries, key=len, reverse=True)  # longest-first
            alts = "|".join(_key_pattern(k) for k in keys)
            self._pat = re.compile(f"({alts})", re.IGNORECASE)
        else:
            self._pat = None
        self._mtime = self._current_mtime()

    def _maybe_reload(self) -> None:
        if self._current_mtime() != self._mtime:
            self._load()

    # --- detection ---

    def scan(self, text: str) -> list[Segment]:
        self._maybe_reload()
        segs: list[Segment] = [Unclaimed(text)]
        if self._pat is not None:
            segs = self._apply(segs, self._pat, self._speak_lex)
        if self.strip_hyphens:
            segs = self._apply(segs, _HYPHEN, lambda m: " ")
        return segs

    def _apply(self, segs: list[Segment], pat: re.Pattern, speak) -> list[Segment]:
        new: list[Segment] = []
        for s in segs:
            if isinstance(s, Claimed):
                new.append(s)
                continue
            new.extend(_scan_regex(s.raw, pat, speak, self.name))
        return new

    def _speak_lex(self, m: re.Match) -> str:
        matched = m.group(1)
        spoken = self._map.get(matched.lower(), matched)
        # Symbol keys (⌘, ⌥) usually abut neighbours with no spaces, which would
        # fuse the spoken words ("⌘⌥R" -> "commandoptionR"). Pad those.
        if matched[:1] and not matched[0].isalnum():
            return f" {spoken} "
        return spoken
