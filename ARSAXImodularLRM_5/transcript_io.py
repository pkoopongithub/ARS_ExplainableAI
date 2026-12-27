#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Laden und Speichern von Transkripten (.txt und .json).

Format .txt:
    Speaker: Utterance
    # Kommentarzeilen beginnen mit #
    Leerzeilen werden übersprungen

Format .json:
    [{"speaker": "...", "utterance": "..."}, ...]
    oder {"turns": [...], "comments": [...]}

Neu in dieser Version:
- parse_txt_with_comments     : parst .txt und liefert (turns, comments)
- format_txt_with_comments    : schreibt turns + comments mit Position
- save_transcript_with_comments : speichert .txt oder .json mit Kommentaren
- load_transcript_with_comments : lädt .txt oder .json mit Kommentaren
"""

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple


class TranscriptFormatError(Exception):
    """Fehler im Transkript-Format (mit Zeilennummer, wo möglich)."""

    def __init__(self, message: str, line: int = 0):
        super().__init__(message)
        self.line = line


# ============================================================================
# LADEN (alt – ohne Kommentare)
# ============================================================================

def parse_txt(text: str) -> List[Dict[str, str]]:
    """Parst .txt-Inhalt. Kommentare/Leerzeilen werden übersprungen."""
    turns: List[Dict[str, str]] = []
    for line_no, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if ":" not in line:
            raise TranscriptFormatError(
                f"Zeile {line_no}: erwartet 'Sprecher: Äußerung', "
                f"gefunden: {line[:60]!r}",
                line=line_no,
            )
        speaker, utterance = line.split(":", 1)
        speaker = speaker.strip()
        utterance = utterance.strip()
        if not speaker:
            raise TranscriptFormatError(
                f"Zeile {line_no}: Sprecher leer", line=line_no
            )
        if not utterance:
            raise TranscriptFormatError(
                f"Zeile {line_no}: Äußerung leer", line=line_no
            )
        turns.append({"speaker": speaker, "utterance": utterance})
    return turns


def parse_json(text: str) -> List[Dict[str, str]]:
    """Parst .json-Inhalt (ohne Kommentare)."""
    try:
        data = json.loads(text)
    except json.JSONDecodeError as e:
        raise TranscriptFormatError(f"JSON-Fehler: {e}")

    if isinstance(data, dict) and "turns" in data:
        data = data["turns"]
    if not isinstance(data, list):
        raise TranscriptFormatError(
            f"Erwartet Liste von Turns, gefunden: {type(data).__name__}"
        )

    turns: List[Dict[str, str]] = []
    for i, entry in enumerate(data):
        if not isinstance(entry, dict):
            raise TranscriptFormatError(f"Eintrag {i}: kein Objekt")
        if "speaker" not in entry or "utterance" not in entry:
            raise TranscriptFormatError(
                f"Eintrag {i}: 'speaker' und 'utterance' erforderlich"
            )
        turns.append({
            "speaker": str(entry["speaker"]).strip(),
            "utterance": str(entry["utterance"]).strip(),
        })
    return turns


def load_transcript(path: Path) -> List[Dict[str, str]]:
    """Lädt ein Transkript aus .txt oder .json (ohne Kommentare)."""
    if not path.exists():
        raise TranscriptFormatError(f"Datei nicht gefunden: {path}")
    text = path.read_text(encoding="utf-8")
    suffix = path.suffix.lower()
    if suffix == ".txt":
        return parse_txt(text)
    if suffix == ".json":
        return parse_json(text)
    raise TranscriptFormatError(
        f"Dateiendung nicht unterstützt: {suffix} (nur .txt und .json)"
    )


def load_transcripts_folder(folder: Path) -> Dict[str, List[Dict[str, str]]]:
    """Lädt alle .txt/.json-Dateien aus einem Ordner (ohne Kommentare)."""
    if not folder.is_dir():
        raise TranscriptFormatError(f"Ordner nicht gefunden: {folder}")
    files = sorted(
        f for f in folder.iterdir()
        if f.is_file() and f.suffix.lower() in (".txt", ".json")
    )
    if not files:
        raise TranscriptFormatError(f"Keine .txt/.json-Dateien in {folder}")
    result: Dict[str, List[Dict[str, str]]] = {}
    for path in files:
        try:
            result[path.stem] = load_transcript(path)
        except TranscriptFormatError:
            continue
    if not result:
        raise TranscriptFormatError("Keine gültige Transkriptdatei gefunden")
    return result


# ============================================================================
# SPEICHERN (alt – ohne Kommentare)
# ============================================================================

def format_txt(turns: List[Dict[str, str]], header: str = "") -> str:
    """Formatiert Turns als .txt-Inhalt."""
    lines: List[str] = []
    if header:
        lines.append(f"# {header}")
    for turn in turns:
        lines.append(f"{turn['speaker']}: {turn['utterance']}")
    return "\n".join(lines) + "\n"


def format_json(turns: List[Dict[str, str]]) -> str:
    """Formatiert Turns als .json-Inhalt."""
    return json.dumps(turns, ensure_ascii=False, indent=2)


def save_transcript(
    turns: List[Dict[str, str]],
    path: Path,
    header: str = "",
) -> None:
    """Speichert Turns als .txt oder .json (ohne Kommentare)."""
    suffix = path.suffix.lower()
    if suffix == ".txt":
        content = format_txt(turns, header=header)
    elif suffix == ".json":
        content = format_json(turns)
    else:
        raise TranscriptFormatError(
            f"Dateiendung nicht unterstützt: {suffix} (nur .txt und .json)"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


# ============================================================================
# KOMMENTAR-ERHALTENDE VARIANTEN
# ============================================================================

def parse_txt_with_comments(text: str) -> Tuple[List[Dict[str, str]], List[Dict]]:
    """
    Parst .txt-Inhalt und liefert (turns, comments).

    comments: Liste von {"before_turn": int, "text": str}
      before_turn = 0  → Kommentar vor dem ersten Turn
      before_turn = N  → Kommentar vor Turn N (1-basiert)
      before_turn = len(turns)+1 → Kommentar nach dem letzten Turn
    """
    turns: List[Dict[str, str]] = []
    comments: List[Dict] = []
    pending_comments: List[str] = []

    for line_no, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if not line:
            continue
        if line.startswith("#"):
            pending_comments.append(raw.rstrip())
            continue
        if ":" not in line:
            raise TranscriptFormatError(
                f"Zeile {line_no}: erwartet 'Sprecher: Äußerung', "
                f"gefunden: {line[:60]!r}",
                line=line_no,
            )
        speaker, utterance = line.split(":", 1)
        speaker = speaker.strip()
        utterance = utterance.strip()
        if not speaker or not utterance:
            raise TranscriptFormatError(
                f"Zeile {line_no}: leere speaker/utterance Komponente",
                line=line_no,
            )
        for c in pending_comments:
            comments.append({"before_turn": len(turns) + 1, "text": c})
        pending_comments = []
        turns.append({"speaker": speaker, "utterance": utterance})

    for c in pending_comments:
        comments.append({"before_turn": len(turns) + 1, "text": c})

    return turns, comments


def format_txt_with_comments(
    turns: List[Dict[str, str]],
    comments: List[Dict],
    header: str = "",
) -> str:
    """Formatiert Turns und Kommentare als .txt-Inhalt (Position erhalten)."""
    lines: List[str] = []
    if header:
        lines.append(f"# {header}")

    by_position: Dict[int, List[str]] = {}
    for c in comments:
        pos = int(c.get("before_turn", 0))
        by_position.setdefault(pos, []).append(c["text"])

    for text in by_position.get(0, []):
        lines.append(text)
    for text in by_position.get(1, []):
        lines.append(text)

    for i, turn in enumerate(turns, 1):
        lines.append(f"{turn['speaker']}: {turn['utterance']}")
        for text in by_position.get(i + 1, []):
            lines.append(text)

    return "\n".join(lines) + "\n"


def save_transcript_with_comments(
    turns: List[Dict[str, str]],
    comments: List[Dict],
    path: Path,
    header: str = "",
) -> None:
    """Speichert Turns + Kommentare als .txt oder .json."""
    suffix = path.suffix.lower()
    if suffix == ".txt":
        content = format_txt_with_comments(turns, comments, header=header)
    elif suffix == ".json":
        content = json.dumps(
            {"turns": turns, "comments": comments},
            ensure_ascii=False, indent=2,
        )
    else:
        raise TranscriptFormatError(
            f"Dateiendung nicht unterstützt: {suffix} (nur .txt und .json)"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def load_transcript_with_comments(path: Path) -> Tuple[List[Dict[str, str]], List[Dict]]:
    """Lädt Transkript + Kommentare."""
    if not path.exists():
        raise TranscriptFormatError(f"Datei nicht gefunden: {path}")
    text = path.read_text(encoding="utf-8")
    suffix = path.suffix.lower()
    if suffix == ".txt":
        return parse_txt_with_comments(text)
    if suffix == ".json":
        try:
            data = json.loads(text)
        except json.JSONDecodeError as e:
            raise TranscriptFormatError(f"JSON-Fehler: {e}")
        if isinstance(data, dict):
            return data.get("turns", []), data.get("comments", [])
        return data, []
    raise TranscriptFormatError(
        f"Dateiendung nicht unterstützt: {suffix}"
    )


# ============================================================================
# VALIDIERUNG (für den Editor)
# ============================================================================

def validate_editor_text(text: str) -> Tuple[List[Dict[str, str]], List[int]]:
    """
    Prüft Editorinhalt und liefert (turns, fehlerhafte_zeilen_nummern).

    Leere Zeilen und Kommentare werden übersprungen. Zeilen ohne ':'
    werden als fehlerhaft markiert (Zeilennummer 1-basiert).
    """
    turns: List[Dict[str, str]] = []
    bad_lines: List[int] = []
    for line_no, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if ":" not in line:
            bad_lines.append(line_no)
            continue
        speaker, utterance = line.split(":", 1)
        speaker = speaker.strip()
        utterance = utterance.strip()
        if not speaker or not utterance:
            bad_lines.append(line_no)
            continue
        turns.append({"speaker": speaker, "utterance": utterance})
    return turns, bad_lines