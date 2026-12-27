#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Interakt-Metadaten: Schema, Defaults, Migration, Abgleich.

Metadaten sind ein separates Array parallel zu transcripts[stem].
Jeder Eintrag entspricht einem Turn (Zeile mit "Sprecher: Text"),
hat eine stabile ID und dreistufige Felder:
- Ebene 1: Transkriptionsdaten (Kategorie, Zeitmarken, Status)
- Ebene 1b: optionale Transkriptionsmerkmale (Lautstärke, Pause, …)
- Ebene 2/3: ARS-Annotation (Sequenz, Grammatik, Konfidenz)
"""

from typing import Any, Dict, List, Optional

# ---------------------------------------------------------------------------
# ENUMERATIONEN (Auswahllisten für die UI)
# ---------------------------------------------------------------------------

INTERAKT_CATEGORIES = [
    "utterance",
    "comment",
    "pause",
    "unintelligible",
    "overlap",
    "nonverbal",
    "direction",
    "system_marker",
    "analytic_annotation",
]

EDITING_STATUSES = ["original", "corrected", "extended"]
COMMENT_STATUSES = ["none", "inline_comment", "annotation"]
ORIGINS = ["manual", "migrated", "lrm"]

VOLUME_OPTIONS = ["", "leise", "normal", "laut"]
SPEED_OPTIONS = ["", "langsam", "normal", "schnell"]
PROSODY_OPTIONS = ["", "fragend", "ironisch", "unsicher", "froh", "traurig"]
INTELLIGIBILITY_OPTIONS = ["full", "partial", "unintelligible"]


# ---------------------------------------------------------------------------
# DEFAULTS
# ---------------------------------------------------------------------------

def default_transcription_features() -> Dict[str, Any]:
    return {
        "volume": None,
        "stress": None,
        "speed": None,
        "pause_after": None,
        "abbreviation": False,
        "repetition": False,
        "elongation": False,
        "prosody": None,
        "overlap": False,
        "intelligibility": "full",
    }


def default_ars_annotation() -> Dict[str, Any]:
    return {
        "sequence_id": None,
        "sequence_position": None,
        "interaction_function": None,
        "action_type": None,
        "structure_category": None,
        "grammar_rule": None,
        "prev_ref": None,
        "next_ref": None,
        "recursion_ref": None,
        "analysis_confidence": None,
        "analyst_comment": None,
    }


def default_metadata(stem: str, nr: int, turn: Dict[str, str]) -> Dict[str, Any]:
    """Erzeugt einen Default-Metadaten-Eintrag für einen Turn."""
    return {
        "id": f"{stem}_t{nr}",
        "nr": nr,
        "category": "utterance",
        "speaker": turn.get("speaker", ""),
        "text": turn.get("utterance", ""),
        "start_marker": f"{turn.get('speaker', '')}:",
        "end_marker": "",
        "ts_start": None,
        "ts_end": None,
        "comment_status": "none",
        "editing_status": "original",
        "origin": "migrated",
        "transcription_features": default_transcription_features(),
        "ars_annotation": default_ars_annotation(),
    }


def migrate_turns_to_metadata(stem: str, turns: List[Dict[str, str]]) -> List[Dict]:
    """Lazy-Migration: baut Metadaten aus Turns."""
    return [default_metadata(stem, i + 1, t) for i, t in enumerate(turns)]


# ---------------------------------------------------------------------------
# ABGLEICH (Text ↔ Metadaten)
# ---------------------------------------------------------------------------

def reconcile_metadata(
    stem: str,
    old_turns: List[Dict[str, str]],
    old_metadata: List[Dict],
    new_turns: List[Dict[str, str]],
) -> List[Dict]:
    """
    Gleicht Metadaten mit geänderten Turns ab.

    Strategie:
    1. Exakter Match (speaker + utterance) → Metadaten übernehmen
    2. Präfix-Match (speaker + erste 15 Zeichen) → Metadaten übernehmen,
       editing_status = "corrected", text aktualisieren
    3. Kein Match → neuer Eintrag (origin=manual, editing_status=extended)

    nr und id werden an die neue Position angepasst.
    """
    if len(old_metadata) != len(old_turns):
        # Fallback: alte Metadaten passen nicht – Migration
        old_metadata = migrate_turns_to_metadata(stem, old_turns)

    result: List[Dict] = []
    used: set = set()

    for new_turn in new_turns:
        matched_idx: Optional[int] = None

        # 1. Exakter Match
        for i, (ot, om) in enumerate(zip(old_turns, old_metadata)):
            if i in used:
                continue
            if (
                ot.get("speaker") == new_turn.get("speaker")
                and ot.get("utterance") == new_turn.get("utterance")
            ):
                matched_idx = i
                break

        if matched_idx is not None:
            md = dict(old_metadata[matched_idx])
            md["nr"] = len(result) + 1
            md["id"] = f"{stem}_t{md['nr']}"
            result.append(md)
            used.add(matched_idx)
            continue

        # 2. Präfix-Match (Text geändert)
        prefix = new_turn.get("utterance", "")[:15]
        for i, (ot, om) in enumerate(zip(old_turns, old_metadata)):
            if i in used:
                continue
            if (
                ot.get("speaker") == new_turn.get("speaker")
                and ot.get("utterance", "")[:15] == prefix
                and prefix
            ):
                md = dict(old_metadata[i])
                md["nr"] = len(result) + 1
                md["id"] = f"{stem}_t{md['nr']}"
                md["text"] = new_turn.get("utterance", "")
                if md.get("editing_status") == "original":
                    md["editing_status"] = "corrected"
                result.append(md)
                used.add(i)
                matched_idx = i
                break

        if matched_idx is not None:
            continue

        # 3. Neuer Eintrag
        md = default_metadata(stem, len(result) + 1, new_turn)
        md["origin"] = "manual"
        md["editing_status"] = "extended"
        result.append(md)

    return result


# ---------------------------------------------------------------------------
# HELFER
# ---------------------------------------------------------------------------

def normalize_metadata_entry(entry: Dict) -> Dict:
    """Füllt fehlende Felder auf – für ältere/tolerante Daten."""
    base = default_metadata(
        entry.get("id", "x").split("_t")[0],
        entry.get("nr", 0),
        {"speaker": entry.get("speaker", ""), "utterance": entry.get("text", "")},
    )
    base.update(entry)

    tf = default_transcription_features()
    tf.update(entry.get("transcription_features", {}) or {})
    base["transcription_features"] = tf

    ars = default_ars_annotation()
    ars.update(entry.get("ars_annotation", {}) or {})
    base["ars_annotation"] = ars

    return base