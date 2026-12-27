#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Projektverwaltung: Ordner + project.json + Autosave.

Neu in dieser Version:
- grammar_versions : List[Dict] – gespeicherte Versionen (Explizit)
  Jede Version speichert die VOLLE operations-Liste, damit zwischen
  Versionen hin- und hergesprungen werden kann.
"""

import json
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

SCHEMA_VERSION = 2


class ProjectError(Exception):
    pass


class Project:
    def __init__(self, folder: Path):
        self.folder = Path(folder)
        self.name = self.folder.name
        self.created = datetime.now().isoformat(timespec="seconds")
        self.modified = self.created

        # Transkripte und Ketten
        self.transcripts: Dict[str, List[Dict[str, str]]] = {}
        self.transcript_metadata: Dict[str, List[Dict]] = {}
        self.transcript_comments: Dict[str, List[Dict]] = {}
        self.chains: Dict[str, List[str]] = {}
        self.readings_log: Dict[str, List[Dict[str, Any]]] = {}
        self.established_categories: List[str] = []
        self.last_training: Dict[str, Dict[str, Any]] = {}

        # Zwei-Phasen-Framing
        self.project_framing: Optional[Dict[str, Any]] = None
        self.transcript_framings: Dict[str, Dict[str, Any]] = {}
        self.framing_verified: bool = False
        self.project_framing_frozen: bool = False

        # Grammatik-Editor (Stufe 2)
        self.grammar_operations: List[Dict[str, Any]] = []

        # Versionierung (Stufe 4)
        self.grammar_versions: List[Dict[str, Any]] = []

        self._dirty = False

    # ----- Datei-Orte -----

    @property
    def project_file(self) -> Path:
        return self.folder / "project.json"

    @property
    def autosave_file(self) -> Path:
        return self.folder / "project.json.autosave"

    @property
    def transcripts_dir(self) -> Path:
        return self.folder / "transcripts"

    @property
    def exports_dir(self) -> Path:
        return self.folder / "exports"

    # ----- Erzeugen / Öffnen -----

    @classmethod
    def create(cls, folder: Path, name: Optional[str] = None) -> "Project":
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "transcripts").mkdir(exist_ok=True)
        (folder / "exports").mkdir(exist_ok=True)
        proj = cls(folder)
        if name:
            proj.name = name
        proj.save()
        return proj

    @classmethod
    def open(cls, folder: Path) -> "Project":
        folder = Path(folder)
        if not folder.is_dir():
            raise ProjectError(f"Projektordner nicht gefunden: {folder}")
        pf = folder / "project.json"
        if not pf.exists():
            raise ProjectError(f"project.json nicht gefunden in: {folder}")
        try:
            raw = json.loads(pf.read_text(encoding="utf-8"))
        except json.JSONDecodeError as e:
            raise ProjectError(f"project.json beschädigt: {e}")

        proj = cls(folder)
        proj.name = raw.get("name", folder.name)
        proj.created = raw.get("created", datetime.now().isoformat(timespec="seconds"))
        proj.modified = raw.get("modified", proj.created)

        proj.transcripts = raw.get("transcripts", {}) or {}
        proj.transcript_metadata = raw.get("transcript_metadata", {}) or {}
        proj.transcript_comments = raw.get("transcript_comments", {}) or {}
        proj.chains = raw.get("chains", {}) or {}
        proj.readings_log = raw.get("readings_log", {}) or {}
        proj.established_categories = raw.get("established_categories", []) or []
        proj.last_training = raw.get("last_training", {}) or {}

        proj.project_framing = raw.get("project_framing")
        proj.transcript_framings = raw.get("transcript_framings", {}) or {}
        proj.framing_verified = bool(raw.get("framing_verified", False))
        proj.project_framing_frozen = bool(raw.get("project_framing_frozen", False))

        proj.grammar_operations = cls._migrate_grammar_operations(raw)
        proj.grammar_versions = raw.get("grammar_versions", []) or []

        proj._dirty = False
        return proj

    @staticmethod
    def _migrate_grammar_operations(raw: Dict) -> List[Dict]:
        if raw.get("grammar_operations"):
            return list(raw["grammar_operations"])
        ops: List[Dict] = []
        for old, new in (raw.get("grammar_renames", {}) or {}).items():
            ops.append({
                "op": "rename_nonterminal",
                "old": old, "new": new, "reason": "",
                "ts": raw.get("modified", ""),
            })
        if not ops and raw.get("grammar_history"):
            for h in raw["grammar_history"]:
                if h.get("action") == "rename_nonterminal":
                    ops.append({
                        "op": "rename_nonterminal",
                        "old": h.get("old_name"), "new": h.get("new_name"),
                        "reason": h.get("reason", ""),
                        "ts": h.get("timestamp", ""),
                    })
        return ops

    # ----- Speichern -----

    def mark_dirty(self) -> None:
        self._dirty = True

    def is_dirty(self) -> bool:
        return self._dirty

    def save(self) -> None:
        self.modified = datetime.now().isoformat(timespec="seconds")
        data = {
            "schema_version": SCHEMA_VERSION,
            "name": self.name,
            "created": self.created,
            "modified": self.modified,
            "transcripts": self.transcripts,
            "transcript_metadata": self.transcript_metadata,
            "transcript_comments": self.transcript_comments,
            "chains": self.chains,
            "readings_log": self.readings_log,
            "established_categories": self.established_categories,
            "last_training": self.last_training,
            "project_framing": self.project_framing,
            "transcript_framings": self.transcript_framings,
            "framing_verified": self.framing_verified,
            "project_framing_frozen": self.project_framing_frozen,
            "grammar_operations": self.grammar_operations,
            "grammar_versions": self.grammar_versions,
        }
        self.folder.mkdir(parents=True, exist_ok=True)
        tmp = self.project_file.with_suffix(".json.tmp")
        tmp.write_text(
            json.dumps(data, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        tmp.replace(self.project_file)
        self._dirty = False

    def save_autosave(self) -> None:
        self.folder.mkdir(parents=True, exist_ok=True)
        try:
            if self.project_file.exists():
                shutil.copy2(self.project_file, self.autosave_file)
        except OSError:
            pass

    def has_autosave(self) -> bool:
        return self.autosave_file.exists()

    def restore_autosave(self) -> "Project":
        if not self.has_autosave():
            raise ProjectError("Kein Autosave vorhanden")
        try:
            raw = json.loads(self.autosave_file.read_text(encoding="utf-8"))
        except json.JSONDecodeError as e:
            raise ProjectError(f"Autosave beschädigt: {e}")
        proj = Project(self.folder)
        proj.name = raw.get("name", self.name)
        proj.created = raw.get("created", self.created)
        proj.modified = raw.get("modified", self.modified)
        proj.transcripts = raw.get("transcripts", {}) or {}
        proj.transcript_metadata = raw.get("transcript_metadata", {}) or {}
        proj.transcript_comments = raw.get("transcript_comments", {}) or {}
        proj.chains = raw.get("chains", {}) or {}
        proj.readings_log = raw.get("readings_log", {}) or {}
        proj.established_categories = raw.get("established_categories", []) or []
        proj.last_training = raw.get("last_training", {}) or {}
        proj.project_framing = raw.get("project_framing")
        proj.transcript_framings = raw.get("transcript_framings", {}) or {}
        proj.framing_verified = bool(raw.get("framing_verified", False))
        proj.project_framing_frozen = bool(raw.get("project_framing_frozen", False))
        proj.grammar_operations = Project._migrate_grammar_operations(raw)
        proj.grammar_versions = raw.get("grammar_versions", []) or []
        proj._dirty = True
        return proj

    # ----- Transkripte -----

    def add_transcript(self, stem: str, turns: List[Dict[str, str]],
                       category_chain: Optional[List[str]] = None,
                       comments: Optional[List[Dict]] = None,
                       metadata: Optional[List[Dict]] = None) -> None:
        self.transcripts[stem] = list(turns)
        if category_chain is not None:
            self.chains[stem] = list(category_chain)
        if comments is not None:
            self.transcript_comments[stem] = list(comments)
        if metadata is not None:
            self.transcript_metadata[stem] = list(metadata)
        self.mark_dirty()

    def remove_transcript(self, stem: str) -> None:
        self.transcripts.pop(stem, None)
        self.transcript_metadata.pop(stem, None)
        self.transcript_comments.pop(stem, None)
        self.chains.pop(stem, None)
        self.readings_log.pop(stem, None)
        self.transcript_framings.pop(stem, None)
        self.mark_dirty()

    def list_transcripts(self) -> List[str]:
        return sorted(self.transcripts.keys())

    # ----- Interakt-Metadaten -----

    def has_transcript_metadata(self, stem: str) -> bool:
        return stem in self.transcript_metadata and bool(self.transcript_metadata[stem])

    def get_transcript_metadata(self, stem: str) -> List[Dict]:
        if self.has_transcript_metadata(stem):
            return list(self.transcript_metadata[stem])
        turns = self.transcripts.get(stem, [])
        if not turns:
            return []
        from interakt_metadata import migrate_turns_to_metadata
        metadata = migrate_turns_to_metadata(stem, turns)
        self.transcript_metadata[stem] = metadata
        self.mark_dirty()
        return list(metadata)

    def set_transcript_metadata(self, stem: str, metadata: List[Dict]) -> None:
        self.transcript_metadata[stem] = list(metadata)
        self.mark_dirty()

    def update_transcript_metadata_entry(self, stem: str, turn_index: int,
                                          field_updates: Dict[str, Any]) -> bool:
        metadata = self.get_transcript_metadata(stem)
        if turn_index < 0 or turn_index >= len(metadata):
            return False
        entry = metadata[turn_index]
        for key, value in field_updates.items():
            if key in ("transcription_features", "ars_annotation") and isinstance(value, dict):
                sub = entry.get(key, {})
                sub.update(value)
                entry[key] = sub
            else:
                entry[key] = value
        self.transcript_metadata[stem] = metadata
        self.mark_dirty()
        return True

    def reconcile_transcript_metadata(self, stem: str,
                                       old_turns: List[Dict[str, str]],
                                       new_turns: List[Dict[str, str]]) -> List[Dict]:
        from interakt_metadata import reconcile_metadata
        old_metadata = self.get_transcript_metadata(stem)
        reconciled = reconcile_metadata(stem, old_turns, old_metadata, new_turns)
        self.transcript_metadata[stem] = reconciled
        self.mark_dirty()
        return reconciled

    # ----- Kommentare -----

    def set_transcript_comments(self, stem: str, comments: List[Dict]) -> None:
        self.transcript_comments[stem] = list(comments)
        self.mark_dirty()

    def get_transcript_comments(self, stem: str) -> List[Dict]:
        return list(self.transcript_comments.get(stem, []))

    # ----- Zwei-Phasen-Framing -----

    def set_project_framing(self, framing: Dict[str, Any], freeze: bool = True) -> None:
        self.project_framing = framing
        if freeze:
            self.project_framing_frozen = True
        self.framing_verified = True
        self.mark_dirty()

    def set_transcript_framing(self, stem: str, framing: Dict[str, Any]) -> None:
        self.transcript_framings[stem] = framing
        self.mark_dirty()

    def has_project_framing(self) -> bool:
        return self.project_framing is not None

    def has_transcript_framing(self, stem: str) -> bool:
        return stem in self.transcript_framings

    def is_two_phase_ready(self, stem: str) -> bool:
        return self.has_project_framing() and self.has_transcript_framing(stem)

    def detect_framing_deviation(self, stem: str) -> Optional[str]:
        if not self.project_framing or stem not in self.transcript_framings:
            return None
        tf = self.transcript_framings[stem]
        deviations = tf.get("deviations_from_corpus", [])
        if deviations:
            return f"{len(deviations)} Abweichung(en): " + "; ".join(deviations[:3])
        return None

    def delete_project_framing(self) -> None:
        self.project_framing = None
        self.transcript_framings = {}
        self.framing_verified = False
        self.project_framing_frozen = False
        self.mark_dirty()

    # ----- Grammatik-Editor (Stufe 2) -----

    def record_grammar_operation(self, op_dict: Dict[str, Any]) -> None:
        if "ts" not in op_dict:
            op_dict["ts"] = datetime.now().isoformat(timespec="seconds")
        self.grammar_operations.append(op_dict)
        self.mark_dirty()

    def get_grammar_operations(self) -> List[Dict[str, Any]]:
        return list(self.grammar_operations)

    def rollback_grammar_operations(self, target_index: int) -> int:
        if target_index < 0:
            target_index = 0
        removed = len(self.grammar_operations) - target_index
        self.grammar_operations = self.grammar_operations[:target_index]
        self.mark_dirty()
        return removed

    def reset_grammar_operations(self) -> None:
        self.grammar_operations = []
        self.mark_dirty()

    def get_grammar_version(self) -> str:
        if not self.grammar_operations:
            return "induziert"
        n = len(self.grammar_operations)
        return f"bearbeitet ({n} Operation(en))"

    # ----- Versionierung (Stufe 4) -----

    def _next_version_id(self) -> str:
        used = {v.get("version_id") for v in self.grammar_versions}
        i = 1
        while f"v{i}" in used:
            i += 1
        return f"v{i}"

    def save_grammar_version(self, label: str = "", description: str = "") -> Dict[str, Any]:
        """
        Speichert die aktuelle Operations-Liste als Version.
        Returns: die neue Version (Dict).
        """
        version = {
            "version_id": self._next_version_id(),
            "label": label or f"Version {len(self.grammar_versions) + 1}",
            "description": description,
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "operations": list(self.grammar_operations),  # volle Kopie
        }
        self.grammar_versions.append(version)
        self.mark_dirty()
        return version

    def get_grammar_versions(self) -> List[Dict[str, Any]]:
        return list(self.grammar_versions)

    def get_grammar_version_by_id(self, version_id: str) -> Optional[Dict[str, Any]]:
        for v in self.grammar_versions:
            if v.get("version_id") == version_id:
                return v
        return None

    def restore_grammar_version(self, version_id: str) -> bool:
        """
        Setzt grammar_operations auf die Operations der Version.
        Der Wrapper muss danach reinduzieren + anwenden.
        """
        version = self.get_grammar_version_by_id(version_id)
        if version is None:
            return False
        self.grammar_operations = list(version.get("operations", []))
        self.mark_dirty()
        return True

    def delete_grammar_version(self, version_id: str) -> bool:
        before = len(self.grammar_versions)
        self.grammar_versions = [
            v for v in self.grammar_versions
            if v.get("version_id") != version_id
        ]
        if len(self.grammar_versions) < before:
            self.mark_dirty()
            return True
        return False

    def diff_grammar_versions(self, v1_id: str, v2_id: str) -> Dict[str, Any]:
        """
        Vergleicht zwei Versionen anhand ihrer operations-Listen.
        """
        v1 = self.get_grammar_version_by_id(v1_id)
        v2 = self.get_grammar_version_by_id(v2_id)
        if not v1 or not v2:
            return {"error": "Version nicht gefunden."}
        ops1 = v1.get("operations", [])
        ops2 = v2.get("operations", [])
        # Gemeinsames Präfix
        common = 0
        for i in range(min(len(ops1), len(ops2))):
            if ops1[i] == ops2[i]:
                common = i + 1
            else:
                break
        only_in_v1 = ops1[common:]
        only_in_v2 = ops2[common:]
        summary_parts = []
        if only_in_v1:
            summary_parts.append(f"{len(only_in_v1)} nur in {v1_id}")
        if only_in_v2:
            summary_parts.append(f"{len(only_in_v2)} nur in {v2_id}")
        if not summary_parts:
            summary_parts.append("identisch")
        return {
            "v1": {"version_id": v1_id, "label": v1.get("label", "")},
            "v2": {"version_id": v2_id, "label": v2.get("label", "")},
            "common_prefix": common,
            "only_in_v1": only_in_v1,
            "only_in_v2": only_in_v2,
            "summary": ", ".join(summary_parts),
        }

    # ----- Kategorien -----

    def register_categories(self, categories: List[str]) -> None:
        for c in categories:
            if c and c not in self.established_categories:
                self.established_categories.append(c)
        self.mark_dirty()

    def rename_category(self, old: str, new: str) -> int:
        if not new or old == new:
            return 0
        if new in self.established_categories:
            raise ProjectError(f"Kategorie '{new}' existiert bereits")
        count = 0
        for stem, chain in self.chains.items():
            for i, c in enumerate(chain):
                if c == old:
                    chain[i] = new
                    count += 1
        if old in self.established_categories:
            self.established_categories.remove(old)
        self.established_categories.append(new)
        if count > 0:
            self.mark_dirty()
        return count

    def merge_categories(self, source: str, target: str) -> int:
        if source == target:
            raise ProjectError("Source und Target sind identisch")
        if target not in self.established_categories:
            raise ProjectError(f"Zielkategorie '{target}' nicht im Katalog")
        count = 0
        for stem, chain in self.chains.items():
            for i, c in enumerate(chain):
                if c == source:
                    chain[i] = target
                    count += 1
        if source in self.established_categories:
            self.established_categories.remove(source)
        if count > 0:
            self.mark_dirty()
        return count

    # ----- Trainingsstand -----

    def record_training(self, results: Dict[str, Dict[str, Any]]) -> None:
        self.last_training = dict(results)
        self.mark_dirty()

    # ----- Export -----

    def export_to_zip(self, target_zip: Path) -> None:
        import zipfile
        target_zip = Path(target_zip)
        target_zip.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(target_zip, "w", zipfile.ZIP_DEFLATED) as zf:
            for path in self.folder.rglob("*"):
                if path.is_dir():
                    continue
                if path.name.endswith(".autosave"):
                    continue
                if path.name.endswith(".tmp"):
                    continue
                arcname = path.relative_to(self.folder.parent)
                zf.write(path, arcname)

    # ----- Übersicht -----

    def summary(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "folder": str(self.folder),
            "modified": self.modified,
            "n_transcripts": len(self.transcripts),
            "n_chains": len(self.chains),
            "n_categories": len(self.established_categories),
            "n_trained_models": sum(
                1 for v in self.last_training.values()
                if isinstance(v, dict) and v.get("success")
            ),
            "has_project_framing": self.has_project_framing(),
            "framing_verified": self.framing_verified,
            "n_transcript_framings": len(self.transcript_framings),
            "n_transcript_comments": sum(
                len(v) for v in self.transcript_comments.values()
            ),
            "n_transcript_metadata": sum(
                len(v) for v in self.transcript_metadata.values()
            ),
            "grammar_version": self.get_grammar_version(),
            "n_grammar_operations": len(self.grammar_operations),
            "n_grammar_versions": len(self.grammar_versions),
        }