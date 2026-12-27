#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Tab 1: Transkript-Editor mit Interakt-Metadaten-Panel (Stufe 3).

Layout:
- Links: Editor mit Zeilennummern, Syntaxhervorhebung, Suchen
- Rechts: Metadaten-Panel (3 Sub-Tabs: Ebene 1, Merkmale, ARS-Annotation)

Auto-Populate:
- Cursor im Editor → zugehöriger Turn wird ermittelt → Panel füllt sich
- Panel-Änderungen werden beim Cursor-Wechsel automatisch übernommen
"""

import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from pathlib import Path
from typing import Dict, List, Optional

from transcript_io import (
    parse_txt_with_comments,
    save_transcript_with_comments,
    load_transcript_with_comments,
    TranscriptFormatError,
)
from interakt_metadata import (
    INTERAKT_CATEGORIES, EDITING_STATUSES, COMMENT_STATUSES,
    VOLUME_OPTIONS, SPEED_OPTIONS, PROSODY_OPTIONS, INTELLIGIBILITY_OPTIONS,
)
from arsxai_dialogs import show_error_dialog, show_error_from_exception


# ============================================================================
# METADATEN-PANEL (rechte Seite)
# ============================================================================

class MetadataPanel:
    """Panel mit 3 Sub-Tabs für die Metadaten des aktuell ausgewählten Interakts."""

    def __init__(self, parent, on_apply, on_discard):
        self.frame = ttk.Frame(parent)
        self.on_apply = on_apply
        self.on_discard = on_discard
        self.vars: Dict[str, tk.Variable] = {}
        self._build_ui()

    def _build_ui(self):
        self.header_var = tk.StringVar(value="Kein Interakt ausgewählt")
        ttk.Label(
            self.frame, textvariable=self.header_var,
            font=("TkDefaultFont", 10, "bold"),
        ).pack(anchor=tk.W, padx=8, pady=(8, 2))

        self.id_var = tk.StringVar(value="")
        ttk.Label(self.frame, textvariable=self.id_var,
                  foreground="gray").pack(anchor=tk.W, padx=8)

        self.notebook = ttk.Notebook(self.frame)
        self.notebook.pack(fill=tk.BOTH, expand=True, padx=8, pady=4)

        self._build_tab_ebene1()
        self._build_tab_merkmale()
        self._build_tab_ars()

        btn = ttk.Frame(self.frame)
        btn.pack(fill=tk.X, padx=8, pady=8)
        ttk.Button(btn, text="Verwerfen",
                   command=self.on_discard).pack(side=tk.RIGHT)
        ttk.Button(btn, text="Übernehmen",
                   command=self.on_apply).pack(side=tk.RIGHT, padx=(0, 8))

    # ----- Tab 1: Ebene 1 -----

    def _build_tab_ebene1(self):
        tab = ttk.Frame(self.notebook)
        self.notebook.add(tab, text="Ebene 1")

        fields = [
            ("category", "Kategorie", "combobox", INTERAKT_CATEGORIES),
            ("start_marker", "Start-Marker", "entry", None),
            ("end_marker", "End-Marker", "entry", None),
            ("ts_start", "Zeitmarke Start", "entry", None),
            ("ts_end", "Zeitmarke Ende", "entry", None),
            ("comment_status", "Kommentar-Status", "combobox", COMMENT_STATUSES),
            ("editing_status", "Bearbeitungsstatus", "combobox", EDITING_STATUSES),
        ]

        for key, label, kind, values in fields:
            row = ttk.Frame(tab)
            row.pack(fill=tk.X, padx=8, pady=3)
            ttk.Label(row, text=label, width=20).pack(side=tk.LEFT)
            var = tk.StringVar()
            if kind == "combobox":
                w = ttk.Combobox(row, textvariable=var, values=values,
                                 state="readonly", width=30)
                w.pack(side=tk.LEFT, fill=tk.X, expand=True)
            else:
                ttk.Entry(row, textvariable=var, width=30).pack(
                    side=tk.LEFT, fill=tk.X, expand=True,
                )
            self.vars[key] = var

        row = ttk.Frame(tab)
        row.pack(fill=tk.X, padx=8, pady=3)
        ttk.Label(row, text="Origin", width=20).pack(side=tk.LEFT)
        self.origin_var = tk.StringVar()
        ttk.Label(row, textvariable=self.origin_var,
                  foreground="gray").pack(side=tk.LEFT)

    # ----- Tab 2: Merkmale -----

    def _build_tab_merkmale(self):
        tab = ttk.Frame(self.notebook)
        self.notebook.add(tab, text="Merkmale")

        fields = [
            ("tf.volume", "Lautstärke", "combobox", VOLUME_OPTIONS),
            ("tf.stress", "Betonung", "entry", None),
            ("tf.speed", "Sprechgeschwindigkeit", "combobox", SPEED_OPTIONS),
            ("tf.pause_after", "Pause danach", "entry", None),
            ("tf.prosody", "Prosodie", "combobox", PROSODY_OPTIONS),
            ("tf.intelligibility", "Verständlichkeit", "combobox",
             INTELLIGIBILITY_OPTIONS),
        ]

        for key, label, kind, values in fields:
            row = ttk.Frame(tab)
            row.pack(fill=tk.X, padx=8, pady=3)
            ttk.Label(row, text=label, width=20).pack(side=tk.LEFT)
            var = tk.StringVar()
            if kind == "combobox":
                w = ttk.Combobox(row, textvariable=var, values=values,
                                 state="readonly", width=30)
                w.pack(side=tk.LEFT, fill=tk.X, expand=True)
            else:
                ttk.Entry(row, textvariable=var, width=30).pack(
                    side=tk.LEFT, fill=tk.X, expand=True,
                )
            self.vars[key] = var

        for key, label in [
            ("tf.abbreviation", "Abbruch"),
            ("tf.repetition", "Wiederholung"),
            ("tf.elongation", "Dehnung"),
            ("tf.overlap", "Überlappung"),
        ]:
            row = ttk.Frame(tab)
            row.pack(fill=tk.X, padx=8, pady=3)
            var = tk.BooleanVar()
            ttk.Checkbutton(row, text=label, variable=var).pack(side=tk.LEFT)
            self.vars[key] = var

    # ----- Tab 3: ARS-Annotation -----

    def _build_tab_ars(self):
        tab = ttk.Frame(self.notebook)
        self.notebook.add(tab, text="ARS-Annotation")

        ttk.Label(
            tab,
            text="ARS-Annotation (Ebene 2/3) – wird in Stufe 4 gefüllt.",
            foreground="gray",
        ).pack(anchor=tk.W, padx=8, pady=8)

        ars_fields = [
            ("ars.sequence_id", "Sequenz-ID"),
            ("ars.sequence_position", "Sequenzposition"),
            ("ars.interaction_function", "Interaktionsfunktion"),
            ("ars.action_type", "Handlungstyp"),
            ("ars.structure_category", "Strukturkategorie"),
            ("ars.grammar_rule", "Grammatikregel"),
            ("ars.prev_ref", "Vorgängerinterakt"),
            ("ars.next_ref", "Nachfolgerinterakt"),
            ("ars.recursion_ref", "Rekursionsreferenz"),
            ("ars.analysis_confidence", "Analysekonfidenz"),
            ("ars.analyst_comment", "Analystenkommentar"),
        ]
        for key, label in ars_fields:
            row = ttk.Frame(tab)
            row.pack(fill=tk.X, padx=8, pady=3)
            ttk.Label(row, text=label, width=20).pack(side=tk.LEFT)
            var = tk.StringVar()
            e = ttk.Entry(row, textvariable=var, width=30, state=tk.DISABLED)
            e.pack(side=tk.LEFT, fill=tk.X, expand=True)
            self.vars[key] = var

    # ----- Populate / Clear -----

    def populate(self, metadata_entry: Dict, nr: int, total: int):
        self.header_var.set(f"Interakt {nr} / {total}")
        self.id_var.set(f"ID: {metadata_entry.get('id', '')}")

        self.vars["category"].set(metadata_entry.get("category", "utterance"))
        self.vars["start_marker"].set(metadata_entry.get("start_marker", "") or "")
        self.vars["end_marker"].set(metadata_entry.get("end_marker", "") or "")
        self.vars["ts_start"].set(metadata_entry.get("ts_start", "") or "")
        self.vars["ts_end"].set(metadata_entry.get("ts_end", "") or "")
        self.vars["comment_status"].set(metadata_entry.get("comment_status", "none"))
        self.vars["editing_status"].set(metadata_entry.get("editing_status", "original"))
        self.origin_var.set(metadata_entry.get("origin", ""))

        tf = metadata_entry.get("transcription_features", {}) or {}
        self.vars["tf.volume"].set(tf.get("volume") or "")
        self.vars["tf.stress"].set(tf.get("stress") or "")
        self.vars["tf.speed"].set(tf.get("speed") or "")
        self.vars["tf.pause_after"].set(str(tf.get("pause_after") or ""))
        self.vars["tf.prosody"].set(tf.get("prosody") or "")
        self.vars["tf.intelligibility"].set(tf.get("intelligibility", "full"))
        self.vars["tf.abbreviation"].set(bool(tf.get("abbreviation", False)))
        self.vars["tf.repetition"].set(bool(tf.get("repetition", False)))
        self.vars["tf.elongation"].set(bool(tf.get("elongation", False)))
        self.vars["tf.overlap"].set(bool(tf.get("overlap", False)))

        ars = metadata_entry.get("ars_annotation", {}) or {}
        self.vars["ars.sequence_id"].set(ars.get("sequence_id") or "")
        self.vars["ars.sequence_position"].set(str(ars.get("sequence_position") or ""))
        self.vars["ars.interaction_function"].set(ars.get("interaction_function") or "")
        self.vars["ars.action_type"].set(ars.get("action_type") or "")
        self.vars["ars.structure_category"].set(ars.get("structure_category") or "")
        self.vars["ars.grammar_rule"].set(ars.get("grammar_rule") or "")
        self.vars["ars.prev_ref"].set(ars.get("prev_ref") or "")
        self.vars["ars.next_ref"].set(ars.get("next_ref") or "")
        self.vars["ars.recursion_ref"].set(ars.get("recursion_ref") or "")
        self.vars["ars.analysis_confidence"].set(str(ars.get("analysis_confidence") or ""))
        self.vars["ars.analyst_comment"].set(ars.get("analyst_comment") or "")

    def clear(self, message: str = "Kein Interakt ausgewählt"):
        self.header_var.set(message)
        self.id_var.set("")
        self.origin_var.set("")
        for var in self.vars.values():
            if isinstance(var, tk.BooleanVar):
                var.set(False)
            else:
                var.set("")

    def get_updates(self) -> Dict:
        """Sammelt Panel-Werte als field_updates-Dict."""
        return {
            "category": self.vars["category"].get(),
            "start_marker": self.vars["start_marker"].get() or None,
            "end_marker": self.vars["end_marker"].get() or None,
            "ts_start": self.vars["ts_start"].get() or None,
            "ts_end": self.vars["ts_end"].get() or None,
            "comment_status": self.vars["comment_status"].get(),
            "editing_status": self.vars["editing_status"].get(),
            "transcription_features": {
                "volume": self.vars["tf.volume"].get() or None,
                "stress": self.vars["tf.stress"].get() or None,
                "speed": self.vars["tf.speed"].get() or None,
                "pause_after": self.vars["tf.pause_after"].get() or None,
                "prosody": self.vars["tf.prosody"].get() or None,
                "intelligibility": self.vars["tf.intelligibility"].get() or "full",
                "abbreviation": bool(self.vars["tf.abbreviation"].get()),
                "repetition": bool(self.vars["tf.repetition"].get()),
                "elongation": bool(self.vars["tf.elongation"].get()),
                "overlap": bool(self.vars["tf.overlap"].get()),
            },
            "ars_annotation": {
                "sequence_id": self.vars["ars.sequence_id"].get() or None,
                "sequence_position": self.vars["ars.sequence_position"].get() or None,
                "interaction_function": self.vars["ars.interaction_function"].get() or None,
                "action_type": self.vars["ars.action_type"].get() or None,
                "structure_category": self.vars["ars.structure_category"].get() or None,
                "grammar_rule": self.vars["ars.grammar_rule"].get() or None,
                "prev_ref": self.vars["ars.prev_ref"].get() or None,
                "next_ref": self.vars["ars.next_ref"].get() or None,
                "recursion_ref": self.vars["ars.recursion_ref"].get() or None,
                "analysis_confidence": self.vars["ars.analysis_confidence"].get() or None,
                "analyst_comment": self.vars["ars.analyst_comment"].get() or None,
            },
        }


# ============================================================================
# TRANSKRIPT-TAB
# ============================================================================

class TranscriptTab:
    def __init__(self, notebook, main_window):
        self.notebook = notebook
        self.main = main_window
        self.frame = ttk.Frame(notebook)

        self._current_stem: Optional[str] = None
        self._modified = False
        self._current_turn_idx: int = -1
        self._panel_dirty: bool = False

        self._build_ui()

    # ------------------------------------------------------------------
    # UI
    # ------------------------------------------------------------------

    def _build_ui(self):
        # Kopfzeile
        top = ttk.Frame(self.frame, padding=(6, 4))
        top.pack(side=tk.TOP, fill=tk.X)

        ttk.Label(top, text="Transkript:").pack(side=tk.LEFT)
        self.transcript_var = tk.StringVar()
        self.transcript_combo = ttk.Combobox(
            top, textvariable=self.transcript_var, state="readonly", width=30,
        )
        self.transcript_combo.pack(side=tk.LEFT, padx=(4, 8))
        self.transcript_combo.bind("<<ComboboxSelected>>", self._on_select_transcript)

        ttk.Button(top, text="Neues Transkript",
                   command=self._on_new).pack(side=tk.LEFT, padx=2)
        ttk.Button(top, text="Laden (.txt/.json)",
                   command=self._on_load).pack(side=tk.LEFT, padx=2)
        ttk.Button(top, text="Speichern",
                   command=self._on_save).pack(side=tk.LEFT, padx=2)

        ttk.Label(top, text="Suchen:").pack(side=tk.LEFT, padx=(16, 4))
        self.search_var = tk.StringVar()
        search_entry = ttk.Entry(top, textvariable=self.search_var, width=20)
        search_entry.pack(side=tk.LEFT)
        search_entry.bind("<Return>", lambda e: self.do_find())
        ttk.Button(top, text="Finden",
                   command=self.do_find).pack(side=tk.LEFT, padx=2)

        # PanedWindow: Editor links, Panel rechts
        paned = ttk.PanedWindow(self.frame, orient=tk.HORIZONTAL)
        paned.pack(fill=tk.BOTH, expand=True, padx=6, pady=(0, 6))

        left = ttk.Frame(paned)
        paned.add(left, weight=3)

        edit_frame = ttk.Frame(left)
        edit_frame.pack(fill=tk.BOTH, expand=True)

        self.line_numbers = tk.Text(
            edit_frame, width=4, padx=4, takefocus=0, border=0,
            background="#f0f0f0", state=tk.DISABLED,
            font=("Courier", self.main.config.font_size),
        )
        self.line_numbers.pack(side=tk.LEFT, fill=tk.Y)

        self.editor = tk.Text(
            edit_frame, wrap=tk.WORD, undo=True,
            font=("Courier", self.main.config.font_size),
        )
        self.editor.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scroll = ttk.Scrollbar(edit_frame, command=self._on_scroll)
        scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.editor.configure(yscrollcommand=scroll.set)

        self.editor.tag_configure("speaker", foreground="#0050a0",
                                  font=("Courier", self.main.config.font_size, "bold"))
        self.editor.tag_configure("comment", foreground="#808080",
                                  font=("Courier", self.main.config.font_size, "italic"))
        self.editor.tag_configure("badline", background="#ffe0e0")

        self.editor.bind("<KeyRelease>", self._on_key)
        self.editor.bind("<ButtonRelease-1>", self._on_key)
        self.editor.bind("<Button-1>", self._on_key)

        right = ttk.Frame(paned, width=380)
        paned.add(right, weight=1)
        self.metadata_panel = MetadataPanel(
            right,
            on_apply=self._on_panel_apply,
            on_discard=self._on_panel_discard,
        )
        self.metadata_panel.frame.pack(fill=tk.BOTH, expand=True)

        # Status
        self.status_var = tk.StringVar(value="Keine Datei geladen")
        ttk.Label(self.frame, textvariable=self.status_var,
                  padding=(6, 2)).pack(side=tk.BOTTOM, fill=tk.X)

    def _on_scroll(self, *args):
        self.editor.yview(*args)
        self.line_numbers.yview(*args)

    def _on_key(self, event=None):
        self._update_line_numbers()
        self._highlight()
        self._modified = True
        self._maybe_load_panel_for_cursor()

    def _update_line_numbers(self):
        self.line_numbers.configure(state=tk.NORMAL)
        self.line_numbers.delete("1.0", tk.END)
        lines = int(self.editor.index("end-1c").split(".")[0])
        self.line_numbers.insert("1.0", "\n".join(str(i) for i in range(1, lines + 1)))
        self.line_numbers.configure(state=tk.DISABLED)

    def _highlight(self):
        self.editor.tag_remove("speaker", "1.0", tk.END)
        self.editor.tag_remove("comment", "1.0", tk.END)
        text = self.editor.get("1.0", tk.END)
        for i, line in enumerate(text.splitlines(), 1):
            stripped = line.strip()
            if not stripped:
                continue
            if stripped.startswith("#"):
                self.editor.tag_add("comment", f"{i}.0", f"{i}.end")
                continue
            if ":" in line:
                idx = line.index(":")
                self.editor.tag_add("speaker", f"{i}.0", f"{i}.{idx}")

    # ------------------------------------------------------------------
    # Panel-Synchronisation
    # ------------------------------------------------------------------

    def _turn_for_line(self, line_no: int) -> int:
        """0-basierter Turn-Index für eine Zeile, oder -1."""
        text = self.editor.get("1.0", "end-1c")
        lines = text.splitlines()
        if line_no < 1 or line_no > len(lines):
            return -1
        turn_idx = 0
        for i, line in enumerate(lines[:line_no], 1):
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            if ":" in stripped:
                if i == line_no:
                    return turn_idx
                turn_idx += 1
        return -1

    def _line_for_turn(self, turn_idx: int) -> Optional[int]:
        """1-basierte Zeile für Turn-Index, oder None."""
        text = self.editor.get("1.0", "end-1c")
        lines = text.splitlines()
        current_turn = 0
        for i, line in enumerate(lines, 1):
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            if ":" in stripped:
                if current_turn == turn_idx:
                    return i
                current_turn += 1
        return None

    def _maybe_load_panel_for_cursor(self):
        if not self._current_stem or not self.main.project:
            return
        cursor_line = int(self.editor.index(tk.INSERT).split(".")[0])
        turn_idx = self._turn_for_line(cursor_line)
        if turn_idx < 0:
            if self._panel_dirty and self._current_turn_idx >= 0:
                self._apply_panel_to_metadata(silent=True)
            self.metadata_panel.clear("Curser auf Kommentar/Leerzeile")
            self._current_turn_idx = -1
            self._panel_dirty = False
            return

        # Wenn Panel dirty: vorher übernehmen
        if self._panel_dirty and self._current_turn_idx >= 0:
            self._apply_panel_to_metadata(silent=True)

        self._load_panel_for_turn(turn_idx)

    def _load_panel_for_turn(self, turn_idx: int):
        metadata = self.main.project.get_transcript_metadata(self._current_stem)
        if turn_idx < 0 or turn_idx >= len(metadata):
            self.metadata_panel.clear(
                f"Turn {turn_idx + 1} – noch keine Metadaten (bitte speichern)"
            )
            self._current_turn_idx = turn_idx
            self._panel_dirty = False
            return
        self._current_turn_idx = turn_idx
        self.metadata_panel.populate(metadata[turn_idx], turn_idx + 1, len(metadata))
        self._panel_dirty = False

    def _on_panel_apply(self):
        if self._current_turn_idx < 0:
            return
        self._apply_panel_to_metadata(silent=False)
        self._panel_dirty = False

    def _on_panel_discard(self):
        if self._current_turn_idx >= 0:
            self._load_panel_for_turn(self._current_turn_idx)
            self.status_var.set("Panel-Änderungen verworfen.")

    def _apply_panel_to_metadata(self, silent: bool = False):
        if not self._current_stem or not self.main.project:
            return
        if self._current_turn_idx < 0:
            return

        metadata = self.main.project.get_transcript_metadata(self._current_stem)
        if self._current_turn_idx >= len(metadata):
            if not silent:
                messagebox.showwarning(
                    "Kein Interakt",
                    "Bitte den Cursor auf eine Turn-Zeile setzen.",
                    parent=self.main.root,
                )
            return

        updates = self.metadata_panel.get_updates()
        # ars_annotation im Panel ist disabled → nicht überschreiben
        updates_filtered = {
            "category": updates["category"],
            "start_marker": updates["start_marker"],
            "end_marker": updates["end_marker"],
            "ts_start": updates["ts_start"],
            "ts_end": updates["ts_end"],
            "comment_status": updates["comment_status"],
            "editing_status": updates["editing_status"],
            "transcription_features": updates["transcription_features"],
        }
        self.main.project.update_transcript_metadata_entry(
            self._current_stem, self._current_turn_idx, updates_filtered
        )
        self._panel_dirty = False
        if not silent:
            self.status_var.set(
                f"Metadaten für Interakt {self._current_turn_idx + 1} übernommen."
            )

    # ------------------------------------------------------------------
    # Projekt / Transkript-Auswahl
    # ------------------------------------------------------------------

    def on_project_changed(self):
        if not self.main.project:
            self.transcript_combo["values"] = []
            self.editor.delete("1.0", tk.END)
            self.status_var.set("Kein Projekt geladen")
            self.metadata_panel.clear("Kein Projekt")
            self._current_stem = None
            self._current_turn_idx = -1
            return
        names = self.main.project.list_transcripts()
        self.transcript_combo["values"] = names
        if names:
            if self._current_stem in names:
                self.transcript_var.set(self._current_stem)
            else:
                self.transcript_var.set(names[0])
                self._on_select_transcript()
        else:
            self.transcript_var.set("")
            self.editor.delete("1.0", tk.END)
            self.status_var.set("Noch keine Transkripte. 'Neues Transkript' anlegen.")
            self.metadata_panel.clear("Kein Transkript")

    def _on_select_transcript(self, event=None):
        if not self.main.project:
            return
        stem = self.transcript_var.get()
        if not stem or stem not in self.main.project.transcripts:
            return
        self._load_stem_into_editor(stem)

    def _load_stem_into_editor(self, stem: str):
        turns = self.main.project.transcripts[stem]
        comments = self.main.project.transcript_comments.get(stem, [])

        # Lazy migration der Metadaten (erzeugt Defaults aus Turns, falls leer)
        metadata = self.main.project.get_transcript_metadata(stem)

        by_position: Dict[int, List[str]] = {}
        for c in comments:
            pos = int(c.get("before_turn", 0))
            by_position.setdefault(pos, []).append(c["text"])

        lines: List[str] = []
        for text in by_position.get(0, []):
            lines.append(text)
        for text in by_position.get(1, []):
            lines.append(text)
        for i, t in enumerate(turns, 1):
            lines.append(f"{t['speaker']}: {t['utterance']}")
            for text in by_position.get(i + 1, []):
                lines.append(text)

        self.editor.delete("1.0", tk.END)
        self.editor.insert("1.0", "\n".join(lines))
        self._current_stem = stem
        self._modified = False
        self._current_turn_idx = -1
        self._panel_dirty = False
        self._update_line_numbers()
        self._highlight()
        self.metadata_panel.clear("Curser auf ein Interakt setzen")
        self.status_var.set(
            f"Transkript '{stem}' geladen ({len(turns)} Turns, "
            f"{len(comments)} Kommentar(e), {len(metadata)} Interakte)"
        )
        self.main.set_current_transcript(stem)

    # ------------------------------------------------------------------
    # Aktionen
    # ------------------------------------------------------------------

    def _on_new(self):
        if not self.main.project:
            show_error_dialog(
                self.main.root,
                "Kein Projekt geladen.",
                "Um ein Transkript anzulegen, braucht die Anwendung ein Projekt.",
                "Datei → Neues Projekt … oder Datei → Projekt öffnen …",
            )
            return
        stem = self._ask_transcript_name()
        if not stem:
            return
        if stem in self.main.project.transcripts:
            messagebox.showwarning("Bereits vorhanden",
                                   f"Transkript '{stem}' existiert bereits.")
            return
        self.main.project.transcripts[stem] = []
        self.main.project.transcript_comments[stem] = []
        self.main.project.mark_dirty()
        self.transcript_combo["values"] = self.main.project.list_transcripts()
        self.transcript_var.set(stem)
        self._load_stem_into_editor(stem)
        self.editor.insert("1.0", "# Neues Transkript\nKunde: \nBerater: ")
        self._modified = True

    def _ask_transcript_name(self) -> Optional[str]:
        from tkinter.simpledialog import askstring
        return askstring("Transkriptname",
                         "Name des neuen Transkripts (ohne Endung):",
                         parent=self.main.root)

    def _on_load(self):
        if not self.main.project:
            messagebox.showwarning("Kein Projekt",
                                   "Bitte zuerst ein Projekt öffnen oder anlegen.")
            return
        path = filedialog.askopenfilename(
            title="Transkript laden",
            filetypes=[("Transkript-Dateien", "*.txt *.json"),
                       ("Alle Dateien", "*.*")],
        )
        if not path:
            return
        try:
            turns, comments = load_transcript_with_comments(Path(path))
        except TranscriptFormatError as e:
            show_error_dialog(
                self.main.root,
                "Transkript konnte nicht geladen werden.",
                str(e),
                "Prüfen Sie das Format: entweder 'Sprecher: Äußerung' pro Zeile "
                "(.txt) oder eine JSON-Liste mit 'speaker' und 'utterance' (.json).",
            )
            return
        stem = Path(path).stem
        self.main.project.transcripts[stem] = turns
        self.main.project.transcript_comments[stem] = comments
        self.main.project.mark_dirty()
        self.transcript_combo["values"] = self.main.project.list_transcripts()
        self.transcript_var.set(stem)
        self._load_stem_into_editor(stem)

    def _on_save(self):
        if not self.main.project:
            return
        stem = self.transcript_var.get()
        if not stem:
            messagebox.showwarning("Kein Transkript gewählt",
                                   "Bitte zuerst ein Transkript auswählen oder anlegen.")
            return

        # Snapshot der alten Turns (vor der Änderung)
        old_turns = list(self.main.project.transcripts.get(stem, []))

        # Panel-Änderungen übernehmen (falls dirty)
        if self._panel_dirty and self._current_turn_idx >= 0:
            self._apply_panel_to_metadata(silent=True)

        text = self.editor.get("1.0", tk.END)
        try:
            turns, comments = parse_txt_with_comments(text)
        except TranscriptFormatError as e:
            show_error_dialog(
                self.main.root,
                "Transkript enthält fehlerhafte Zeilen.",
                str(e),
                "Korrigieren Sie die markierte Zeile oder fügen Sie ein ':' ein.",
            )
            return

        if not turns:
            messagebox.showwarning("Leeres Transkript",
                                   "Das Transkript enthält keine gültigen Turns.")
            return

        # Reconcile der Metadaten mit den neuen Turns
        self.main.project.reconcile_transcript_metadata(stem, old_turns, turns)

        self.main.project.transcripts[stem] = turns
        self.main.project.transcript_comments[stem] = comments
        self.main.project.mark_dirty()

        target_dir = self.main.project.transcripts_dir
        target_dir.mkdir(parents=True, exist_ok=True)
        target = target_dir / f"{stem}.txt"
        try:
            save_transcript_with_comments(turns, comments, target)
        except Exception as e:
            show_error_from_exception(self.main.root, e)
            return

        self._modified = False
        metadata = self.main.project.get_transcript_metadata(stem)
        self.status_var.set(
            f"Transkript '{stem}' gespeichert "
            f"({len(turns)} Turns, {len(comments)} Kommentar(e), "
            f"{len(metadata)} Interakte)"
        )
        self.main.set_status(f"Gespeichert: {target}")

        if stem in self.main.project.chains:
            self.main.project.chains.pop(stem, None)
            self.main.project.readings_log.pop(stem, None)
            self.main.set_status(
                f"Transkript '{stem}' geändert – bitte LRM-Analyse neu starten."
            )

    def do_undo(self):
        try:
            self.editor.edit_undo()
            self._on_key()
        except tk.TclError:
            pass

    def do_redo(self):
        try:
            self.editor.edit_redo()
            self._on_key()
        except tk.TclError:
            pass

    def do_find(self):
        needle = self.search_var.get()
        if not needle:
            return
        start = self.editor.index(tk.INSERT)
        pos = self.editor.search(needle, start, tk.END, nocase=True)
        if not pos:
            pos = self.editor.search(needle, "1.0", tk.END, nocase=True)
        if pos:
            self.editor.tag_add(tk.SEL, pos, f"{pos}+{len(needle)}c")
            self.editor.mark_set(tk.INSERT, f"{pos}+{len(needle)}c")
            self.editor.see(pos)
            self._maybe_load_panel_for_cursor()

    def apply_font_size(self, size: int):
        self.editor.configure(font=("Courier", size))
        self.line_numbers.configure(font=("Courier", size))
        self.editor.tag_configure("speaker",
                                   font=("Courier", size, "bold"))
        self.editor.tag_configure("comment",
                                   font=("Courier", size, "italic"))

    # ------------------------------------------------------------------
    # Für InteractsTab: zu einem Turn springen
    # ------------------------------------------------------------------

    def focus_turn(self, stem: str, turn_idx: int):
        """Springt zu einem Turn (wird vom InteractsTab bei Doppelklick gerufen)."""
        if self.transcript_var.get() != stem:
            self.transcript_var.set(stem)
            self._load_stem_into_editor(stem)
        line = self._line_for_turn(turn_idx)
        if line is not None:
            self.editor.mark_set(tk.INSERT, f"{line}.0")
            self.editor.see(f"{line}.0")
            self.editor.focus_set()
            self._load_panel_for_turn(turn_idx)