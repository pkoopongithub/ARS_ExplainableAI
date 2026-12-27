#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Tab 2: LRM-Analyse mit Zwei-Phasen-Architektur.

Fixes in dieser Version (Stufe 3):
- Bounds-Checks in _on_reading_selected, _on_confirm_primary, _show_current_turn
- _current_turn_idx wird in on_project_changed auf -1 gesetzt
- ungenutzte Variable _current_turn_readings entfernt
- TrainingWorker-Aufruf mit grammar_operations (Stufe 2)
"""

import tkinter as tk
from tkinter import ttk, messagebox
from typing import Dict, List, Optional

from arsxai_dialogs import (
    ProgressDialog, MergePreviewDialog,
    show_error_dialog, show_error_from_exception,
)
from arsxai_threads import LRMWorker, TrainingWorker, FramingWorker
from category_manager import CategoryManager, CategoryError


class LRMTab:
    def __init__(self, notebook, main_window):
        self.notebook = notebook
        self.main = main_window
        self.frame = ttk.Frame(notebook)

        self._lrm_worker: Optional[LRMWorker] = None
        self._train_worker: Optional[TrainingWorker] = None
        self._framing_worker: Optional[FramingWorker] = None

        self._current_readings: List[Dict] = []
        self._current_turn_idx: int = -1

        self._pending_stem: Optional[str] = None
        self._pending_after_framing: Optional[str] = None

        self._build_ui()

    # ------------------------------------------------------------------
    # UI
    # ------------------------------------------------------------------

    def _build_ui(self):
        top = ttk.Frame(self.frame, padding=(6, 4))
        top.pack(side=tk.TOP, fill=tk.X)

        self.btn_lrm = ttk.Button(top, text="LRM-Analyse starten (Phase B)",
                                  command=self.start_analysis)
        self.btn_lrm.pack(side=tk.LEFT, padx=2)

        self.btn_two_phase = ttk.Button(top, text="Zwei-Phasen-Analyse starten",
                                        command=self.start_two_phase_analysis)
        self.btn_two_phase.pack(side=tk.LEFT, padx=2)

        self.btn_train = ttk.Button(top, text="Modelle trainieren",
                                    command=self.start_training)
        self.btn_train.pack(side=tk.LEFT, padx=2)

        ttk.Separator(top, orient="vertical").pack(side=tk.LEFT, fill=tk.Y, padx=8)

        self.status_var = tk.StringVar(value="Bereit")
        ttk.Label(top, textvariable=self.status_var,
                  foreground="darkblue").pack(side=tk.LEFT)

        paned = ttk.PanedWindow(self.frame, orient=tk.VERTICAL)
        paned.pack(fill=tk.BOTH, expand=True, padx=6, pady=(0, 6))

        upper_frame = ttk.Frame(paned)
        paned.add(upper_frame, weight=3)
        self._build_framing_ui(upper_frame)
        self._build_readings_ui(upper_frame)

        cat_frame = ttk.Frame(paned)
        paned.add(cat_frame, weight=1)
        self._build_categories_ui(cat_frame)

    def _build_framing_ui(self, parent):
        frame = ttk.LabelFrame(parent, text="Global Framing (Phase A)",
                               padding=(4, 4))
        frame.pack(fill=tk.X, pady=(0, 4))

        row1 = ttk.Frame(frame)
        row1.pack(fill=tk.X, pady=(0, 2))
        ttk.Label(row1, text="Projekt:",
                  font=("TkDefaultFont", 9, "bold")).pack(side=tk.LEFT)
        self.project_framing_var = tk.StringVar(value="(noch nicht berechnet)")
        ttk.Label(row1, textvariable=self.project_framing_var,
                  foreground="darkgreen").pack(side=tk.LEFT, padx=(4, 0))

        row2 = ttk.Frame(frame)
        row2.pack(fill=tk.X, pady=(0, 2))
        ttk.Label(row2, text="Transkript:",
                  font=("TkDefaultFont", 9, "bold")).pack(side=tk.LEFT)
        self.transcript_framing_var = tk.StringVar(value="(noch nicht berechnet)")
        ttk.Label(row2, textvariable=self.transcript_framing_var,
                  foreground="darkgreen").pack(side=tk.LEFT, padx=(4, 0))

        row3 = ttk.Frame(frame)
        row3.pack(fill=tk.X, pady=(2, 0))
        ttk.Button(row3, text="Framing-Details anzeigen",
                   command=self._show_framing_details).pack(side=tk.LEFT)

    def _build_readings_ui(self, parent):
        ttk.Label(parent, text="Lesarten (Turn für Turn)",
                  font=("TkDefaultFont", 10, "bold")).pack(anchor=tk.W)

        nav = ttk.Frame(parent)
        nav.pack(fill=tk.X, pady=(4, 4))

        ttk.Label(nav, text="Turn:").pack(side=tk.LEFT)
        self.turn_var = tk.StringVar()
        self.turn_combo = ttk.Combobox(
            nav, textvariable=self.turn_var, state="readonly", width=45,
        )
        self.turn_combo.pack(side=tk.LEFT, padx=(4, 8))
        self.turn_combo.bind("<<ComboboxSelected>>", self._on_turn_selected)

        ttk.Button(nav, text="◀ Vorheriger",
                   command=lambda: self._step_turn(-1)).pack(side=tk.LEFT, padx=2)
        ttk.Button(nav, text="Nächster ▶",
                   command=lambda: self._step_turn(+1)).pack(side=tk.LEFT, padx=2)

        list_frame = ttk.Frame(parent)
        list_frame.pack(fill=tk.BOTH, expand=True, pady=(4, 0))

        self.readings_list = tk.Listbox(list_frame, height=6,
                                         font=("Courier", 9), exportselection=False)
        self.readings_list.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scroll = ttk.Scrollbar(list_frame, command=self.readings_list.yview)
        scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.readings_list.configure(yscrollcommand=scroll.set)
        self.readings_list.bind("<<ListboxSelect>>", self._on_reading_selected)

        detail_frame = ttk.Frame(parent)
        detail_frame.pack(fill=tk.BOTH, expand=True, pady=(4, 0))
        self.reading_detail = tk.Text(detail_frame, height=8, wrap=tk.WORD,
                                       font=("TkDefaultFont", 10), state=tk.DISABLED)
        self.reading_detail.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scroll2 = ttk.Scrollbar(detail_frame, command=self.reading_detail.yview)
        scroll2.pack(side=tk.RIGHT, fill=tk.Y)
        self.reading_detail.configure(yscrollcommand=scroll2.set)

        confirm = ttk.Frame(parent)
        confirm.pack(fill=tk.X, pady=(4, 0))
        ttk.Button(confirm, text="Als primäre Lesart übernehmen",
                   command=self._on_confirm_primary).pack(side=tk.LEFT)

    def _build_categories_ui(self, parent):
        header = ttk.Frame(parent)
        header.pack(fill=tk.X)
        ttk.Label(header, text="Kategorienkatalog",
                  font=("TkDefaultFont", 10, "bold")).pack(side=tk.LEFT)

        ttk.Button(header, text="Umbenennen",
                   command=self._on_rename).pack(side=tk.RIGHT, padx=2)
        ttk.Button(header, text="Zusammenführen",
                   command=self._on_merge).pack(side=tk.RIGHT, padx=2)
        ttk.Button(header, text="Aktualisieren",
                   command=self._refresh_categories).pack(side=tk.RIGHT, padx=2)

        cat_frame = ttk.Frame(parent)
        cat_frame.pack(fill=tk.BOTH, expand=True, pady=(4, 0))

        columns = ("kategorie", "verwendet")
        self.cat_tree = ttk.Treeview(cat_frame, columns=columns,
                                      show="headings", height=5)
        self.cat_tree.heading("kategorie", text="Kategorie")
        self.cat_tree.heading("verwendet", text="Verwendet")
        self.cat_tree.column("kategorie", width=400)
        self.cat_tree.column("verwendet", width=100, anchor=tk.CENTER)
        self.cat_tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        scroll = ttk.Scrollbar(cat_frame, command=self.cat_tree.yview)
        scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.cat_tree.configure(yscrollcommand=scroll.set)

    # ------------------------------------------------------------------
    # Framing-Anzeige
    # ------------------------------------------------------------------

    def _refresh_framing_display(self):
        if not self.main.project:
            self.project_framing_var.set("(kein Projekt)")
            self.transcript_framing_var.set("(kein Projekt)")
            return

        pf = self.main.project.project_framing
        if pf:
            itype = pf.get("interaction_type", "?")
            conf = pf.get("interaction_type_confidence", 0)
            roles = [r.get("role") for r in pf.get("general_roles", [])]
            self.project_framing_var.set(
                f"{itype} (Konfidenz {conf:.2f}); Rollen: {roles}"
            )
        else:
            self.project_framing_var.set("(noch nicht berechnet)")

        stem = self.main.tab_transcript.transcript_var.get()
        if stem and stem in self.main.project.transcript_framings:
            tf = self.main.project.transcript_framings[stem]
            n_parts = len(tf.get("participants", []))
            n_secs = len(tf.get("sections", []))
            n_dev = len(tf.get("deviations_from_corpus", []))
            dev_text = f", {n_dev} Abweichung(en)" if n_dev else ""
            self.transcript_framing_var.set(
                f"{n_parts} Teilnehmer, {n_secs} Abschnitte{dev_text}"
            )
        else:
            self.transcript_framing_var.set("(noch nicht berechnet)")

    def _show_framing_details(self):
        if not self.main.project:
            return
        pf = self.main.project.project_framing or {}
        stem = self.main.tab_transcript.transcript_var.get()
        tf = self.main.project.transcript_framings.get(stem, {})

        lines = []
        lines.append("=== PROJEKT-FRAMING ===")
        if pf:
            lines.append(f"Interaktionstyp: {pf.get('interaction_type')}")
            lines.append(f"Konfidenz: {pf.get('interaction_type_confidence')}")
            lines.append(f"Alternation: {pf.get('alternation')}")
            lines.append(f"Modus: {pf.get('interaction_mode')}")
            lines.append(f"Rollen: {pf.get('general_roles')}")
            lines.append(f"Erwartete Abschnitte: {pf.get('expected_sections')}")
            lines.append(f"Muster: {pf.get('expected_repeating_patterns')}")
            lines.append(f"Notiz: {pf.get('notes', '')}")
        else:
            lines.append("(noch nicht berechnet)")

        lines.append("")
        lines.append(f"=== TRANSKRIPT-FRAMING ({stem or '?'}) ===")
        if tf:
            lines.append(f"Teilnehmer: {tf.get('participants')}")
            lines.append(f"Abschnitte: {tf.get('sections')}")
            lines.append(f"Abweichungen: {tf.get('deviations_from_corpus')}")
            lines.append(f"new_customer_turns: {tf.get('new_customer_turns')}")
            lines.append(f"Notiz: {tf.get('notes', '')}")
        else:
            lines.append("(noch nicht berechnet)")

        messagebox.showinfo(
            "Framing-Details",
            "\n".join(lines),
            parent=self.main.root,
        )

    # ------------------------------------------------------------------
    # Zwei-Phasen-Analyse
    # ------------------------------------------------------------------

    def start_two_phase_analysis(self):
        if not self.main.project:
            show_error_dialog(
                self.main.root,
                "Kein Projekt geladen.",
                "Bitte zuerst ein Projekt öffnen oder anlegen.",
                "Datei → Projekt öffnen …",
            )
            return

        stem = self.main.tab_transcript.transcript_var.get()
        if not stem or stem not in self.main.project.transcripts:
            show_error_dialog(
                self.main.root,
                "Kein Transkript ausgewählt.",
                "Wählen Sie in Registerkarte 1 ein Transkript aus.",
                "Registerkarte 1 → Transkript auswählen.",
            )
            return

        client = self.main.get_lrm_client()
        if client is None:
            show_error_dialog(
                self.main.root,
                "Kein API-Schlüssel hinterlegt.",
                "Ohne Schlüssel keine LRM-Analyse.",
                "Datei → Einstellungen → API …",
            )
            return

        self._pending_stem = stem
        self._pending_after_framing = None

        if not self.main.project.has_project_framing():
            self._run_project_framing(client, stem)
        else:
            if not self.main.project.has_transcript_framing(stem):
                self._run_transcript_framing(client, stem)
            else:
                self._start_phase_b(stem, client)

    def _run_project_framing(self, client, stem: str):
        self.status_var.set("Phase A (Projekt): Global Framing …")
        self.btn_two_phase.configure(state=tk.DISABLED)

        def on_success(result: Dict):
            self.main.project.set_project_framing(result, freeze=True)
            self.main.project.mark_dirty()
            self.main.set_status(
                "Projekt-Framing gesetzt. Nächster Schritt: Transkript-Framing."
            )
            self._refresh_framing_display()
            self.btn_two_phase.configure(state=tk.NORMAL)
            if not self.main.project.has_transcript_framing(stem):
                self._run_transcript_framing(client, stem)
            else:
                self._start_phase_b(stem, client)

        def on_error(exc: Exception):
            self.btn_two_phase.configure(state=tk.NORMAL)
            self.status_var.set("Projekt-Framing fehlgeschlagen.")
            show_error_from_exception(self.main.root, exc)

        def on_cancel():
            self.btn_two_phase.configure(state=tk.NORMAL)
            self.status_var.set("Projekt-Framing abgebrochen.")

        self._framing_worker = FramingWorker(
            self.main.root, client, mode="project",
            transcripts=self.main.project.transcripts,
            on_success=on_success, on_error=on_error, on_cancel=on_cancel,
        )
        self._framing_worker.start()

    def _run_transcript_framing(self, client, stem: str):
        turns = self.main.project.transcripts[stem]
        project_framing = self.main.project.project_framing

        self.status_var.set(f"Phase A (Transkript): {stem} …")
        self.btn_two_phase.configure(state=tk.DISABLED)

        def on_success(result: Dict):
            self.main.project.set_transcript_framing(stem, result)
            self.main.project.mark_dirty()
            self._refresh_framing_display()
            self.btn_two_phase.configure(state=tk.NORMAL)

            deviation = self.main.project.detect_framing_deviation(stem)
            if deviation:
                answer = messagebox.askyesnocancel(
                    "Abweichung vom Projekt-Framing",
                    f"Das neue Transkript-Framing weicht vom Projekt-Framing ab.\n\n"
                    f"{deviation}\n\n"
                    f"Ja    = Projekt-Framing neu berechnen (alle Transkripte "
                    f"müssen neu analysiert werden)\n"
                    f"Nein  = Abweichung dokumentieren, Projekt-Framing "
                    f"beibehalten\n"
                    f"Abbrechen = Transkript-Framing verwerfen",
                    parent=self.main.root,
                )
                if answer is None:
                    self.main.project.transcript_framings.pop(stem, None)
                    self.main.project.mark_dirty()
                    self.status_var.set("Transkript-Framing verworfen.")
                    return
                elif answer is True:
                    self.main.project.project_framing = None
                    self.main.project.project_framing_frozen = False
                    self.main.project.framing_verified = False
                    self.main.project.mark_dirty()
                    self.status_var.set(
                        "Projekt-Framing zurückgesetzt. Alle Transkripte "
                        "müssen neu analysiert werden."
                    )
                    return

            self._start_phase_b(stem, client)

        def on_error(exc: Exception):
            self.btn_two_phase.configure(state=tk.NORMAL)
            self.status_var.set(f"Transkript-Framing fehlgeschlagen: {stem}")
            show_error_from_exception(self.main.root, exc)

        def on_cancel():
            self.btn_two_phase.configure(state=tk.NORMAL)
            self.status_var.set("Transkript-Framing abgebrochen.")

        self._framing_worker = FramingWorker(
            self.main.root, client, mode="transcript",
            turns=turns, project_framing=project_framing,
            on_success=on_success, on_error=on_error, on_cancel=on_cancel,
        )
        self._framing_worker.start()

    def _start_phase_b(self, stem: str, client):
        self.status_var.set(f"Phase B (Turns): {stem} …")
        self.btn_two_phase.configure(state=tk.DISABLED)

        turns = self.main.project.transcripts[stem]
        if not turns:
            self.btn_two_phase.configure(state=tk.NORMAL)
            return

        established = list(self.main.project.established_categories)

        dialog = ProgressDialog(
            self.main.root, f"Phase B: {stem}",
            on_cancel=lambda: self._cancel_lrm(),
        )
        self._progress_dialog = dialog

        def on_progress(cur, tot, msg):
            dialog.update_progress(cur, tot, msg)

        def on_success(result: Dict):
            dialog.finish()
            self._on_lrm_success(stem, result)
            self.btn_two_phase.configure(state=tk.NORMAL)

        def on_error(exc: Exception):
            dialog.finish()
            self.btn_two_phase.configure(state=tk.NORMAL)
            show_error_from_exception(self.main.root, exc)

        def on_cancel():
            dialog.finish()
            self.btn_two_phase.configure(state=tk.NORMAL)
            self.status_var.set("Phase B abgebrochen.")

        self._lrm_worker = LRMWorker(
            self.main.root, client, turns, established,
            project_framing=self.main.project.project_framing,
            transcript_framing=self.main.project.transcript_framings.get(stem),
            on_progress=on_progress, on_success=on_success,
            on_error=on_error, on_cancel=on_cancel,
        )
        self._lrm_worker.start()
        self.btn_lrm.configure(state=tk.DISABLED)

    # ------------------------------------------------------------------
    # Einzel-Phase-B
    # ------------------------------------------------------------------

    def start_analysis(self):
        if not self.main.project:
            show_error_dialog(
                self.main.root,
                "Kein Projekt geladen.",
                "Um eine LRM-Analyse zu starten, brauchen Sie ein Projekt "
                "mit mindestens einem Transkript.",
                "Legen Sie ein Projekt und ein Transkript an.",
            )
            return

        stem = self.main.tab_transcript.transcript_var.get()
        if not stem or stem not in self.main.project.transcripts:
            show_error_dialog(
                self.main.root,
                "Kein Transkript ausgewählt.",
                "Wählen Sie im Registerkarte 1 ein Transkript aus.",
                "Öffnen Sie Registerkarte 1 und wählen Sie ein Transkript.",
            )
            return

        client = self.main.get_lrm_client()
        if client is None:
            show_error_dialog(
                self.main.root,
                "Kein API-Schlüssel hinterlegt.",
                "Ohne Schlüssel keine LRM-Analyse.",
                "Datei → Einstellungen → API …",
            )
            return

        turns = self.main.project.transcripts[stem]
        if not turns:
            return

        has_framing = (
            self.main.project.has_project_framing()
            and self.main.project.has_transcript_framing(stem)
        )
        if not has_framing:
            answer = messagebox.askyesno(
                "Kein Rahmen vorhanden",
                "Es gibt noch keinen globalen Rahmen (Phase A).\n\n"
                "Soll die Analyse ohne Rahmen durchgeführt werden?\n"
                "(Empfohlen: 'Zwei-Phasen-Analyse starten' – führt Phase A aus.)",
                parent=self.main.root,
            )
            if not answer:
                return

        established = list(self.main.project.established_categories)

        dialog = ProgressDialog(
            self.main.root, f"LRM-Analyse: {stem}",
            on_cancel=lambda: self._cancel_lrm(),
        )
        self._progress_dialog = dialog

        def on_progress(cur, tot, msg):
            dialog.update_progress(cur, tot, msg)

        def on_success(result: Dict):
            dialog.finish()
            self._on_lrm_success(stem, result)

        def on_error(exc: Exception):
            dialog.finish()
            show_error_from_exception(self.main.root, exc)

        def on_cancel():
            dialog.finish()
            self.status_var.set("Analyse abgebrochen")

        self._lrm_worker = LRMWorker(
            self.main.root, client, turns, established,
            project_framing=(
                self.main.project.project_framing if has_framing else None
            ),
            transcript_framing=(
                self.main.project.transcript_framings.get(stem)
                if has_framing else None
            ),
            on_progress=on_progress, on_success=on_success,
            on_error=on_error, on_cancel=on_cancel,
        )
        self._lrm_worker.start()
        self.status_var.set(f"Analyse läuft ({len(turns)} Turns) …")
        self.btn_lrm.configure(state=tk.DISABLED)

    def _cancel_lrm(self):
        if self._lrm_worker:
            self._lrm_worker.cancel()

    def _on_lrm_success(self, stem: str, result: Dict):
        self.main.project.chains[stem] = result["chain"]
        self.main.project.readings_log[stem] = result["readings_log"]
        self.main.project.register_categories(result["established_categories"])
        self.main.project.mark_dirty()

        self._current_readings = result["readings_log"]
        self._current_turn_idx = 0

        self._refresh_turn_combo()
        self._refresh_categories()
        self._show_current_turn()

        self.btn_lrm.configure(state=tk.NORMAL)
        self.status_var.set(
            f"Analyse fertig ({len(result['chain'])} Turns, "
            f"{len(result['established_categories'])} Kategorien insgesamt)"
        )
        self.main.set_status(
            "Nächster Schritt: Kategorien prüfen, dann 'Modelle trainieren'."
        )

    # ------------------------------------------------------------------
    # Turn-Navigation
    # ------------------------------------------------------------------

    def _refresh_turn_combo(self):
        values = [
            f"Turn {r['turn']} – {r['speaker']}: {r['utterance'][:40]}…"
            for r in self._current_readings
        ]
        self.turn_combo["values"] = values
        if values:
            self.turn_combo.current(0)
            self._current_turn_idx = 0
        else:
            self._current_turn_idx = -1

    def _on_turn_selected(self, event=None):
        idx = self.turn_combo.current()
        if idx >= 0 and idx < len(self._current_readings):
            self._current_turn_idx = idx
            self._show_current_turn()

    def _step_turn(self, delta: int):
        if not self._current_readings:
            return
        if self._current_turn_idx < 0:
            self._current_turn_idx = 0
            self.turn_combo.current(0)
            self._show_current_turn()
            return
        new_idx = self._current_turn_idx + delta
        new_idx = max(0, min(len(self._current_readings) - 1, new_idx))
        self._current_turn_idx = new_idx
        self.turn_combo.current(new_idx)
        self._show_current_turn()

    def _show_current_turn(self):
        if not self._current_readings:
            self.readings_list.delete(0, tk.END)
            self._set_reading_detail("")
            return
        if self._current_turn_idx < 0:
            self._current_turn_idx = 0
        if self._current_turn_idx >= len(self._current_readings):
            self._current_turn_idx = len(self._current_readings) - 1

        turn = self._current_readings[self._current_turn_idx]
        readings = turn["readings"]
        primary_idx = turn["primary_reading_index"]

        self.readings_list.delete(0, tk.END)
        for i, r in enumerate(readings):
            marker = "★ " if i == primary_idx else "  "
            conf = r.get("confidence", 0)
            self.readings_list.insert(
                tk.END, f"{marker}[{r['category']}]  conf={conf:.2f}"
            )
        if readings:
            self.readings_list.selection_clear(0, tk.END)
            self.readings_list.selection_set(primary_idx)
            self._on_reading_selected()

    def _on_reading_selected(self, event=None):
        if not self._current_readings:
            return
        if not (0 <= self._current_turn_idx < len(self._current_readings)):
            return
        turn = self._current_readings[self._current_turn_idx]
        sel = self.readings_list.curselection()
        if not sel:
            return
        r = turn["readings"][sel[0]]
        detail = []
        detail.append(f"Kategorie:     {r['category']}")
        detail.append(f"Konfidenz:     {r.get('confidence', '?')}")
        detail.append("")
        detail.append(f"Interpretation:\n  {r.get('interpretation', '')}")
        detail.append("")
        detail.append(f"Reasoning:\n  {r.get('reasoning', '')}")
        detail.append("")
        detail.append(f"Falsifikationsbedingung:\n  {r.get('falsification_condition', '')}")
        self._set_reading_detail("\n".join(detail))

    def _set_reading_detail(self, text: str):
        self.reading_detail.configure(state=tk.NORMAL)
        self.reading_detail.delete("1.0", tk.END)
        self.reading_detail.insert("1.0", text)
        self.reading_detail.configure(state=tk.DISABLED)

    def _on_confirm_primary(self):
        if not self._current_readings:
            return
        if not (0 <= self._current_turn_idx < len(self._current_readings)):
            return
        sel = self.readings_list.curselection()
        if not sel:
            return
        turn = self._current_readings[self._current_turn_idx]
        new_idx = sel[0]
        old_idx = turn["primary_reading_index"]
        if new_idx == old_idx:
            return
        turn["primary_reading_index"] = new_idx
        new_cat = turn["readings"][new_idx]["category"]
        turn["primary_category"] = new_cat

        stem = self.main.tab_transcript.transcript_var.get()
        if stem in self.main.project.chains:
            chain = self.main.project.chains[stem]
            if 0 <= self._current_turn_idx < len(chain):
                chain[self._current_turn_idx] = new_cat
        self.main.project.mark_dirty()

        self.main.project.register_categories([new_cat])
        self._show_current_turn()
        self._refresh_categories()
        self.status_var.set(
            f"Turn {turn['turn']}: primäre Lesart geändert auf '{new_cat}'"
        )

    # ------------------------------------------------------------------
    # Kategorienkatalog
    # ------------------------------------------------------------------

    def _refresh_categories(self):
        self.cat_tree.delete(*self.cat_tree.get_children())
        if not self.main.project:
            return
        cm = CategoryManager(self.main.project)
        for cat, count in cm.categories_sorted():
            self.cat_tree.insert("", tk.END, values=(cat, count))

    def focus_categories(self):
        self._refresh_categories()

    def _selected_category(self) -> Optional[str]:
        sel = self.cat_tree.selection()
        if not sel:
            return None
        return self.cat_tree.item(sel[0], "values")[0]

    def _on_rename(self):
        cat = self._selected_category()
        if not cat:
            messagebox.showinfo("Auswahl fehlt",
                                "Bitte zuerst eine Kategorie auswählen.")
            return
        from tkinter.simpledialog import askstring
        new = askstring("Umbenennen",
                        f"Neuer Name für '{cat}':",
                        initialvalue=cat,
                        parent=self.main.root)
        if not new or new == cat:
            return
        try:
            cm = CategoryManager(self.main.project)
            count = cm.rename(cat, new)
            self.main.project.mark_dirty()
            self._refresh_categories()
            self.status_var.set(f"Umbenannt: {cat} → {new} ({count} Stellen)")
        except CategoryError as e:
            show_error_dialog(self.main.root, e.what, e.why, e.what_to_do)

    def _on_merge(self):
        cat = self._selected_category()
        if not cat:
            messagebox.showinfo("Auswahl fehlt",
                                "Bitte zuerst die Quell-Kategorie auswählen.")
            return
        from tkinter.simpledialog import askstring
        target = askstring(
            "Zusammenführen",
            f"Kategorie '{cat}' zusammenführen in welche Ziel-Kategorie?\n\n"
            f"Existierende Kategorien:\n"
            + "\n".join(f"  - {c}" for c in self.main.project.established_categories[:20]),
            parent=self.main.root,
        )
        if not target:
            return
        try:
            cm = CategoryManager(self.main.project)
            preview = cm.merge_preview(cat, target)
            if preview["affected_positions"] == 0:
                messagebox.showinfo(
                    "Keine Änderungen",
                    f"Kategorie '{cat}' kommt in keiner Kette vor.",
                )
            else:
                dlg = MergePreviewDialog(self.main.root, preview)
                self.main.root.wait_window(dlg)
                if not dlg.result:
                    return
            count = cm.merge(cat, target)
            self.main.project.mark_dirty()
            self._refresh_categories()
            self.status_var.set(
                f"Zusammengeführt: {cat} → {target} ({count} Stellen)"
            )
        except CategoryError as e:
            show_error_dialog(self.main.root, e.what, e.why, e.what_to_do)

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def start_training(self):
        if not self.main.project:
            return
        chains = [list(c) for c in self.main.project.chains.values()]
        if not chains:
            show_error_dialog(
                self.main.root,
                "Keine Ketten vorhanden.",
                "Die ARSXAI-Modelle brauchen mindestens eine kodierte Kette.",
                "Führen Sie zuerst eine LRM-Analyse durch.",
            )
            return

        dialog = ProgressDialog(self.main.root, "ARSXAI-Training",
                                 on_cancel=lambda: self._cancel_training())
        self._progress_dialog = dialog

        def on_progress(cur, tot, msg):
            dialog.update_progress(cur, tot, msg)

        def on_success(results: Dict):
            dialog.finish()
            self.main.project.record_training(results)
            self.main.project.mark_dirty()
            self.main._notify_training_done()
            self.btn_train.configure(state=tk.NORMAL)
            self.status_var.set("Training abgeschlossen")

            stem = self.main.tab_transcript.transcript_var.get()
            if (self.main.project.has_transcript_framing(stem)
                    and self.main.wrapper.is_trained()):
                try:
                    verif = self.main.wrapper.verify_against_framing(
                        self.main.project.transcript_framings[stem]
                    )
                    self.main.set_status(
                        f"Training abgeschlossen. Verifikation: {verif['summary']}"
                    )
                except Exception:
                    pass

        def on_error(exc: Exception):
            dialog.finish()
            self.btn_train.configure(state=tk.NORMAL)
            show_error_from_exception(self.main.root, exc)

        def on_cancel():
            dialog.finish()
            self.btn_train.configure(state=tk.NORMAL)
            self.status_var.set("Training abgebrochen")

        self._train_worker = TrainingWorker(
            self.main.root, self.main.wrapper, chains,
            grammar_operations=self.main.project.grammar_operations,
            on_progress=on_progress, on_success=on_success,
            on_error=on_error, on_cancel=on_cancel,
        )
        self._train_worker.start()
        self.btn_train.configure(state=tk.DISABLED)
        self.status_var.set("Training läuft …")

    def _cancel_training(self):
        if self._train_worker:
            self._train_worker.cancel()

    # ------------------------------------------------------------------
    # Benachrichtigungen
    # ------------------------------------------------------------------

    def on_project_changed(self):
        self._current_readings = []
        self._current_turn_idx = -1
        self.turn_combo["values"] = []
        self.readings_list.delete(0, tk.END)
        self._set_reading_detail("")
        self._refresh_categories()
        self._refresh_framing_display()
        self.status_var.set("Bereit")