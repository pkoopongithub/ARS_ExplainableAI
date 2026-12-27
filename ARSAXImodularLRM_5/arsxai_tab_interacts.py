#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Tab 12: Interakte – Übersicht aller Turns eines Transkripts mit Metadaten.

Doppelklick auf eine Zeile springt in den Transkript-Editor (Tab 1)
und setzt den Cursor auf die entsprechende Zeile.
"""

import tkinter as tk
from tkinter import ttk
from typing import Optional

from arsxai_dialogs import show_error_from_exception


class InteractsTab:
    def __init__(self, notebook, main_window):
        self.notebook = notebook
        self.main = main_window
        self.frame = ttk.Frame(notebook)
        self._build_ui()

    def _build_ui(self):
        top = ttk.Frame(self.frame, padding=(6, 4))
        top.pack(side=tk.TOP, fill=tk.X)

        ttk.Label(top, text="Transkript:").pack(side=tk.LEFT)
        self.transcript_var = tk.StringVar()
        self.transcript_combo = ttk.Combobox(
            top, textvariable=self.transcript_var, state="readonly", width=25,
        )
        self.transcript_combo.pack(side=tk.LEFT, padx=(4, 8))
        self.transcript_combo.bind("<<ComboboxSelected>>",
                                    self._on_transcript_selected)

        ttk.Button(top, text="Aktualisieren",
                   command=self._refresh).pack(side=tk.LEFT, padx=2)

        self.status_var = tk.StringVar(value="")
        ttk.Label(top, textvariable=self.status_var,
                  foreground="darkblue").pack(side=tk.LEFT, padx=(16, 0))

        tree_frame = ttk.Frame(self.frame)
        tree_frame.pack(fill=tk.BOTH, expand=True, padx=6, pady=(0, 6))

        columns = ("nr", "id", "speaker", "category", "text",
                    "comment_status", "editing", "origin")
        self.tree = ttk.Treeview(tree_frame, columns=columns,
                                  show="headings", selectmode="browse")
        self.tree.heading("nr", text="Nr.")
        self.tree.heading("id", text="ID")
        self.tree.heading("speaker", text="Sprecher")
        self.tree.heading("category", text="Kategorie")
        self.tree.heading("text", text="Text")
        self.tree.heading("comment_status", text="Kommentar")
        self.tree.heading("editing", text="Bearb.")
        self.tree.heading("origin", text="Origin")

        self.tree.column("nr", width=40, anchor=tk.CENTER)
        self.tree.column("id", width=90)
        self.tree.column("speaker", width=90)
        self.tree.column("category", width=90)
        self.tree.column("text", width=380)
        self.tree.column("comment_status", width=90, anchor=tk.CENTER)
        self.tree.column("editing", width=80, anchor=tk.CENTER)
        self.tree.column("origin", width=70, anchor=tk.CENTER)

        self.tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scroll = ttk.Scrollbar(tree_frame, command=self.tree.yview)
        scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.tree.configure(yscrollcommand=scroll.set)

        self.tree.bind("<Double-1>", self._on_double_click)

    # ------------------------------------------------------------------
    # Benachrichtigungen
    # ------------------------------------------------------------------

    def on_project_changed(self):
        if not self.main.project:
            self.transcript_combo["values"] = []
            self.tree.delete(*self.tree.get_children())
            self.status_var.set("")
            return
        names = self.main.project.list_transcripts()
        self.transcript_combo["values"] = names
        if names:
            if self.transcript_var.get() not in names:
                self.transcript_var.set(names[0])
            self._refresh()
        else:
            self.transcript_var.set("")
            self.tree.delete(*self.tree.get_children())
            self.status_var.set("Keine Transkripte")

    def on_training_done(self):
        self._refresh()

    # ------------------------------------------------------------------
    # Anzeige
    # ------------------------------------------------------------------

    def _on_transcript_selected(self, event=None):
        self._refresh()

    def _refresh(self):
        self.tree.delete(*self.tree.get_children())
        if not self.main.project:
            return
        stem = self.transcript_var.get()
        if not stem or stem not in self.main.project.transcripts:
            self.status_var.set("Kein Transkript")
            return

        metadata = self.main.project.get_transcript_metadata(stem)
        turns = self.main.project.transcripts[stem]
        for i, md in enumerate(metadata):
            text = md.get("text", "")
            if len(text) > 90:
                text = text[:87] + "..."
            self.tree.insert("", tk.END, values=(
                md.get("nr", i + 1),
                md.get("id", ""),
                md.get("speaker", ""),
                md.get("category", "utterance"),
                text,
                md.get("comment_status", "none"),
                md.get("editing_status", "original"),
                md.get("origin", "manual"),
            ))
        self.status_var.set(
            f"{len(metadata)} Interakte ({len(turns)} Turns)"
        )

    # ------------------------------------------------------------------
    # Doppelklick → zum Editor springen
    # ------------------------------------------------------------------

    def _on_double_click(self, event):
        sel = self.tree.selection()
        if not sel:
            return
        idx = self.tree.index(sel[0])
        stem = self.transcript_var.get()
        if not stem:
            return
        try:
            self.main.notebook.select(self.main.tab_transcript.frame)
            self.main.tab_transcript.focus_turn(stem, idx)
        except Exception as e:
            show_error_from_exception(self.main.root, e)