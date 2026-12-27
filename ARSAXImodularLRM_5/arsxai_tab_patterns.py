#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Tab 4: Erkannte Muster.
"""

import tkinter as tk
from tkinter import ttk


class PatternsTab:
    def __init__(self, notebook, main_window):
        self.notebook = notebook
        self.main = main_window
        self.frame = ttk.Frame(notebook)
        self._build_ui()

    def _build_ui(self):
        top = ttk.Frame(self.frame, padding=(6, 4))
        top.pack(side=tk.TOP, fill=tk.X)

        ttk.Button(top, text="Muster aktualisieren",
                   command=self._refresh).pack(side=tk.LEFT, padx=2)

        self.status_var = tk.StringVar(value="")
        ttk.Label(top, textvariable=self.status_var,
                  foreground="darkblue").pack(side=tk.LEFT, padx=(16, 0))

        tree_frame = ttk.Frame(self.frame)
        tree_frame.pack(fill=tk.BOTH, expand=True, padx=6, pady=(0, 6))

        columns = ("name", "sequence", "occurrences", "frequency", "rationale")
        self.tree = ttk.Treeview(tree_frame, columns=columns, show="headings")
        self.tree.heading("name", text="Nonterminal")
        self.tree.heading("sequence", text="Sequenz")
        self.tree.heading("occurrences", text="Vorkommen")
        self.tree.heading("frequency", text="Häufigkeit")
        self.tree.heading("rationale", text="Begründung")
        self.tree.column("name", width=140)
        self.tree.column("sequence", width=340)
        self.tree.column("occurrences", width=80, anchor=tk.CENTER)
        self.tree.column("frequency", width=100, anchor=tk.CENTER)
        self.tree.column("rationale", width=300)
        self.tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        scroll = ttk.Scrollbar(tree_frame, command=self.tree.yview)
        scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.tree.configure(yscrollcommand=scroll.set)

    def on_project_changed(self):
        self._refresh()

    def on_training_done(self):
        self._refresh()

    def _refresh(self):
        self.tree.delete(*self.tree.get_children())
        if not self.main.wrapper.is_trained():
            self.status_var.set("Kein Training")
            return
        rows = self.main.wrapper.get_pattern_table()
        for row in rows:
            self.tree.insert("", tk.END, values=(
                row["name"], row["sequence"],
                row["occurrences"], f"{row['frequency']:.1f}%",
                row["rationale"],
            ))
        self.status_var.set(f"{len(rows)} Muster erkannt")