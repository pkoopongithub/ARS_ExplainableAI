#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Tab 8: Statistiken.
"""

import tkinter as tk
from tkinter import ttk
from collections import Counter


class StatsTab:
    def __init__(self, notebook, main_window):
        self.notebook = notebook
        self.main = main_window
        self.frame = ttk.Frame(notebook)
        self._build_ui()

    def _build_ui(self):
        top = ttk.Frame(self.frame, padding=(6, 4))
        top.pack(side=tk.TOP, fill=tk.X)

        ttk.Button(top, text="Statistiken aktualisieren",
                   command=self._refresh).pack(side=tk.LEFT, padx=2)

        text_frame = ttk.Frame(self.frame)
        text_frame.pack(fill=tk.BOTH, expand=True, padx=6, pady=(0, 6))

        self.text = tk.Text(text_frame, wrap=tk.WORD, font=("Courier", 10),
                            state=tk.DISABLED)
        self.text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scroll = ttk.Scrollbar(text_frame, command=self.text.yview)
        scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.text.configure(yscrollcommand=scroll.set)

    def on_project_changed(self):
        self._refresh()

    def on_training_done(self):
        self._refresh()

    def _set_text(self, text: str):
        self.text.configure(state=tk.NORMAL)
        self.text.delete("1.0", tk.END)
        self.text.insert("1.0", text)
        self.text.configure(state=tk.DISABLED)

    def _refresh(self):
        if not self.main.project:
            self._set_text("Kein Projekt geladen.")
            return

        proj = self.main.project
        chains = [list(c) for c in proj.chains.values()]

        if not chains:
            self._set_text("Noch keine Ketten. Erst LRM-Analyse durchführen.")
            return

        stats = self.main.wrapper.get_statistics(chains)
        lines = []
        lines.append("=" * 60)
        lines.append("DATENSTATISTIK")
        lines.append("=" * 60)
        lines.append(f"Anzahl Transkripte:         {len(proj.transcripts)}")
        lines.append(f"Anzahl kodierte Ketten:     {stats['n_chains']}")
        lines.append(f"Distinkte Kategorien:       {stats['n_distinct_categories']}")
        lines.append(f"Kettenlänge min/max/mittel: "
                     f"{stats['min_length']} / {stats['max_length']} / "
                     f"{stats['avg_length']:.1f}")

        lines.append("")
        lines.append("Häufigste Kategorien:")
        for cat, count in sorted(stats["symbol_counts"].items(),
                                  key=lambda kv: -kv[1])[:15]:
            lines.append(f"  {cat:50s}  {count:5d}x")

        if self.main.wrapper.is_trained():
            lines.append("")
            lines.append("=" * 60)
            lines.append("MODELLKENNZAHLEN")
            lines.append("=" * 60)
            lines.append(f"Grammatik-Konfidenz:     "
                         f"{stats.get('grammar_confidence', 0):.0%}")
            lines.append(f"Induzierte Nonterminale: "
                         f"{stats.get('n_nonterminals', 0)}")
            lines.append(f"Terminale:               "
                         f"{stats.get('n_terminals', 0)}")
            lines.append(f"Kompressionsschritte:    "
                         f"{stats.get('n_compression_steps', 0)}")

        self._set_text("\n".join(lines))