#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Tab 5: XAI-Erklärungen.
"""

import tkinter as tk
from tkinter import ttk
from typing import List


class XAITab:
    def __init__(self, notebook, main_window):
        self.notebook = notebook
        self.main = main_window
        self.frame = ttk.Frame(notebook)
        self._build_ui()

    def _build_ui(self):
        # Eingabebereich
        top = ttk.Frame(self.frame, padding=(6, 4))
        top.pack(side=tk.TOP, fill=tk.X)

        ttk.Label(top, text="Symbol:").pack(side=tk.LEFT)
        self.symbol_var = tk.StringVar()
        self.symbol_entry = ttk.Entry(top, textvariable=self.symbol_var, width=40)
        self.symbol_entry.pack(side=tk.LEFT, padx=(4, 8))
        ttk.Button(top, text="Symbol erklären",
                   command=self._explain_symbol).pack(side=tk.LEFT, padx=2)
        ttk.Button(top, text="Alle Modelle",
                   command=self._explain_all_models).pack(side=tk.LEFT, padx=2)

        top2 = ttk.Frame(self.frame, padding=(6, 4))
        top2.pack(side=tk.TOP, fill=tk.X)

        ttk.Label(top2, text="Sequenz (Kategorien mit → trennen):").pack(side=tk.LEFT)
        self.sequence_var = tk.StringVar()
        ttk.Entry(top2, textvariable=self.sequence_var, width=50).pack(side=tk.LEFT, padx=(4, 8))
        ttk.Button(top2, text="Sequenz erklären",
                   command=self._explain_sequence).pack(side=tk.LEFT, padx=2)

        # Ausgabebereich
        text_frame = ttk.Frame(self.frame)
        text_frame.pack(fill=tk.BOTH, expand=True, padx=6, pady=(0, 6))

        self.text = tk.Text(text_frame, wrap=tk.WORD, font=("Courier", 10))
        self.text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scroll = ttk.Scrollbar(text_frame, command=self.text.yview)
        scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.text.configure(yscrollcommand=scroll.set)
        self.text.configure(state=tk.DISABLED)

    def on_project_changed(self):
        self._clear()

    def on_training_done(self):
        self._clear()

    def _set_text(self, text: str):
        self.text.configure(state=tk.NORMAL)
        self.text.delete("1.0", tk.END)
        self.text.insert("1.0", text)
        self.text.configure(state=tk.DISABLED)

    def _clear(self):
        if not self.main.wrapper.is_trained():
            self._set_text(
                "Noch keine XAI-Erklärungen verfügbar.\n\n"
                "Führen Sie in Registerkarte 2 (LRM-Analyse) "
                "'Modelle trainieren' aus."
            )
        else:
            self._set_text(
                "Bereit. Geben Sie ein Symbol oder eine Sequenz ein.\n"
                "Tipp: Symbole finden Sie im Kategorienkatalog "
                "(Registerkarte 2)."
            )

    def _explain_symbol(self):
        if not self.main.wrapper.is_trained():
            self._clear()
            return
        symbol = self.symbol_var.get().strip()
        if not symbol:
            self._set_text("Bitte ein Symbol eingeben.")
            return
        try:
            result = self.main.wrapper.explain_symbol(symbol)
            self._set_text(result)
        except Exception as e:
            self._set_text(f"Fehler: {e}")

    def _explain_all_models(self):
        if not self.main.wrapper.is_trained():
            self._clear()
            return
        symbol = self.symbol_var.get().strip()
        if not symbol:
            self._set_text("Bitte ein Symbol eingeben.")
            return
        try:
            all_expl = self.main.wrapper.explain_all_models(symbol)
            lines = [f"Modellvergleich für Symbol '{symbol}'", "=" * 60]
            for model_name, expl in all_expl.items():
                lines.append(f"\n── {model_name} ──")
                if isinstance(expl, dict):
                    for c in expl.get("content", []):
                        lines.append(c)
                else:
                    lines.append(str(expl))
            self._set_text("\n".join(lines))
        except Exception as e:
            self._set_text(f"Fehler: {e}")

    def _explain_sequence(self):
        if not self.main.wrapper.is_trained():
            self._clear()
            return
        seq_str = self.sequence_var.get().strip()
        if not seq_str:
            self._set_text("Bitte eine Sequenz eingeben.")
            return
        sequence = [s.strip() for s in seq_str.replace(",", "→").split("→") if s.strip()]
        try:
            result = self.main.wrapper.explain_sequence(sequence)
            self._set_text(result)
        except Exception as e:
            self._set_text(f"Fehler: {e}")