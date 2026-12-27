#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Tab 6: Weitere Modelle (Petri, HMM, CRF, ARS 2.0).
"""

import tkinter as tk
from tkinter import ttk


class ModelsTab:
    def __init__(self, notebook, main_window):
        self.notebook = notebook
        self.main = main_window
        self.frame = ttk.Frame(notebook)
        self._build_ui()

    def _build_ui(self):
        top = ttk.Frame(self.frame, padding=(6, 4))
        top.pack(side=tk.TOP, fill=tk.X)

        ttk.Button(top, text="Aktualisieren",
                   command=self._refresh).pack(side=tk.LEFT, padx=2)

        self.status_var = tk.StringVar(value="")
        ttk.Label(top, textvariable=self.status_var,
                  foreground="darkblue").pack(side=tk.LEFT, padx=(16, 0))

        self.sub_notebook = ttk.Notebook(self.frame)
        self.sub_notebook.pack(fill=tk.BOTH, expand=True, padx=6, pady=(0, 6))

        self._texts = {}
        for name in ["Petri-Netz", "HMM", "CRF", "ARS 2.0"]:
            tab = ttk.Frame(self.sub_notebook)
            self.sub_notebook.add(tab, text=name)

            text_frame = ttk.Frame(tab)
            text_frame.pack(fill=tk.BOTH, expand=True, padx=4, pady=4)

            t = tk.Text(text_frame, wrap=tk.WORD, font=("Courier", 10), state=tk.DISABLED)
            t.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
            scroll = ttk.Scrollbar(text_frame, command=t.yview)
            scroll.pack(side=tk.RIGHT, fill=tk.Y)
            t.configure(yscrollcommand=scroll.set)
            self._texts[name] = t

    def on_project_changed(self):
        self._refresh()

    def on_training_done(self):
        self._refresh()

    def _set_text(self, name: str, text: str):
        t = self._texts[name]
        t.configure(state=tk.NORMAL)
        t.delete("1.0", tk.END)
        t.insert("1.0", text)
        t.configure(state=tk.DISABLED)

    def _refresh(self):
        w = self.main.wrapper
        available = w.available_models()

        self._set_text("Petri-Netz", w.get_petri_string())
        self._set_text("HMM", w.get_hmm_string())
        self._set_text("CRF", w.get_crf_string())
        self._set_text("ARS 2.0", w.get_ars20_string())

        active = sum(1 for v in available.values() if v)
        self.status_var.set(f"{active}/5 Modelle trainiert")