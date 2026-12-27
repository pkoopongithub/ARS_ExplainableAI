#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Tab 10: Parser für Terminalketten + Ableitungsbaum.

Buttons:
- Parsen → Kette prüfen, Baum (Top-down) anzeigen
- Top-down → Baum-Darstellung Wurzel oben
- Bottom-up → Baum-Darstellung Blätter zuerst
- Aus Grammatik generieren
"""

import tkinter as tk
from tkinter import ttk

from arsxai_parser import (
    parse_with_diagnostics, parse_chain_string,
    tree_to_ascii_top_down, tree_to_ascii_bottom_up,
)
from arsxai_generator_export import generate_from_grammar
from arsxai_dialogs import show_error_from_exception


class ParserTab:
    def __init__(self, notebook, main_window):
        self.notebook = notebook
        self.main = main_window
        self.frame = ttk.Frame(notebook)
        self._last_tree = None
        self._last_tokens = []
        self._build_ui()

    def _build_ui(self):
        top = ttk.Frame(self.frame, padding=(6, 4))
        top.pack(side=tk.TOP, fill=tk.X)

        ttk.Label(top, text="Kette (→ oder Komma):").pack(side=tk.LEFT)
        self.chain_var = tk.StringVar()
        self.chain_entry = ttk.Entry(top, textvariable=self.chain_var, width=50)
        self.chain_entry.pack(side=tk.LEFT, padx=(4, 8), fill=tk.X, expand=True)
        self.chain_entry.bind("<Return>", lambda e: self._parse())

        ttk.Button(top, text="Parsen",
                   command=self._parse).pack(side=tk.LEFT, padx=2)
        ttk.Button(top, text="Aus Grammatik generieren",
                   command=self._generate).pack(side=tk.LEFT, padx=2)
        ttk.Button(top, text="Leeren",
                   command=self._clear).pack(side=tk.LEFT, padx=2)

        top2 = ttk.Frame(self.frame, padding=(6, 4))
        top2.pack(side=tk.TOP, fill=tk.X)

        self.btn_top_down = ttk.Button(top2, text="Baum Top-down",
                                        command=self._show_top_down)
        self.btn_top_down.pack(side=tk.LEFT, padx=2)

        self.btn_bottom_up = ttk.Button(top2, text="Baum Bottom-up",
                                         command=self._show_bottom_up)
        self.btn_bottom_up.pack(side=tk.LEFT, padx=2)

        self.info_var = tk.StringVar(value="")
        ttk.Label(top2, textvariable=self.info_var,
                  foreground="darkblue").pack(side=tk.LEFT, padx=(16, 0))

        text_frame = ttk.Frame(self.frame)
        text_frame.pack(fill=tk.BOTH, expand=True, padx=6, pady=(0, 6))
        self.text = tk.Text(text_frame, wrap=tk.WORD, font=("Courier", 10),
                            state=tk.DISABLED)
        self.text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scroll = ttk.Scrollbar(text_frame, command=self.text.yview)
        scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.text.configure(yscrollcommand=scroll.set)

        self._refresh_info()
        self._update_buttons()

    def _refresh_info(self):
        if not self.main.wrapper.is_trained():
            self.info_var.set(
                "Keine trainierte Grammatik. Erst 'Modelle trainieren'."
            )
            return
        g = self.main.wrapper.grammar
        self.info_var.set(
            f"Grammatik: {len(g.nonterminals)} Nonterminale, "
            f"{len(g.terminals)} Terminale, "
            f"Startsymbol: {g.start_symbol}, "
            f"Konfidenz: {g.confidence:.0%}"
        )

    def _update_buttons(self):
        has_tree = self._last_tree is not None
        state = tk.NORMAL if has_tree else tk.DISABLED
        self.btn_top_down.configure(state=state)
        self.btn_bottom_up.configure(state=state)

    def on_project_changed(self):
        self._refresh_info()
        self._last_tree = None
        self._last_tokens = []
        self._update_buttons()
        self._clear()

    def on_training_done(self):
        self._refresh_info()
        self._last_tree = None
        self._update_buttons()

    def _set_text(self, text: str):
        self.text.configure(state=tk.NORMAL)
        self.text.delete("1.0", tk.END)
        self.text.insert("1.0", text)
        self.text.configure(state=tk.DISABLED)

    def _clear(self):
        self.chain_var.set("")
        self._set_text("")
        self._last_tree = None
        self._last_tokens = []
        self._update_buttons()

    def _generate(self):
        if not self.main.wrapper.is_trained():
            self.info_var.set("Keine trainierte Grammatik.")
            return
        try:
            chain = generate_from_grammar(self.main.wrapper.grammar, max_depth=20)
        except Exception as e:
            show_error_from_exception(self.main.root, e)
            return
        self.chain_var.set(" → ".join(chain))

    def _parse(self):
        if not self.main.wrapper.is_trained():
            self._set_text(
                "Keine trainierte Grammatik. Erst 'Modelle trainieren'."
            )
            return
        chain_str = self.chain_var.get().strip()
        if not chain_str:
            self._set_text("Bitte eine Kette eingeben oder generieren.")
            return
        try:
            result = self.main.wrapper.parse_with_tree(chain_str)
        except Exception as e:
            show_error_from_exception(self.main.root, e)
            return

        self._last_tokens = result["tokens"]
        self._last_tree = result["tree"]

        lines = []
        lines.append(f"Eingabe:    {' → '.join(result['tokens'])}")
        lines.append(f"Token:      {result['n_tokens']}")
        lines.append(
            f"Ergebnis:   {'✓ ERKANNT' if result['ok'] else '✗ NICHT ERKANNT'}"
        )
        lines.append("")

        if result["ok"] and result["tree"]:
            lines.append("Ableitungsbaum (Top-down):")
            lines.append("")
            lines.append(tree_to_ascii_top_down(result["tree"]))
        else:
            lines.append("Diagnose:")
            for line in result.get("trace", []):
                lines.append(f"  {line}")

        self._set_text("\n".join(lines))
        self._update_buttons()

    def _show_top_down(self):
        if self._last_tree is None:
            return
        self._set_text(tree_to_ascii_top_down(self._last_tree))

    def _show_bottom_up(self):
        if self._last_tree is None:
            return
        self._set_text(tree_to_ascii_bottom_up(self._last_tree))