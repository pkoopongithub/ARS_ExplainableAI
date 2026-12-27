#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Tab 7: Visualisierung (Grammatikhierarchie, Musterhäufigkeiten).

Verwendet eingebettete matplotlib-Figuren.
"""

import tkinter as tk
from tkinter import ttk

try:
    import matplotlib
    matplotlib.use("TkAgg")
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
    from matplotlib.figure import Figure
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False


class VisualizeTab:
    def __init__(self, notebook, main_window):
        self.notebook = notebook
        self.main = main_window
        self.frame = ttk.Frame(notebook)
        self._canvases = []
        self._build_ui()

    def _build_ui(self):
        top = ttk.Frame(self.frame, padding=(6, 4))
        top.pack(side=tk.TOP, fill=tk.X)

        ttk.Button(top, text="Grammatikhierarchie zeichnen",
                   command=self._draw_grammar).pack(side=tk.LEFT, padx=2)
        ttk.Button(top, text="Musterhäufigkeiten zeichnen",
                   command=self._draw_patterns).pack(side=tk.LEFT, padx=2)

        self.status_var = tk.StringVar(value="")
        ttk.Label(top, textvariable=self.status_var,
                  foreground="darkblue").pack(side=tk.LEFT, padx=(16, 0))

        if not MATPLOTLIB_AVAILABLE:
            ttk.Label(self.frame,
                      text="matplotlib ist nicht verfügbar. "
                           "Visualisierungen sind deaktiviert.").pack(pady=20)
            return

        self.figure_container = ttk.Frame(self.frame)
        self.figure_container.pack(fill=tk.BOTH, expand=True, padx=6, pady=(0, 6))

    def on_project_changed(self):
        self._clear_canvases()

    def on_training_done(self):
        self._clear_canvases()

    def _clear_canvases(self):
        for c in self._canvases:
            try:
                c.get_tk_widget().destroy()
            except Exception:
                pass
        self._canvases = []

    def _new_figure(self, title: str) -> Figure:
        fig = Figure(figsize=(10, 6), dpi=100)
        canvas = FigureCanvasTkAgg(fig, master=self.figure_container)
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        self._canvases.append(canvas)
        return fig, canvas

    def _draw_grammar(self):
        if not MATPLOTLIB_AVAILABLE:
            return
        if not self.main.wrapper.is_trained():
            self.status_var.set("Kein Training – bitte zuerst trainieren.")
            return

        self._clear_canvases()
        fig, canvas = self._new_figure("Grammatikhierarchie")
        ax = fig.add_subplot(111)

        data = self.main.wrapper.get_grammar_graph_data()
        if not data["nodes"]:
            ax.text(0.5, 0.5, "Keine Grammatikdaten",
                    ha="center", va="center", transform=ax.transAxes)
            canvas.draw()
            return

        # Einfaches Layout: Nonterminale in Reihe oben, Terminale in Reihe unten
        nts = [n for n in data["nodes"] if n["type"] == "nonterminal"]
        ts = [n for n in data["nodes"] if n["type"] == "terminal"]

        pos = {}
        for i, n in enumerate(nts):
            pos[n["id"]] = (i, 1)
        for i, n in enumerate(ts):
            pos[n["id"]] = (i, 0)

        # Kanten zeichnen
        for edge in data["edges"]:
            src = pos.get(edge["source"])
            tgt = pos.get(edge["target"])
            if src and tgt:
                ax.annotate(
                    "", xy=tgt, xytext=src,
                    arrowprops=dict(arrowstyle="->", color="gray", alpha=0.5),
                )

        # Knoten zeichnen
        for n in nts:
            x, y = pos[n["id"]]
            ax.plot(x, y, "s", markersize=20, color="lightgreen")
            ax.text(x, y - 0.15, n["id"], ha="center", va="top", fontsize=8)

        for t in ts:
            x, y = pos[t["id"]]
            ax.plot(x, y, "o", markersize=15, color="lightblue")
            ax.text(x, y - 0.15, t["id"], ha="center", va="top", fontsize=7)

        ax.set_title("Grammatikhierarchie")
        ax.axis("off")
        fig.tight_layout()
        canvas.draw()
        self.status_var.set("Grammatikhierarchie gezeichnet")

    def _draw_patterns(self):
        if not MATPLOTLIB_AVAILABLE:
            return
        if not self.main.wrapper.is_trained():
            self.status_var.set("Kein Training – bitte zuerst trainieren.")
            return

        self._clear_canvases()
        fig, canvas = self._new_figure("Musterhäufigkeiten")
        ax = fig.add_subplot(111)

        data = self.main.wrapper.get_pattern_frequency_data(top_n=15)
        if not data["labels"]:
            ax.text(0.5, 0.5, "Keine Muster erkannt",
                    ha="center", va="center", transform=ax.transAxes)
            canvas.draw()
            return

        y_pos = range(len(data["labels"]))
        ax.barh(y_pos, data["values"], color="steelblue")
        ax.set_yticks(list(y_pos))
        ax.set_yticklabels(data["labels"], fontsize=8)
        ax.set_xlabel("Häufigkeit (% der Ketten)")
        ax.set_title("Musterhäufigkeiten")
        ax.invert_yaxis()
        fig.tight_layout()
        canvas.draw()
        self.status_var.set("Musterhäufigkeiten gezeichnet")