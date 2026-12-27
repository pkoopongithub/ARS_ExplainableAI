#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Tab 9: Export.
"""

import tkinter as tk
from tkinter import ttk, filedialog
from pathlib import Path

from arsxai_dialogs import show_error_dialog, show_error_from_exception


class ExportTab:
    def __init__(self, notebook, main_window):
        self.notebook = notebook
        self.main = main_window
        self.frame = ttk.Frame(notebook)
        self._build_ui()

    def _build_ui(self):
        info = ttk.Label(
            self.frame,
            text=(
                "Ergebnisse exportieren\n"
                "=======================\n\n"
                "Wählen Sie das Format. Die Datei wird im Ordner 'exports' "
                "Ihres Projekts abgelegt (oder an einen Ort Ihrer Wahl)."
            ),
            justify=tk.LEFT, padding=16,
        )
        info.pack(anchor=tk.W)

        btn_frame = ttk.Frame(self.frame, padding=16)
        btn_frame.pack(fill=tk.X)

        ttk.Button(btn_frame, text="JSON exportieren",
                   command=lambda: self._export("json")).pack(side=tk.LEFT, padx=2)
        ttk.Button(btn_frame, text="HTML-Bericht exportieren",
                   command=lambda: self._export("html")).pack(side=tk.LEFT, padx=2)
        ttk.Button(btn_frame, text="LaTeX exportieren",
                   command=lambda: self._export("latex")).pack(side=tk.LEFT, padx=2)
        ttk.Button(btn_frame, text="Projekt als ZIP",
                   command=self._export_zip).pack(side=tk.LEFT, padx=2)

        self.status_var = tk.StringVar(value="")
        ttk.Label(self.frame, textvariable=self.status_var,
                  foreground="darkgreen", padding=(16, 4)).pack(anchor=tk.W)

    def on_project_changed(self):
        self.status_var.set("")

    def on_training_done(self):
        pass

    def _export(self, fmt: str):
        if not self.main.wrapper.is_trained():
            show_error_dialog(
                self.main.root,
                "Noch kein Training abgeschlossen.",
                "Die ARSXAI-Modelle wurden noch nicht trainiert.",
                "Führen Sie zuerst in Registerkarte 2 'Modelle trainieren' aus.",
            )
            return
        if not self.main.project:
            return

        ext = {"json": ".json", "html": ".html", "latex": ".tex"}[fmt]
        path = filedialog.asksaveasfilename(
            title=f"Export als {fmt.upper()}",
            defaultextension=ext,
            initialdir=str(self.main.project.exports_dir),
            filetypes=[(f"{fmt.upper()}-Datei", f"*{ext}")],
        )
        if not path:
            return
        try:
            if fmt == "json":
                self.main.wrapper.export_json(path)
            elif fmt == "html":
                self.main.wrapper.export_html(path)
            elif fmt == "latex":
                self.main.wrapper.export_latex(path)
            self.status_var.set(f"Exportiert: {path}")
            self.main.set_status(f"Exportiert: {path}")
        except Exception as e:
            show_error_from_exception(self.main.root, e)

    def _export_zip(self):
        if not self.main.project:
            return
        path = filedialog.asksaveasfilename(
            title="Projekt als ZIP exportieren",
            defaultextension=".zip",
            initialdir=str(self.main.project.exports_dir),
            filetypes=[("ZIP-Archiv", "*.zip")],
        )
        if not path:
            return
        try:
            self.main.project.export_to_zip(Path(path))
            self.status_var.set(f"ZIP exportiert: {path}")
            self.main.set_status(f"ZIP exportiert: {path}")
        except Exception as e:
            show_error_from_exception(self.main.root, e)