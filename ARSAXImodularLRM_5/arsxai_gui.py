#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Hauptfenster der ARSXAI-Desktop-Anwendung.

Enthält 13 Tabs:
1. Transkript, 2. LRM-Analyse, 3. Grammatik, 4. Muster, 5. XAI,
6. Modelle, 7. Visualisierung, 8. Statistiken, 9. Export, 10. Parser,
11. Regeln, 12. Interakte, 13. Transformationen
"""

import json
import sys
from pathlib import Path
from typing import Dict, List, Optional

import tkinter as tk
from tkinter import ttk, filedialog, messagebox

from config import Config, get_config_path
from project import Project, ProjectError
from transcript_io import load_transcript, TranscriptFormatError, format_txt
from lrm_client import LRMClient, LRMError
from arsxai_wrapper import ARSXAIWrapper

from arsxai_dialogs import (
    APIKeyDialog, show_error_dialog, show_error_from_exception,
)

from arsxai_tab_transcript import TranscriptTab
from arsxai_tab_lrm import LRMTab
from arsxai_tab_grammar import GrammarTab
from arsxai_tab_patterns import PatternsTab
from arsxai_tab_xai import XAITab
from arsxai_tab_models import ModelsTab
from arsxai_tab_visualize import VisualizeTab
from arsxai_tab_stats import StatsTab
from arsxai_tab_export import ExportTab
from arsxai_tab_parser import ParserTab
from arsxai_tab_rules import ProductionRulesTab
from arsxai_tab_interacts import InteractsTab
from arsxai_tab_transforms import TransformsTab


class ARSXAIMainWindow:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("ARSXAI – Qualitative Sequenzanalyse")
        self.root.geometry("1400x900")
        self.root.minsize(1100, 700)

        self.config = Config.load()
        self.project: Optional[Project] = None
        self.wrapper = ARSXAIWrapper()
        self._lrm_client: Optional[LRMClient] = None
        self._autosave_job: Optional[str] = None

        self._setup_style()
        self._build_menu()
        self._build_toolbar()
        self._build_statusbar()
        self._build_notebook()

        self._update_title()
        self._update_status()
        self._schedule_autosave()

        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    def _setup_style(self):
        style = ttk.Style()
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass

    def _build_menu(self):
        menubar = tk.Menu(self.root)
        self.root.config(menu=menubar)

        file_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="Datei", menu=file_menu)
        file_menu.add_command(label="Neues Projekt …", command=self._on_new_project,
                              accelerator="Strg+N")
        file_menu.add_command(label="Projekt öffnen …", command=self._on_open_project,
                              accelerator="Strg+O")
        file_menu.add_command(label="Projekt speichern", command=self._on_save_project,
                              accelerator="Strg+S")
        file_menu.add_command(label="Projekt speichern unter …",
                              command=self._on_save_as_project)
        file_menu.add_separator()
        self._recent_menu = tk.Menu(file_menu, tearoff=0)
        file_menu.add_cascade(label="Letzte Projekte", menu=self._recent_menu)
        self._rebuild_recent_menu()
        file_menu.add_separator()
        export_menu = tk.Menu(file_menu, tearoff=0)
        file_menu.add_cascade(label="Exportieren", menu=export_menu)
        export_menu.add_command(label="JSON",
                                command=lambda: self._quick_export("json"))
        export_menu.add_command(label="HTML",
                                command=lambda: self._quick_export("html"))
        export_menu.add_command(label="LaTeX",
                                command=lambda: self._quick_export("latex"))
        export_menu.add_command(label="Projekt als ZIP",
                                command=self._export_project_zip)
        export_menu.add_separator()
        gen_menu = tk.Menu(export_menu, tearoff=0)
        export_menu.add_cascade(label="Generator", menu=gen_menu)
        gen_menu.add_command(label="Python …",
                             command=lambda: self._export_generator("py"))
        gen_menu.add_command(label="Common Lisp …",
                             command=lambda: self._export_generator("lisp"))
        gen_menu.add_command(label="Scheme …",
                             command=lambda: self._export_generator("scheme"))
        file_menu.add_separator()
        file_menu.add_command(label="Einstellungen → API …",
                              command=self._on_api_settings)
        file_menu.add_command(label="Beenden", command=self._on_close)

        edit_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="Bearbeiten", menu=edit_menu)
        edit_menu.add_command(label="Rückgängig",
                              command=lambda: self._send_to_transcript("undo"),
                              accelerator="Strg+Z")
        edit_menu.add_command(label="Wiederholen",
                              command=lambda: self._send_to_transcript("redo"),
                              accelerator="Strg+Y")
        edit_menu.add_separator()
        edit_menu.add_command(label="Suchen",
                              command=lambda: self._send_to_transcript("find"),
                              accelerator="Strg+F")

        analysis_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="Analyse", menu=analysis_menu)
        analysis_menu.add_command(label="LRM-Analyse starten",
                                  command=self._on_start_lrm_analysis)
        analysis_menu.add_command(label="Modelle trainieren",
                                  command=self._on_start_training)
        analysis_menu.add_command(label="Validierung",
                                  command=self._on_run_validation)
        analysis_menu.add_separator()
        analysis_menu.add_command(label="Kategorien verwalten",
                                  command=self._on_manage_categories)
        analysis_menu.add_separator()
        analysis_menu.add_command(label="Projekt-Framing löschen …",
                                  command=self._on_delete_project_framing)

        view_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="Ansicht", menu=view_menu)
        view_menu.add_command(label="Schrift vergrößern",
                              command=lambda: self._change_font(+1))
        view_menu.add_command(label="Schrift verkleinern",
                              command=lambda: self._change_font(-1))

        help_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="Hilfe", menu=help_menu)
        help_menu.add_command(label="Schnellstart",
                              command=self._show_quickstart)
        help_menu.add_command(label="Handbuch öffnen",
                              command=self._open_manual)
        help_menu.add_separator()
        help_menu.add_command(label="Modulstatus",
                              command=self._show_module_status)
        help_menu.add_command(label="Über", command=self._show_about)

        self.root.bind("<Control-n>", lambda e: self._on_new_project())
        self.root.bind("<Control-o>", lambda e: self._on_open_project())
        self.root.bind("<Control-s>", lambda e: self._on_save_project())
        self.root.bind("<F1>", lambda e: self._show_quickstart())

    def _rebuild_recent_menu(self):
        self._recent_menu.delete(0, tk.END)
        recents = self.config.recent_projects
        if not recents:
            self._recent_menu.add_command(label="(keine)", state=tk.DISABLED)
            return
        for path in recents:
            label = Path(path).name + "  –  " + path
            self._recent_menu.add_command(
                label=label,
                command=lambda p=path: self._open_project_at(Path(p)),
            )

    def _build_toolbar(self):
        toolbar = ttk.Frame(self.root, padding=(6, 4))
        toolbar.pack(side=tk.TOP, fill=tk.X)
        buttons = [
            ("Neu", "Neues Projekt anlegen (Strg+N)", self._on_new_project),
            ("Öffnen", "Projekt öffnen (Strg+O)", self._on_open_project),
            ("Speichern", "Projekt speichern (Strg+S)", self._on_save_project),
            ("LRM-Analyse", "LRM-Analyse starten", self._on_start_lrm_analysis),
            ("Trainieren", "ARSXAI-Modelle trainieren", self._on_start_training),
            ("Exportieren", "Ergebnisse exportieren", self._on_quick_export_menu),
        ]
        for label, tip, cmd in buttons:
            b = ttk.Button(toolbar, text=label, command=cmd)
            b.pack(side=tk.LEFT, padx=2)
            self._attach_tooltip(b, tip)

    def _attach_tooltip(self, widget, text: str):
        def enter(event):
            tip = tk.Toplevel(widget)
            tip.wm_overrideredirect(True)
            tip.wm_geometry(f"+{event.x_root + 12}+{event.y_root + 12}")
            tk.Label(tip, text=text, background="lightyellow",
                     relief="solid", borderwidth=1).pack()
            widget._tooltip = tip
        def leave(event):
            tip = getattr(widget, "_tooltip", None)
            if tip:
                tip.destroy()
                widget._tooltip = None
        widget.bind("<Enter>", enter)
        widget.bind("<Leave>", leave)

    def _build_statusbar(self):
        bar = ttk.Frame(self.root, padding=(6, 2))
        bar.pack(side=tk.BOTTOM, fill=tk.X)
        self._status_project = tk.StringVar(value="Kein Projekt geladen")
        self._status_transcript = tk.StringVar(value="")
        self._status_message = tk.StringVar(value="Bereit")
        ttk.Label(bar, textvariable=self._status_project, relief="sunken",
                  padding=(6, 2)).pack(side=tk.LEFT, padx=(0, 4))
        ttk.Label(bar, textvariable=self._status_transcript, relief="sunken",
                  padding=(6, 2)).pack(side=tk.LEFT, padx=(0, 4))
        ttk.Label(bar, textvariable=self._status_message, relief="sunken",
                  padding=(6, 2)).pack(side=tk.LEFT, fill=tk.X, expand=True)

    def _build_notebook(self):
        self.notebook = ttk.Notebook(self.root)
        self.notebook.pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=4, pady=4)

        self.tab_transcript = TranscriptTab(self.notebook, self)
        self.tab_lrm = LRMTab(self.notebook, self)
        self.tab_grammar = GrammarTab(self.notebook, self)
        self.tab_patterns = PatternsTab(self.notebook, self)
        self.tab_xai = XAITab(self.notebook, self)
        self.tab_models = ModelsTab(self.notebook, self)
        self.tab_visualize = VisualizeTab(self.notebook, self)
        self.tab_stats = StatsTab(self.notebook, self)
        self.tab_export = ExportTab(self.notebook, self)
        self.tab_parser = ParserTab(self.notebook, self)
        self.tab_rules = ProductionRulesTab(self.notebook, self)
        self.tab_interacts = InteractsTab(self.notebook, self)
        self.tab_transforms = TransformsTab(self.notebook, self)

        self.notebook.add(self.tab_transcript.frame, text="1. Transkript")
        self.notebook.add(self.tab_lrm.frame, text="2. LRM-Analyse")
        self.notebook.add(self.tab_grammar.frame, text="3. Grammatik")
        self.notebook.add(self.tab_patterns.frame, text="4. Muster")
        self.notebook.add(self.tab_xai.frame, text="5. XAI-Erklärungen")
        self.notebook.add(self.tab_models.frame, text="6. Modelle")
        self.notebook.add(self.tab_visualize.frame, text="7. Visualisierung")
        self.notebook.add(self.tab_stats.frame, text="8. Statistiken")
        self.notebook.add(self.tab_export.frame, text="9. Export")
        self.notebook.add(self.tab_parser.frame, text="10. Parser")
        self.notebook.add(self.tab_rules.frame, text="11. Regeln")
        self.notebook.add(self.tab_interacts.frame, text="12. Interakte")
        self.notebook.add(self.tab_transforms.frame, text="13. Transformationen")

    def _on_new_project(self):
        folder = filedialog.askdirectory(title="Ordner für neues Projekt wählen")
        if not folder:
            return
        try:
            self.project = Project.create(Path(folder))
        except Exception as e:
            show_error_from_exception(self.root, e)
            return
        self._register_recent(self.project.folder)
        self._notify_project_changed("Neues Projekt angelegt")
        self._update_title()
        self._update_status()

    def _on_open_project(self):
        folder = filedialog.askdirectory(title="Projektordner wählen")
        if not folder:
            return
        self._open_project_at(Path(folder))

    def _open_project_at(self, folder: Path):
        try:
            proj = Project.open(folder)
        except ProjectError as e:
            autosave = Path(folder) / "project.json.autosave"
            if autosave.exists():
                answer = messagebox.askyesno(
                    "Autosave gefunden",
                    f"Im Ordner {folder.name} liegt eine Autosave-Datei.\n\n"
                    f"Das Projekt selbst konnte nicht geöffnet werden:\n{e}\n\n"
                    f"Möchten Sie den Autosave-Stand wiederherstellen?",
                    parent=self.root,
                )
                if answer:
                    try:
                        proj = Project(Path(folder))
                        proj = proj.restore_autosave()
                        proj._dirty = True
                        self.project = proj
                        self._register_recent(folder)
                        self._notify_project_changed("Autosave wiederhergestellt")
                        self._update_title()
                        self._update_status()
                        return
                    except ProjectError as e2:
                        show_error_dialog(
                            self.root,
                            "Autosave konnte nicht wiederhergestellt werden.",
                            str(e2),
                            "Prüfen Sie die Datei project.json.autosave "
                            "manuell oder öffnen Sie ein anderes Projekt.",
                        )
                        return
            show_error_dialog(
                self.root,
                "Projekt konnte nicht geöffnet werden.",
                str(e),
                "Prüfen Sie, ob der Ordner eine project.json enthält. "
                "Falls das Projekt beschädigt ist, prüfen Sie die "
                ".autosave-Datei im selben Ordner.",
            )
            return

        self.project = proj
        self._register_recent(folder)
        self._notify_project_changed("Projekt geöffnet")
        self._update_title()
        self._update_status()
        if not proj.last_training and proj.chains:
            self._auto_train_after_open()

    def _auto_train_after_open(self):
        chains = [list(c) for c in self.project.chains.values()]
        if not chains:
            return
        self.set_status("Trainiere Modelle automatisch (ohne API) …")
        try:
            results = self.wrapper.train_all(
                chains,
                grammar_operations=self.project.grammar_operations,
            )
            self.project.record_training(results)
            self._notify_training_done()
            self.set_status("Training abgeschlossen (automatisch)")
        except Exception as e:
            show_error_from_exception(self.root, e)

    def _on_save_project(self):
        if not self.project:
            return
        try:
            self.project.save()
            self.set_status("Projekt gespeichert")
        except Exception as e:
            show_error_from_exception(self.root, e)

    def _on_save_as_project(self):
        if not self.project:
            return
        folder = filedialog.askdirectory(title="Neuen Speicherort wählen")
        if not folder:
            return
        try:
            new_folder = Path(folder)
            self.project.folder = new_folder
            self.project.save()
            self._register_recent(new_folder)
            self.set_status(f"Projekt gespeichert unter {new_folder}")
        except Exception as e:
            show_error_from_exception(self.root, e)

    def _register_recent(self, folder: Path):
        self.config.add_recent_project(str(folder))
        self.config.set("last_project", str(folder))
        self.config.save()
        self._rebuild_recent_menu()

    def _export_project_zip(self):
        if not self.project:
            return
        path = filedialog.asksaveasfilename(
            title="Projekt als ZIP exportieren",
            defaultextension=".zip",
            filetypes=[("ZIP-Archiv", "*.zip")],
        )
        if not path:
            return
        try:
            self.project.export_to_zip(Path(path))
            self.set_status(f"ZIP exportiert: {path}")
        except Exception as e:
            show_error_from_exception(self.root, e)

    def _on_start_lrm_analysis(self):
        self.tab_lrm.start_analysis()

    def _on_start_training(self):
        if not self.project or not self.project.chains:
            show_error_dialog(
                self.root,
                "Kein Material zum Trainieren.",
                "Es liegen keine Ketten vor.",
                "Führen Sie zuerst eine LRM-Analyse durch "
                "(Registerkarte 2) oder öffnen Sie ein Beispielprojekt.",
            )
            return
        self.tab_lrm.start_training()

    def _on_run_validation(self):
        if not self.project:
            return
        chains = [list(c) for c in self.project.chains.values()]
        if not chains:
            show_error_dialog(
                self.root,
                "Nichts zu validieren.",
                "Keine Ketten vorhanden.",
                "Erst LRM-Analyse durchführen.",
            )
            return
        stats = self.wrapper.get_statistics(chains)
        msg = (
            f"Validierung:\n"
            f"  Ketten: {stats['n_chains']}\n"
            f"  Distinkte Kategorien: {stats['n_distinct_categories']}\n"
            f"  Länge min/max/mittel: "
            f"{stats['min_length']} / {stats['max_length']} / "
            f"{stats['avg_length']:.1f}\n"
        )
        messagebox.showinfo("Validierung", msg, parent=self.root)

    def _on_manage_categories(self):
        self.notebook.select(self.tab_lrm.frame)
        self.tab_lrm.focus_categories()

    def _on_delete_project_framing(self):
        if not self.project:
            show_error_dialog(
                self.root,
                "Kein Projekt geladen.",
                "Es gibt kein Projekt, dessen Framing gelöscht werden könnte.",
                "Datei → Projekt öffnen …",
            )
            return

        has_pf = self.project.has_project_framing()
        has_tf = bool(self.project.transcript_framings)
        if not has_pf and not has_tf:
            messagebox.showinfo(
                "Kein Framing vorhanden",
                "Es gibt kein Projekt-Framing und keine Transkript-Framings, "
                "die gelöscht werden könnten.",
                parent=self.root,
            )
            return

        n_tf = len(self.project.transcript_framings)
        n_chains = len(self.project.chains)
        n_readings = len(self.project.readings_log)

        answer = messagebox.askyesno(
            "Projekt-Framing löschen?",
            f"Folgende Framing-Daten werden gelöscht:\n"
            f"  • Projekt-Framing: {'vorhanden' if has_pf else 'nicht vorhanden'}\n"
            f"  • Transkript-Framings: {n_tf}\n\n"
            f"Was bleibt erhalten:\n"
            f"  • {n_chains} Ketten (chains)\n"
            f"  • {n_readings} Lesarten-Logs (readings_log)\n\n"
            f"Was sich ändert:\n"
            f"  • Die Framing-Anzeige in Registerkarte 2 wird geleert.\n"
            f"  • Die Phase-C-Verifikation ist nicht mehr möglich, bis ein "
            f"neues Framing gesetzt wird.\n"
            f"  • Alle Transkripte müssen neu analysiert werden, damit ein "
            f"neues Framing wirksam wird.\n\n"
            f"Fortfahren?",
            parent=self.root,
        )
        if not answer:
            return

        self.project.project_framing = None
        self.project.transcript_framings = {}
        self.project.framing_verified = False
        self.project.project_framing_frozen = False
        self.project.mark_dirty()
        try:
            self.project.save()
        except Exception as e:
            show_error_from_exception(self.root, e)
            return

        if hasattr(self.tab_lrm, "_refresh_framing_display"):
            try:
                self.tab_lrm._refresh_framing_display()
            except Exception:
                pass

        self.set_status(
            "Projekt-Framing gelöscht. Alle Transkripte müssen neu analysiert "
            "werden, um ein neues Framing wirksam zu machen."
        )

    def _on_quick_export_menu(self):
        menu = tk.Menu(self.root, tearoff=0)
        menu.add_command(label="JSON", command=lambda: self._quick_export("json"))
        menu.add_command(label="HTML", command=lambda: self._quick_export("html"))
        menu.add_command(label="LaTeX", command=lambda: self._quick_export("latex"))
        menu.add_separator()
        menu.add_command(label="Projekt als ZIP", command=self._export_project_zip)
        menu.add_separator()
        menu.add_command(label="Generator (Python) …",
                         command=lambda: self._export_generator("py"))
        menu.add_command(label="Generator (Common Lisp) …",
                         command=lambda: self._export_generator("lisp"))
        menu.add_command(label="Generator (Scheme) …",
                         command=lambda: self._export_generator("scheme"))
        try:
            menu.tk_popup(self.root.winfo_pointerx(), self.root.winfo_pointery())
        finally:
            menu.grab_release()

    def _quick_export(self, fmt: str):
        if not self.wrapper.is_trained():
            show_error_dialog(
                self.root,
                "Noch kein Training abgeschlossen.",
                "Die ARSXAI-Modelle wurden noch nicht trainiert.",
                "Führen Sie zuerst 'Modelle trainieren' aus.",
            )
            return
        if not self.project:
            return

        ext = {"json": ".json", "html": ".html", "latex": ".tex"}[fmt]
        path = filedialog.asksaveasfilename(
            title=f"Export als {fmt.upper()}",
            defaultextension=ext,
            initialdir=str(self.project.exports_dir),
            filetypes=[(f"{fmt.upper()}-Datei", f"*{ext}")],
        )
        if not path:
            return
        try:
            if fmt == "json":
                self.wrapper.export_json(path)
            elif fmt == "html":
                self.wrapper.export_html(path)
            elif fmt == "latex":
                self.wrapper.export_latex(path)
            self.set_status(f"Exportiert: {path}")
        except Exception as e:
            show_error_from_exception(self.root, e)

    def _export_generator(self, fmt: str):
        if not self.wrapper.is_trained():
            show_error_dialog(
                self.root,
                "Noch kein Training abgeschlossen.",
                "Die ARSXAI-Modelle wurden noch nicht trainiert.",
                "Führen Sie zuerst 'Modelle trainieren' aus.",
            )
            return
        if not self.project:
            return
        ext = {"py": ".py", "lisp": ".lisp", "scheme": ".scm"}[fmt]
        title = {"py": "Python", "lisp": "Common Lisp", "scheme": "Scheme"}[fmt]
        path = filedialog.asksaveasfilename(
            title=f"Generator exportieren ({title})",
            defaultextension=ext,
            initialdir=str(self.project.exports_dir),
            filetypes=[(f"{title}-Datei", f"*{ext}")],
        )
        if not path:
            return
        try:
            from arsxai_generator_export import (
                export_python, export_lisp, export_scheme,
            )
            grammar = self.wrapper.grammar
            if fmt == "py":
                export_python(grammar, Path(path))
            elif fmt == "lisp":
                export_lisp(grammar, Path(path))
            elif fmt == "scheme":
                export_scheme(grammar, Path(path))
            self.set_status(f"Generator exportiert: {path}")
        except Exception as e:
            show_error_from_exception(self.root, e)

    def _on_api_settings(self):
        APIKeyDialog(self.root, self.config)
        self._lrm_client = None

    def _show_quickstart(self):
        text = (
            "ARSXAI – Schnellstart\n"
            "======================\n\n"
            "1. API-Schlüssel hinterlegen:\n"
            "   Datei → Einstellungen → API …\n\n"
            "2. Neues Projekt anlegen:\n"
            "   Datei → Neues Projekt … → Ordner wählen\n\n"
            "3. Transkript eingeben oder importieren:\n"
            "   Registerkarte 1 (Transkript)\n\n"
            "4. Optional: Interakt-Metadaten bearbeiten:\n"
            "   Registerkarte 1 → rechtes Panel\n"
            "   oder Registerkarte 12 (Interakte)\n\n"
            "5. LRM-Analyse starten:\n"
            "   Registerkarte 2 → 'Zwei-Phasen-Analyse starten'\n\n"
            "6. Modelle trainieren:\n"
            "   Registerkarte 2 → 'Modelle trainieren'\n\n"
            "7. Grammatik bearbeiten:\n"
            "   Registerkarte 3 (Rename, Versionen)\n"
            "   Registerkarte 11 (Produktionsregeln)\n"
            "   Registerkarte 13 (Transformationen)\n\n"
            "8. Testkreislauf:\n"
            "   Datei → Exportieren → Generator (Python/Lisp/Scheme)\n"
            "   Registerkarte 10 (Parser) → Kette generieren, Baum anzeigen\n\n"
            "9. Exportieren:\n"
            "   Datei → Exportieren → JSON/HTML/LaTeX/ZIP\n\n"
            "Bei Fragen: Hilfe → Handbuch öffnen."
        )
        messagebox.showinfo("Schnellstart", text, parent=self.root)

    def _open_manual(self):
        manual = Path(__file__).parent / "HANDBUCH.md"
        if not manual.exists():
            messagebox.showinfo(
                "Handbuch nicht gefunden",
                f"Die Datei HANDBUCH.md wurde nicht gefunden.\n"
                f"Erwartet: {manual}",
                parent=self.root,
            )
            return
        import webbrowser
        webbrowser.open(manual.as_uri())

    def _show_module_status(self):
        from ARSXAI import MODULE_STATUS
        lines = ["Verfügbare Module:"]
        for name, ok in MODULE_STATUS.items():
            lines.append(f"  {'✓' if ok else '✗'} {name}")
        messagebox.showinfo("Modulstatus", "\n".join(lines), parent=self.root)

    def _show_about(self):
        messagebox.showinfo(
            "Über ARSXAI",
            "ARSXAI – Qualitative Sequenzanalyse\n"
            "mit Explainable AI und LRM-Unterstützung\n\n"
            "Version: Desktop-Edition\n"
            "Kern: ARSXAI.py (unverändert)\n\n"
            "Methodik: Algorithmic Recursive Sequence Analysis\n"
            "          mit Explainable AI (ARSXAI)\n",
            parent=self.root,
        )

    def _change_font(self, delta: int):
        self.config.font_size = self.config.font_size + delta
        self.config.save()
        self.tab_transcript.apply_font_size(self.config.font_size)
        self.set_status(f"Schriftgröße: {self.config.font_size}")

    def _send_to_transcript(self, action: str):
        if action == "undo":
            self.tab_transcript.do_undo()
        elif action == "redo":
            self.tab_transcript.do_redo()
        elif action == "find":
            self.tab_transcript.do_find()

    def _notify_project_changed(self, message: str):
        for tab in [
            self.tab_transcript, self.tab_lrm, self.tab_grammar,
            self.tab_patterns, self.tab_xai, self.tab_models,
            self.tab_visualize, self.tab_stats, self.tab_export,
            self.tab_parser, self.tab_rules, self.tab_interacts,
            self.tab_transforms,
        ]:
            if hasattr(tab, "on_project_changed"):
                try:
                    tab.on_project_changed()
                except Exception:
                    pass
        self.set_status(message)

    def _notify_training_done(self):
        for tab in [
            self.tab_grammar, self.tab_patterns, self.tab_xai,
            self.tab_models, self.tab_visualize, self.tab_stats,
            self.tab_export, self.tab_parser, self.tab_rules,
            self.tab_interacts, self.tab_transforms,
        ]:
            if hasattr(tab, "on_training_done"):
                try:
                    tab.on_training_done()
                except Exception:
                    pass

    def _update_title(self):
        if self.project:
            self.root.title(f"ARSXAI – {self.project.name}")
        else:
            self.root.title("ARSXAI – Qualitative Sequenzanalyse")

    def _update_status(self):
        if self.project:
            summary = self.project.summary()
            self._status_project.set(
                f"Projekt: {summary['name']} "
                f"({summary['n_transcripts']} Transkripte, "
                f"{summary['n_chains']} Ketten, "
                f"{summary['n_categories']} Kategorien)"
            )
        else:
            self._status_project.set("Kein Projekt geladen")

    def set_status(self, message: str):
        self._status_message.set(message)
        self.root.after(200, lambda: self._status_message.set("Bereit"))

    def set_current_transcript(self, name: str):
        self._status_transcript.set(f"Transkript: {name}")

    def _schedule_autosave(self):
        minutes = max(1, self.config.autosave_minutes)
        self._autosave_job = self.root.after(
            minutes * 60 * 1000, self._do_autosave
        )

    def _do_autosave(self):
        if self.project and self.project.is_dirty():
            try:
                self.project.save()
                self.project.save_autosave()
                self.set_status("Autosave durchgeführt")
            except Exception:
                pass
        self._schedule_autosave()

    def _on_close(self):
        if self.project and self.project.is_dirty():
            answer = messagebox.askyesnocancel(
                "Projekt speichern?",
                "Das Projekt wurde geändert. Vor dem Beenden speichern?",
                parent=self.root,
            )
            if answer is None:
                return
            if answer:
                try:
                    self.project.save()
                except Exception as e:
                    show_error_from_exception(self.root, e)
                    return
        if self._autosave_job:
            try:
                self.root.after_cancel(self._autosave_job)
            except Exception:
                pass
        self.root.destroy()

    def get_lrm_client(self) -> Optional[LRMClient]:
        if self._lrm_client is not None:
            return self._lrm_client
        if not self.config.api_key:
            return None
        try:
            self._lrm_client = LRMClient(
                api_key=self.config.api_key,
                model=self.config.model,
                base_url=self.config.base_url,
            )
            return self._lrm_client
        except LRMError:
            return None