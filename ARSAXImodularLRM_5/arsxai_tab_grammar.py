#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Tab 3: Grammatik + Grammatik-Editor + Versionierung (Stufe 4).

Buttons:
- Aktualisieren
- Nonterminal umbenennen
- Original wiederherstellen
- Operationen anzeigen
- Als Textdatei exportieren

Versionierung:
- Dropdown "Version"
- Version speichern
- Version vergleichen
- Zu Version wechseln
- Version löschen
"""

import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from typing import Optional

from arsxai_dialogs import show_error_dialog, show_error_from_exception


# ============================================================================
# DIALOGS
# ============================================================================

class RenameNonterminalDialog(tk.Toplevel):
    def __init__(self, parent, nonterminals: list, existing_terminals: list):
        super().__init__(parent)
        self.result: Optional[tuple] = None
        self._nonterminals = sorted(nonterminals)
        self._existing = set(nonterminals) | set(existing_terminals)

        self.title("Nonterminal umbenennen")
        self.geometry("520x320")
        self.transient(parent)
        self.grab_set()

        frame = ttk.Frame(self, padding=16)
        frame.pack(fill=tk.BOTH, expand=True)

        ttk.Label(frame,
                  text="Nonterminal auswählen und neuen Namen vergeben.",
                  font=("TkDefaultFont", 11, "bold")).pack(anchor=tk.W, pady=(0, 12))

        row1 = ttk.Frame(frame)
        row1.pack(fill=tk.X, pady=(0, 8))
        ttk.Label(row1, text="Alt:", width=8).pack(side=tk.LEFT)
        self.old_var = tk.StringVar()
        self.old_combo = ttk.Combobox(row1, textvariable=self.old_var,
                                       values=self._nonterminals,
                                       state="readonly", width=50)
        self.old_combo.pack(side=tk.LEFT, fill=tk.X, expand=True)
        if self._nonterminals:
            self.old_combo.current(0)

        row2 = ttk.Frame(frame)
        row2.pack(fill=tk.X, pady=(0, 8))
        ttk.Label(row2, text="Neu:", width=8).pack(side=tk.LEFT)
        self.new_var = tk.StringVar()
        ttk.Entry(row2, textvariable=self.new_var, width=50).pack(
            side=tk.LEFT, fill=tk.X, expand=True)

        row3 = ttk.Frame(frame)
        row3.pack(fill=tk.X, pady=(0, 12))
        ttk.Label(row3, text="Grund:", width=8).pack(side=tk.LEFT, anchor=tk.N)
        self.reason_var = tk.StringVar()
        ttk.Entry(row3, textvariable=self.reason_var, width=50).pack(
            side=tk.LEFT, fill=tk.X, expand=True)

        ttk.Label(frame,
                  text="Hinweis: Nur ASCII-Buchstaben, Ziffern und Unterstriche. "
                       "Kein Konflikt mit bestehenden Nonterminalen/Terminalen.",
                  foreground="darkorange", wraplength=480).pack(anchor=tk.W, pady=(0, 8))

        btn_frame = ttk.Frame(frame)
        btn_frame.pack(fill=tk.X, pady=(12, 0))
        ttk.Button(btn_frame, text="Abbrechen",
                   command=self._cancel).pack(side=tk.RIGHT)
        ttk.Button(btn_frame, text="Umbenennen",
                   command=self._confirm).pack(side=tk.RIGHT, padx=(0, 8))

    def _confirm(self):
        old = self.old_var.get().strip()
        new = self.new_var.get().strip()
        reason = self.reason_var.get().strip()
        if not old or not new:
            messagebox.showwarning("Eingabe fehlt", "Bitte alt und neu ausfüllen.",
                                   parent=self)
            return
        if new == old:
            messagebox.showinfo("Keine Änderung",
                                "Alter und neuer Name sind identisch.", parent=self)
            return
        if new in self._existing:
            messagebox.showwarning("Kollision",
                                   f"Der Name '{new}' ist bereits vergeben.", parent=self)
            return
        self.result = (old, new, reason)
        self.destroy()

    def _cancel(self):
        self.result = None
        self.destroy()


class SaveVersionDialog(tk.Toplevel):
    """Dialog: Version speichern (Label + Beschreibung)."""

    def __init__(self, parent, default_label: str):
        super().__init__(parent)
        self.result: Optional[tuple] = None

        self.title("Version speichern")
        self.geometry("520x300")
        self.transient(parent)
        self.grab_set()

        frame = ttk.Frame(self, padding=16)
        frame.pack(fill=tk.BOTH, expand=True)

        ttk.Label(frame, text="Version der Grammatik festhalten.",
                  font=("TkDefaultFont", 11, "bold")).pack(anchor=tk.W, pady=(0, 12))

        ttk.Label(frame, text="Label:").pack(anchor=tk.W)
        self.label_var = tk.StringVar(value=default_label)
        ttk.Entry(frame, textvariable=self.label_var, width=60).pack(
            fill=tk.X, pady=(0, 12))

        ttk.Label(frame, text="Beschreibung (optional):").pack(anchor=tk.W)
        self.desc_text = tk.Text(frame, height=4, width=60, font=("TkDefaultFont", 10))
        self.desc_text.pack(fill=tk.X, pady=(0, 12))

        btn_frame = ttk.Frame(frame)
        btn_frame.pack(fill=tk.X, pady=(8, 0))
        ttk.Button(btn_frame, text="Abbrechen", command=self._cancel).pack(side=tk.RIGHT)
        ttk.Button(btn_frame, text="Speichern", command=self._confirm).pack(
            side=tk.RIGHT, padx=(0, 8))

    def _confirm(self):
        label = self.label_var.get().strip()
        if not label:
            messagebox.showwarning("Label fehlt", "Bitte ein Label eingeben.",
                                   parent=self)
            return
        description = self.desc_text.get("1.0", tk.END).strip()
        self.result = (label, description)
        self.destroy()

    def _cancel(self):
        self.result = None
        self.destroy()


class DiffVersionsDialog(tk.Toplevel):
    """Dialog: Versionen vergleichen."""

    def __init__(self, parent, diff: dict):
        super().__init__(parent)
        self.title("Versionen vergleichen")
        self.geometry("640x480")
        self.transient(parent)

        frame = ttk.Frame(self, padding=16)
        frame.pack(fill=tk.BOTH, expand=True)

        v1 = diff["v1"]
        v2 = diff["v2"]
        ttk.Label(frame,
                  text=f"{v1['version_id']} ({v1['label']}) ↔ "
                       f"{v2['version_id']} ({v2['label']})",
                  font=("TkDefaultFont", 11, "bold")).pack(anchor=tk.W, pady=(0, 8))

        ttk.Label(frame, text=f"Zusammenfassung: {diff['summary']}",
                  foreground="darkblue").pack(anchor=tk.W, pady=(0, 8))

        ttk.Label(frame,
                  text=f"Gemeinsames Präfix: {diff['common_prefix']} Operation(en)",
                  foreground="gray").pack(anchor=tk.W, pady=(0, 8))

        text_frame = ttk.Frame(frame)
        text_frame.pack(fill=tk.BOTH, expand=True, pady=(0, 8))
        text = tk.Text(text_frame, wrap=tk.WORD, font=("Courier", 9))
        text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scroll = ttk.Scrollbar(text_frame, command=text.yview)
        scroll.pack(side=tk.RIGHT, fill=tk.Y)
        text.configure(yscrollcommand=scroll.set)

        if diff["only_in_v1"]:
            text.insert(tk.END, f"\n=== Nur in {v1['version_id']} ===\n")
            for op in diff["only_in_v1"]:
                text.insert(tk.END, f"  {self._fmt_op(op)}\n")
        if diff["only_in_v2"]:
            text.insert(tk.END, f"\n=== Nur in {v2['version_id']} ===\n")
            for op in diff["only_in_v2"]:
                text.insert(tk.END, f"  {self._fmt_op(op)}\n")
        if not diff["only_in_v1"] and not diff["only_in_v2"]:
            text.insert(tk.END, "\nBeide Versionen haben identische Operationen.\n")
        text.configure(state=tk.DISABLED)

        ttk.Button(frame, text="Schließen",
                   command=self.destroy).pack(anchor=tk.E)

    @staticmethod
    def _fmt_op(op: dict) -> str:
        kind = op.get("op", "?")
        if kind == "rename_nonterminal":
            return f"rename: {op.get('old')} → {op.get('new')}"
        if kind == "add_production":
            return f"add_production: {op.get('lhs')} → {' '.join(op.get('rhs', []))}"
        if kind == "remove_production":
            return f"remove_production: {op.get('lhs')} → {' '.join(op.get('rhs', []))}"
        if kind == "modify_production":
            return (f"modify_production: {op.get('lhs')}: "
                    f"{' '.join(op.get('old_rhs', []))} → "
                    f"{' '.join(op.get('new_rhs', []))}")
        if kind == "add_nonterminal":
            return f"add_nonterminal: {op.get('name')}"
        if kind == "remove_nonterminal":
            return f"remove_nonterminal: {op.get('name')}"
        if kind == "set_start_symbol":
            return f"set_start_symbol: {op.get('name')}"
        return kind


# ============================================================================
# GRAMMATIK-TAB
# ============================================================================

class GrammarTab:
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
        ttk.Button(top, text="Nonterminal umbenennen …",
                   command=self._on_rename).pack(side=tk.LEFT, padx=2)
        self.btn_reset = ttk.Button(top, text="Original wiederherstellen",
                                    command=self._on_reset)
        self.btn_reset.pack(side=tk.LEFT, padx=2)
        self.btn_history = ttk.Button(top, text="Operationen anzeigen",
                                      command=self._on_show_history)
        self.btn_history.pack(side=tk.LEFT, padx=2)
        ttk.Button(top, text="Als Textdatei exportieren",
                   command=self._export).pack(side=tk.LEFT, padx=2)

        self.status_var = tk.StringVar(value="Kein Training")
        ttk.Label(top, textvariable=self.status_var,
                  foreground="darkblue").pack(side=tk.LEFT, padx=(16, 0))

        self.version_var = tk.StringVar(value="")
        ttk.Label(top, textvariable=self.version_var,
                  foreground="darkgreen").pack(side=tk.LEFT, padx=(8, 0))

        # Versions-Zeile
        vrow = ttk.Frame(self.frame, padding=(6, 4))
        vrow.pack(side=tk.TOP, fill=tk.X)

        ttk.Label(vrow, text="Version:").pack(side=tk.LEFT)
        self.version_combo_var = tk.StringVar()
        self.version_combo = ttk.Combobox(
            vrow, textvariable=self.version_combo_var, state="readonly", width=40,
        )
        self.version_combo.pack(side=tk.LEFT, padx=(4, 8))
        self.version_combo.bind("<<ComboboxSelected>>", self._on_version_selected)

        ttk.Button(vrow, text="Version speichern",
                   command=self._on_save_version).pack(side=tk.LEFT, padx=2)
        self.btn_restore_version = ttk.Button(
            vrow, text="Zu Version wechseln",
            command=self._on_restore_version, state=tk.DISABLED,
        )
        self.btn_restore_version.pack(side=tk.LEFT, padx=2)
        self.btn_compare_versions = ttk.Button(
            vrow, text="Versionen vergleichen …",
            command=self._on_compare_versions, state=tk.DISABLED,
        )
        self.btn_compare_versions.pack(side=tk.LEFT, padx=2)
        self.btn_delete_version = ttk.Button(
            vrow, text="Version löschen",
            command=self._on_delete_version, state=tk.DISABLED,
        )
        self.btn_delete_version.pack(side=tk.LEFT, padx=2)

        text_frame = ttk.Frame(self.frame)
        text_frame.pack(fill=tk.BOTH, expand=True, padx=6, pady=(0, 6))

        self.text = tk.Text(text_frame, wrap=tk.WORD, font=("Courier", 10))
        self.text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scroll = ttk.Scrollbar(text_frame, command=self.text.yview)
        scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.text.configure(yscrollcommand=scroll.set)
        self.text.configure(state=tk.DISABLED)

    # ------------------------------------------------------------------
    # Benachrichtigungen
    # ------------------------------------------------------------------

    def on_project_changed(self):
        self._refresh()
        self._refresh_version_combo()

    def on_training_done(self):
        self._refresh()
        self._refresh_version_combo()

    # ------------------------------------------------------------------
    # Anzeige
    # ------------------------------------------------------------------

    def _refresh(self):
        self.text.configure(state=tk.NORMAL)
        self.text.delete("1.0", tk.END)
        if not self.main.wrapper.is_trained():
            self.text.insert(tk.END,
                "Noch keine Grammatik verfügbar.\n\n"
                "Führen Sie in Registerkarte 2 (LRM-Analyse) "
                "'Modelle trainieren' aus.")
            self.status_var.set("Kein Training")
            self.version_var.set("")
        else:
            grammar_str = self.main.wrapper.get_grammar_string()
            self.text.insert(tk.END, grammar_str)
            self.status_var.set(
                f"Konfidenz: {self.main.wrapper.grammar.confidence:.0%}, "
                f"{len(self.main.wrapper.grammar.nonterminals)} Nonterminale, "
                f"{len(self.main.wrapper.grammar.terminals)} Terminale"
            )
            if self.main.project:
                self.version_var.set(
                    f"| Version: {self.main.project.get_grammar_version()}"
                )
        self.text.configure(state=tk.DISABLED)
        self._update_buttons()

    def _update_buttons(self):
        has_ops = bool(
            self.main.project and self.main.project.grammar_operations
        )
        state = tk.NORMAL if has_ops else tk.DISABLED
        self.btn_reset.configure(state=state)
        self.btn_history.configure(state=state)

        has_versions = bool(
            self.main.project and self.main.project.grammar_versions
        )
        state = tk.NORMAL if has_versions else tk.DISABLED
        self.btn_restore_version.configure(state=state)
        self.btn_compare_versions.configure(state=state)
        self.btn_delete_version.configure(state=state)

    def _refresh_version_combo(self):
        if not self.main.project:
            self.version_combo["values"] = []
            return
        versions = self.main.project.get_grammar_versions()
        if not versions:
            self.version_combo["values"] = ["(keine Versionen)"]
            self.version_combo_var.set("(keine Versionen)")
            return
        values = [
            f"{v['version_id']} – {v['label']} "
            f"({len(v.get('operations', []))} Op.)"
            for v in versions
        ]
        self.version_combo["values"] = values
        self.version_combo_var.set(values[-1] if values else "")

    def _on_version_selected(self, event=None):
        pass  # Auswahl wird bei den Aktionen ausgelesen

    def _selected_version_id(self) -> Optional[str]:
        if not self.main.project:
            return None
        val = self.version_combo_var.get()
        if not val or val.startswith("("):
            return None
        # "v1 – label" → "v1"
        return val.split(" – ")[0].strip()

    # ------------------------------------------------------------------
    # Aktionen: Rename / Reset / History
    # ------------------------------------------------------------------

    def _on_rename(self):
        if not self.main.wrapper.is_trained():
            messagebox.showinfo("Kein Training",
                                "Erst 'Modelle trainieren' ausführen.",
                                parent=self.main.root)
            return
        g = self.main.wrapper.grammar
        dlg = RenameNonterminalDialog(
            self.main.root,
            nonterminals=list(g.nonterminals),
            existing_terminals=list(g.terminals),
        )
        self.main.root.wait_window(dlg)
        if dlg.result is None:
            return
        old, new, reason = dlg.result
        try:
            result = self.main.wrapper.rename_nonterminal(old, new)
        except Exception as e:
            show_error_from_exception(self.main.root, e)
            return

        from arsxai_grammar_editor import make_operation
        op = make_operation("rename_nonterminal", old=old, new=new, reason=reason)
        op["changed_refs"] = result.get("changed_refs", 0)
        self.main.project.record_grammar_operation(op)
        self.main.project.save()
        self._refresh()
        self.main._notify_training_done()
        self.main.set_status(
            f"Nonterminal umbenannt: {old} → {new} "
            f"({result.get('changed_refs', 0)} Referenzen)"
        )

    def _on_reset(self):
        if not self.main.project:
            return
        if not self.main.project.grammar_operations:
            return
        n = len(self.main.project.grammar_operations)
        answer = messagebox.askyesno(
            "Original wiederherstellen?",
            f"Alle {n} Operation(en) an der Grammatik werden zurückgenommen.\n\n"
            f"Die Grammatik wird aus den aktuellen Ketten neu induziert. "
            f"Die Operationsliste wird geleert (Versionen bleiben erhalten).\n\n"
            f"Fortfahren?",
            parent=self.main.root,
        )
        if not answer:
            return
        chains = [list(c) for c in self.main.project.chains.values()]
        if not chains:
            show_error_dialog(
                self.main.root,
                "Keine Ketten vorhanden.",
                "Die Grammatik kann nicht neu induziert werden.",
                "Erst LRM-Analyse durchführen.",
            )
            return
        try:
            self.main.wrapper.reinduce_grammar(chains)
        except Exception as e:
            show_error_from_exception(self.main.root, e)
            return
        self.main.project.reset_grammar_operations()
        self.main.project.save()
        self._refresh()
        self.main._notify_training_done()
        self.main.set_status("Grammatik auf Original zurückgesetzt.")

    def _on_show_history(self):
        if not self.main.project:
            return
        ops = self.main.project.grammar_operations
        if not ops:
            return
        lines = [f"Grammatik-Operationen ({len(ops)}):", ""]
        for i, op in enumerate(ops, 1):
            lines.append(f"[{i}] {op.get('ts', '?')}")
            kind = op.get("op", "?")
            lines.append(f"    Operation: {kind}")
            if kind == "rename_nonterminal":
                lines.append(f"    {op.get('old', '?')} → {op.get('new', '?')}")
            elif kind in ("add_production", "remove_production"):
                lines.append(f"    {op.get('lhs', '?')} → {' '.join(op.get('rhs', []))}")
            elif kind == "modify_production":
                lines.append(f"    {op.get('lhs', '?')}: "
                             f"{' '.join(op.get('old_rhs', []))} → "
                             f"{' '.join(op.get('new_rhs', []))}")
            elif kind == "add_nonterminal":
                lines.append(f"    neu: {op.get('name', '?')}")
            elif kind == "remove_nonterminal":
                lines.append(f"    entfernt: {op.get('name', '?')}")
            elif kind == "set_start_symbol":
                lines.append(f"    Startsymbol: {op.get('name', '?')}")
            lines.append(f"    Grund: {op.get('reason', '') or '(kein Grund)'}")
            lines.append("")
        messagebox.showinfo("Grammatik-Operationen", "\n".join(lines),
                            parent=self.main.root)

    def _export(self):
        if not self.main.wrapper.is_trained():
            return
        path = filedialog.asksaveasfilename(
            title="Grammatik als Textdatei exportieren",
            defaultextension=".txt",
            filetypes=[("Textdatei", "*.txt")],
            initialdir=str(self.main.project.exports_dir) if self.main.project else None,
        )
        if not path:
            return
        try:
            with open(path, "w", encoding="utf-8") as f:
                f.write(self.main.wrapper.get_grammar_string())
            self.main.set_status(f"Grammatik exportiert: {path}")
        except Exception as e:
            show_error_from_exception(self.main.root, e)

    # ------------------------------------------------------------------
    # Versionierung
    # ------------------------------------------------------------------

    def _on_save_version(self):
        if not self.main.project:
            return
        if not self.main.wrapper.is_trained():
            messagebox.showinfo("Kein Training",
                                "Erst 'Modelle trainieren' ausführen.",
                                parent=self.main.root)
            return
        default_label = f"Version {len(self.main.project.grammar_versions) + 1}"
        dlg = SaveVersionDialog(self.main.root, default_label)
        self.main.root.wait_window(dlg)
        if dlg.result is None:
            return
        label, description = dlg.result
        version = self.main.project.save_grammar_version(
            label=label, description=description
        )
        self.main.project.save()
        self._refresh_version_combo()
        self.main.set_status(
            f"Version gespeichert: {version['version_id']} ({label})"
        )

    def _on_restore_version(self):
        if not self.main.project:
            return
        version_id = self._selected_version_id()
        if not version_id:
            messagebox.showinfo("Keine Version",
                                "Bitte zuerst eine Version auswählen.",
                                parent=self.main.root)
            return
        version = self.main.project.get_grammar_version_by_id(version_id)
        if not version:
            return
        answer = messagebox.askyesno(
            f"Zu Version {version_id} wechseln?",
            f"Label: {version.get('label', '')}\n"
            f"Operationen: {len(version.get('operations', []))}\n"
            f"Erstellt: {version.get('timestamp', '')}\n\n"
            f"Die Grammatik wird neu induziert und die Operations der Version "
            f"werden angewandt. Die aktuelle Operationsliste wird dabei "
            f"überschrieben.\n\nFortfahren?",
            parent=self.main.root,
        )
        if not answer:
            return
        chains = [list(c) for c in self.main.project.chains.values()]
        if not chains:
            show_error_dialog(
                self.main.root,
                "Keine Ketten vorhanden.",
                "Grammatik kann nicht neu induziert werden.",
                "Erst LRM-Analyse durchführen.",
            )
            return
        try:
            self.main.wrapper.restore_grammar_version(
                chains, version.get("operations", [])
            )
        except Exception as e:
            show_error_from_exception(self.main.root, e)
            return
        self.main.project.restore_grammar_version(version_id)
        self.main.project.save()
        self._refresh()
        self.main._notify_training_done()
        self.main.set_status(
            f"Zu Version {version_id} gewechselt "
            f"({len(version.get('operations', []))} Operation(en))"
        )

    def _on_compare_versions(self):
        if not self.main.project:
            return
        versions = self.main.project.get_grammar_versions()
        if len(versions) < 2:
            messagebox.showinfo(
                "Zu wenige Versionen",
                "Mindestens zwei Versionen nötig, um zu vergleichen.",
                parent=self.main.root,
            )
            return
        from tkinter.simpledialog import askstring
        ids = [v["version_id"] for v in versions]
        v1 = askstring("Version 1",
                       f"Erste Version (eine von {ids}):",
                       initialvalue=ids[0],
                       parent=self.main.root)
        if not v1:
            return
        v2 = askstring("Version 2",
                       f"Zweite Version (eine von {ids}):",
                       initialvalue=ids[-1],
                       parent=self.main.root)
        if not v2:
            return
        if v1 not in ids or v2 not in ids:
            messagebox.showwarning("Ungültige Version",
                                   f"Version nicht gefunden: {v1} / {v2}",
                                   parent=self.main.root)
            return
        diff = self.main.project.diff_grammar_versions(v1, v2)
        if "error" in diff:
            messagebox.showwarning("Fehler", diff["error"], parent=self.main.root)
            return
        dlg = DiffVersionsDialog(self.main.root, diff)
        self.main.root.wait_window(dlg)

    def _on_delete_version(self):
        if not self.main.project:
            return
        version_id = self._selected_version_id()
        if not version_id:
            return
        if not messagebox.askyesno(
            "Version löschen?",
            f"Version {version_id} wirklich löschen?\n\n"
            f"Die aktuelle Grammatik bleibt unverändert – nur der "
            f"gespeicherte Schnappschuss wird entfernt.",
            parent=self.main.root,
        ):
            return
        if self.main.project.delete_grammar_version(version_id):
            self.main.project.save()
            self._refresh_version_combo()
            self.main.set_status(f"Version gelöscht: {version_id}")