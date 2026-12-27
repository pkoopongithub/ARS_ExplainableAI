#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Tab 11: Produktionsregeln bearbeiten (Stufe 2).

Erlaubt:
- Regeln ansehen (Treeview)
- Regel hinzufügen / bearbeiten / löschen
- Alternative hinzufügen
- Neues Nonterminal anlegen
- Nonterminal löschen (mit Force-Option)
- Startsymbol ändern
- Konsistenzprüfung (validate_grammar)
- Undo (letzte Operation rückgängig)
- Reset (alle Operationen rückgängig)
"""

import tkinter as tk
from tkinter import ttk, messagebox
from typing import Dict, List, Optional

from arsxai_dialogs import show_error_dialog, show_error_from_exception


class ProductionRuleDialog(tk.Toplevel):
    """Dialog für eine Produktionsregel (Add / Edit / Alternative)."""

    def __init__(self, parent, mode: str, lhs: str = "",
                 rhs: str = "", prob: float = 1.0,
                 nonterminals: list = None, terminals: list = None):
        super().__init__(parent)
        self.mode = mode  # "add" | "edit" | "alternative"
        self.result: Optional[dict] = None
        self._nonterminals = sorted(nonterminals or [])
        self._terminals = sorted(terminals or [])
        self._all_symbols = self._nonterminals + self._terminals

        self.title({"add": "Neue Produktionsregel",
                    "edit": "Produktionsregel bearbeiten",
                    "alternative": "Alternative hinzufügen"}[mode])
        self.geometry("600x360")
        self.transient(parent)
        self.grab_set()

        frame = ttk.Frame(self, padding=16)
        frame.pack(fill=tk.BOTH, expand=True)

        ttk.Label(frame, text="Linke Seite (Nonterminal):",
                  font=("TkDefaultFont", 10, "bold")).pack(anchor=tk.W)
        self.lhs_var = tk.StringVar(value=lhs)
        self.lhs_combo = ttk.Combobox(
            frame, textvariable=self.lhs_var, values=self._nonterminals,
            state="readonly" if mode != "add" else "normal", width=50,
        )
        self.lhs_combo.pack(fill=tk.X, pady=(0, 12))

        ttk.Label(frame, text="Rechte Seite (Symbole, mit Leerzeichen getrennt):",
                  font=("TkDefaultFont", 10, "bold")).pack(anchor=tk.W)
        self.rhs_var = tk.StringVar(value=rhs)
        ttk.Entry(frame, textvariable=self.rhs_var, width=60).pack(
            fill=tk.X, pady=(0, 4),
        )
        ttk.Label(
            frame,
            text=f"Verfügbare Symbole: NT ({len(self._nonterminals)}) + "
                 f"T ({len(self._terminals)}). "
                 f"Beispiel: 'KBBd VBBd' oder 'P_... P_...'",
            foreground="gray", wraplength=520,
        ).pack(anchor=tk.W, pady=(0, 12))

        ttk.Label(frame, text="Wahrscheinlichkeit (optional, leer = gleichverteilt):",
                  font=("TkDefaultFont", 10, "bold")).pack(anchor=tk.W)
        self.prob_var = tk.StringVar(value="" if prob is None else str(prob))
        ttk.Entry(frame, textvariable=self.prob_var, width=20).pack(
            anchor=tk.W, pady=(0, 12),
        )

        ttk.Label(frame, text="Grund (optional):",
                  font=("TkDefaultFont", 10, "bold")).pack(anchor=tk.W)
        self.reason_var = tk.StringVar()
        ttk.Entry(frame, textvariable=self.reason_var, width=60).pack(
            fill=tk.X, pady=(0, 12),
        )

        btn_frame = ttk.Frame(frame)
        btn_frame.pack(fill=tk.X, pady=(12, 0))
        ttk.Button(btn_frame, text="Abbrechen",
                   command=self._cancel).pack(side=tk.RIGHT)
        ttk.Button(btn_frame, text="OK",
                   command=self._confirm).pack(side=tk.RIGHT, padx=(0, 8))

    def _confirm(self):
        lhs = self.lhs_var.get().strip()
        rhs_str = self.rhs_var.get().strip()
        if not lhs:
            messagebox.showwarning("Eingabe fehlt",
                                   "Linke Seite (Nonterminal) fehlt.",
                                   parent=self)
            return
        if not rhs_str:
            messagebox.showwarning("Eingabe fehlt",
                                   "Rechte Seite (Symbole) fehlt.",
                                   parent=self)
            return
        rhs = [s for s in rhs_str.split() if s]
        valid = set(self._nonterminals) | set(self._terminals) | {lhs}
        invalid = [s for s in rhs if s not in valid]
        if invalid:
            messagebox.showwarning(
                "Ungültige Symbole",
                f"Diese Symbole sind unbekannt: {invalid}\n\n"
                f"Verfügbar: {sorted(valid)[:30]}...",
                parent=self,
            )
            return
        prob_str = self.prob_var.get().strip()
        prob = None
        if prob_str:
            try:
                prob = float(prob_str)
            except ValueError:
                messagebox.showwarning("Ungültige Zahl",
                                       "Wahrscheinlichkeit muss eine Zahl sein.",
                                       parent=self)
                return
        self.result = {
            "lhs": lhs,
            "rhs": rhs,
            "prob": prob,
            "reason": self.reason_var.get().strip(),
        }
        self.destroy()

    def _cancel(self):
        self.result = None
        self.destroy()


class NewNonterminalDialog(tk.Toplevel):
    """Dialog: Neues Nonterminal mit Produktionen anlegen."""

    def __init__(self, parent, existing_names: list, terminals: list):
        super().__init__(parent)
        self.result: Optional[dict] = None
        self._existing = set(existing_names) | set(terminals)
        self._terminals = sorted(terminals)

        self.title("Neues Nonterminal")
        self.geometry("600x460")
        self.transient(parent)
        self.grab_set()

        frame = ttk.Frame(self, padding=16)
        frame.pack(fill=tk.BOTH, expand=True)

        ttk.Label(frame, text="Name (nur ASCII-Buchstaben, Ziffern, _):",
                  font=("TkDefaultFont", 10, "bold")).pack(anchor=tk.W)
        self.name_var = tk.StringVar()
        ttk.Entry(frame, textvariable=self.name_var, width=40).pack(
            anchor=tk.W, pady=(0, 12),
        )

        ttk.Label(frame, text="Produktionen (eine pro Zeile, Format 'RHS' oder 'RHS | prob'):",
                  font=("TkDefaultFont", 10, "bold")).pack(anchor=tk.W)
        self.prods_text = tk.Text(frame, height=10, width=60,
                                   font=("Courier", 10))
        self.prods_text.pack(fill=tk.BOTH, expand=True, pady=(0, 12))
        self.prods_text.insert("1.0", "KBBd VBBd\n")

        ttk.Label(frame,
                  text="Beispiel: 'KBBd VBBd' oder 'KBBd VBBd | 0.6'. "
                       "Mehrere Zeilen = mehrere Produktionen.",
                  foreground="gray", wraplength=520).pack(anchor=tk.W, pady=(0, 12))

        ttk.Label(frame, text="Grund (optional):",
                  font=("TkDefaultFont", 10, "bold")).pack(anchor=tk.W)
        self.reason_var = tk.StringVar()
        ttk.Entry(frame, textvariable=self.reason_var, width=60).pack(
            fill=tk.X, pady=(0, 12),
        )

        btn_frame = ttk.Frame(frame)
        btn_frame.pack(fill=tk.X, pady=(12, 0))
        ttk.Button(btn_frame, text="Abbrechen",
                   command=self._cancel).pack(side=tk.RIGHT)
        ttk.Button(btn_frame, text="OK",
                   command=self._confirm).pack(side=tk.RIGHT, padx=(0, 8))

    def _confirm(self):
        name = self.name_var.get().strip()
        if not name:
            messagebox.showwarning("Eingabe fehlt", "Name fehlt.", parent=self)
            return
        if not all(c.isascii() and (c.isalnum() or c == "_") for c in name):
            messagebox.showwarning("Ungültiger Name",
                                   "Nur ASCII-Buchstaben, Ziffern, _",
                                   parent=self)
            return
        if name in self._existing:
            messagebox.showwarning("Kollision",
                                   f"'{name}' existiert bereits.",
                                   parent=self)
            return
        raw = self.prods_text.get("1.0", tk.END).strip()
        lines = [l.strip() for l in raw.split("\n") if l.strip()]
        if not lines:
            messagebox.showwarning("Keine Produktionen",
                                   "Mindestens eine Produktion nötig.",
                                   parent=self)
            return
        productions = []
        for line in lines:
            parts = line.split("|")
            rhs = parts[0].strip().split()
            if not rhs:
                messagebox.showwarning("Leere RHS",
                                       f"Zeile leer: {line!r}",
                                       parent=self)
                return
            if len(parts) >= 2:
                try:
                    prob = float(parts[1].strip())
                except ValueError:
                    messagebox.showwarning("Ungültige Zahl",
                                           f"Keine Zahl: {parts[1]!r}",
                                           parent=self)
                    return
            else:
                prob = None
            productions.append([rhs, prob])

        self.result = {
            "name": name,
            "productions": productions,
            "reason": self.reason_var.get().strip(),
        }
        self.destroy()

    def _cancel(self):
        self.result = None
        self.destroy()


class ProductionRulesTab:
    def __init__(self, notebook, main_window):
        self.notebook = notebook
        self.main = main_window
        self.frame = ttk.Frame(notebook)
        self._build_ui()

    def _build_ui(self):
        top = ttk.Frame(self.frame, padding=(6, 4))
        top.pack(side=tk.TOP, fill=tk.X)

        ttk.Button(top, text="Neu laden",
                   command=self._refresh).pack(side=tk.LEFT, padx=2)
        ttk.Button(top, text="Neue Regel",
                   command=self._on_add_rule).pack(side=tk.LEFT, padx=2)
        ttk.Button(top, text="Bearbeiten",
                   command=self._on_edit_rule).pack(side=tk.LEFT, padx=2)
        ttk.Button(top, text="Löschen",
                   command=self._on_delete_rule).pack(side=tk.LEFT, padx=2)
        ttk.Button(top, text="Neues Nonterminal",
                   command=self._on_add_nt).pack(side=tk.LEFT, padx=2)
        ttk.Button(top, text="Nonterminal löschen",
                   command=self._on_remove_nt).pack(side=tk.LEFT, padx=2)
        ttk.Button(top, text="Startsymbol ändern",
                   command=self._on_set_start).pack(side=tk.LEFT, padx=2)
        ttk.Button(top, text="Konsistenz prüfen",
                   command=self._on_validate).pack(side=tk.LEFT, padx=2)
        ttk.Button(top, text="Undo",
                   command=self._on_undo).pack(side=tk.LEFT, padx=(16, 2))

        self.status_var = tk.StringVar(value="")
        ttk.Label(top, textvariable=self.status_var,
                  foreground="darkblue").pack(side=tk.LEFT, padx=(16, 0))

        # Regel-Tabelle
        tree_frame = ttk.Frame(self.frame)
        tree_frame.pack(fill=tk.BOTH, expand=True, padx=6, pady=(0, 6))

        columns = ("lhs", "rhs", "prob")
        self.tree = ttk.Treeview(tree_frame, columns=columns, show="headings",
                                  selectmode="browse")
        self.tree.heading("lhs", text="Linke Seite (Nonterminal)")
        self.tree.heading("rhs", text="Rechte Seite")
        self.tree.heading("prob", text="Wahrscheinlichkeit")
        self.tree.column("lhs", width=200)
        self.tree.column("rhs", width=400)
        self.tree.column("prob", width=120, anchor=tk.CENTER)
        self.tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scroll = ttk.Scrollbar(tree_frame, command=self.tree.yview)
        scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.tree.configure(yscrollcommand=scroll.set)
        self.tree.bind("<Double-1>", lambda e: self._on_edit_rule())

        self._refresh()

    # ------------------------------------------------------------------
    # Anzeige
    # ------------------------------------------------------------------

    def _refresh(self):
        self.tree.delete(*self.tree.get_children())
        if not self.main.wrapper.is_trained():
            self.status_var.set("Keine trainierte Grammatik. Erst 'Modelle trainieren'.")
            return
        g = self.main.wrapper.grammar
        for lhs in sorted(g.rules.keys()):
            prods = g.rules[lhs]
            for i, (seq, prob) in enumerate(prods):
                self.tree.insert("", tk.END, values=(
                    lhs,
                    " ".join(seq),
                    f"{prob:.3f}",
                ))
        self.status_var.set(
            f"{len(g.rules)} Nonterminale, "
            f"{sum(len(p) for p in g.rules.values())} Produktionen"
        )

    def on_project_changed(self):
        self._refresh()

    def on_training_done(self):
        self._refresh()

    # ------------------------------------------------------------------
    # Auswahl
    # ------------------------------------------------------------------

    def _selected(self) -> Optional[dict]:
        sel = self.tree.selection()
        if not sel:
            return None
        values = self.tree.item(sel[0], "values")
        if not values or len(values) < 3:
            return None
        return {
            "lhs": values[0],
            "rhs": values[1].split(),
            "prob": values[2],
        }

    # ------------------------------------------------------------------
    # Aktionen
    # ------------------------------------------------------------------

    def _on_add_rule(self):
        if not self.main.wrapper.is_trained():
            messagebox.showinfo("Kein Training",
                                "Erst 'Modelle trainieren'.",
                                parent=self.main.root)
            return
        g = self.main.wrapper.grammar
        dlg = ProductionRuleDialog(
            self.main.root, "add",
            nonterminals=list(g.nonterminals),
            terminals=list(g.terminals),
        )
        self.main.root.wait_window(dlg)
        if dlg.result is None:
            return
        from arsxai_grammar_editor import make_operation
        op = make_operation(
            "add_production",
            lhs=dlg.result["lhs"],
            rhs=dlg.result["rhs"],
            prob=dlg.result["prob"],
            reason=dlg.result["reason"],
        )
        self._apply_and_record(op)

    def _on_edit_rule(self):
        sel = self._selected()
        if sel is None:
            messagebox.showinfo("Auswahl fehlt",
                                "Bitte zuerst eine Regel auswählen.",
                                parent=self.main.root)
            return
        g = self.main.wrapper.grammar
        dlg = ProductionRuleDialog(
            self.main.root, "edit",
            lhs=sel["lhs"], rhs=" ".join(sel["rhs"]),
            prob=float(sel["prob"]),
            nonterminals=list(g.nonterminals),
            terminals=list(g.terminals),
        )
        self.main.root.wait_window(dlg)
        if dlg.result is None:
            return
        from arsxai_grammar_editor import make_operation
        op = make_operation(
            "modify_production",
            lhs=dlg.result["lhs"],
            old_rhs=sel["rhs"],
            new_rhs=dlg.result["rhs"],
            prob=dlg.result["prob"],
            reason=dlg.result["reason"],
        )
        self._apply_and_record(op)

    def _on_delete_rule(self):
        sel = self._selected()
        if sel is None:
            messagebox.showinfo("Auswahl fehlt",
                                "Bitte zuerst eine Regel auswählen.",
                                parent=self.main.root)
            return
        if not messagebox.askyesno(
            "Regel löschen?",
            f"Regel:\n{sel['lhs']} → {' '.join(sel['rhs'])}\n\nLöschen?",
            parent=self.main.root,
        ):
            return
        from arsxai_grammar_editor import make_operation
        op = make_operation(
            "remove_production",
            lhs=sel["lhs"],
            rhs=sel["rhs"],
            reason="",
        )
        self._apply_and_record(op)

    def _on_add_nt(self):
        if not self.main.wrapper.is_trained():
            messagebox.showinfo("Kein Training",
                                "Erst 'Modelle trainieren'.",
                                parent=self.main.root)
            return
        g = self.main.wrapper.grammar
        dlg = NewNonterminalDialog(
            self.main.root,
            existing_names=list(g.nonterminals),
            terminals=list(g.terminals),
        )
        self.main.root.wait_window(dlg)
        if dlg.result is None:
            return
        from arsxai_grammar_editor import make_operation
        op = make_operation(
            "add_nonterminal",
            name=dlg.result["name"],
            productions=dlg.result["productions"],
            reason=dlg.result["reason"],
        )
        self._apply_and_record(op)

    def _on_remove_nt(self):
        sel = self._selected()
        if sel is None:
            messagebox.showinfo("Auswahl fehlt",
                                "Bitte zuerst eine Regel auswählen "
                                "(das Nonterminal wird aus der LHS gelesen).",
                                parent=self.main.root)
            return
        lhs = sel["lhs"]
        g = self.main.wrapper.grammar
        # Referenzen prüfen
        refs = []
        for nt, prods in g.rules.items():
            if nt == lhs:
                continue
            for seq, _ in prods:
                if lhs in seq:
                    refs.append(f"{nt} → {' '.join(seq)}")
        msg = f"Nonterminal '{lhs}' löschen?"
        if refs:
            msg += f"\n\nAchtung: wird noch in {len(refs)} Produktion(en) referenziert:\n"
            msg += "\n".join(f"  {r}" for r in refs[:10])
            if len(refs) > 10:
                msg += f"\n  ... und {len(refs) - 10} weitere"
            msg += "\n\nFortfahren macht die Grammatik inkonsistent."
            if not messagebox.askyesno("Nonterminal löschen (force)",
                                       msg, parent=self.main.root):
                return
        else:
            if not messagebox.askyesno("Nonterminal löschen", msg,
                                       parent=self.main.root):
                return
        from arsxai_grammar_editor import make_operation
        op = make_operation(
            "remove_nonterminal",
            name=lhs,
            force=bool(refs),
            reason="",
        )
        self._apply_and_record(op)

    def _on_set_start(self):
        if not self.main.wrapper.is_trained():
            messagebox.showinfo("Kein Training",
                                "Erst 'Modelle trainieren'.",
                                parent=self.main.root)
            return
        g = self.main.wrapper.grammar
        from tkinter.simpledialog import askstring
        name = askstring(
            "Startsymbol ändern",
            f"Aktuelles Startsymbol: {g.start_symbol}\n\n"
            f"Neues Startsymbol (eines der Nonterminale):",
            initialvalue=g.start_symbol or "",
            parent=self.main.root,
        )
        if not name:
            return
        name = name.strip()
        if name not in g.rules:
            messagebox.showwarning("Ungültig",
                                   f"'{name}' ist kein Nonterminal.",
                                   parent=self.main.root)
            return
        from arsxai_grammar_editor import make_operation
        op = make_operation("set_start_symbol", name=name, reason="")
        self._apply_and_record(op)

    def _on_validate(self):
        if not self.main.wrapper.is_trained():
            messagebox.showinfo("Kein Training",
                                "Erst 'Modelle trainieren'.",
                                parent=self.main.root)
            return
        try:
            issues = self.main.wrapper.validate_grammar()
        except Exception as e:
            show_error_from_exception(self.main.root, e)
            return
        lines = []
        lines.append(f"Zusammenfassung: {issues['summary']}")
        lines.append("")
        if issues["unreachable_nonterminals"]:
            lines.append("Unerreichbare Nonterminale (vom Startsymbol nicht erreichbar):")
            for nt in issues["unreachable_nonterminals"]:
                lines.append(f"  • {nt}")
            lines.append("")
        if issues["non_productive_nonterminals"]:
            lines.append("Nicht produktive Nonterminale (können nicht zu Terminalen expandieren):")
            for nt in issues["non_productive_nonterminals"]:
                lines.append(f"  • {nt}")
            lines.append("")
        if issues["unused_terminals"]:
            lines.append("Ungenutzte Terminale (in keiner Produktion):")
            for t in issues["unused_terminals"]:
                lines.append(f"  • {t}")
            lines.append("")
        if issues["duplicate_productions"]:
            lines.append("Doppelte Produktionen:")
            for d in issues["duplicate_productions"]:
                lines.append(f"  • {d['lhs']} → {' '.join(d['rhs'])} (×{d['count']})")
            lines.append("")
        if issues["left_recursion"]:
            lines.append("Linksrekursion (NT → NT α):")
            for r in issues["left_recursion"]:
                lines.append(f"  • {r['lhs']} → {' '.join(r['rhs'])}")
            lines.append("")
        if issues["right_recursion"]:
            lines.append("Rechtsrekursion (NT → α NT):")
            for r in issues["right_recursion"]:
                lines.append(f"  • {r['lhs']} → {' '.join(r['rhs'])}")
            lines.append("")
        if issues["circular_productions"]:
            lines.append("Zyklen (NT →+ NT):")
            for c in issues["circular_productions"]:
                lines.append(f"  • {c['nonterminal']}")
            lines.append("")

        if len(lines) == 2:
            lines.append("(keine Probleme gefunden)")
        messagebox.showinfo("Konsistenzprüfung", "\n".join(lines),
                            parent=self.main.root)

    def _on_undo(self):
        if not self.main.project or not self.main.project.grammar_operations:
            messagebox.showinfo("Kein Undo",
                                "Keine Operationen vorhanden.",
                                parent=self.main.root)
            return
        target = len(self.main.project.grammar_operations) - 1
        self._rollback_to(target)

    # ------------------------------------------------------------------
    # Anwenden + Rollback
    # ------------------------------------------------------------------

    def _apply_and_record(self, op: Dict):
        """Wendet eine Operation an und speichert sie im Projekt."""
        try:
            result = self.main.wrapper.apply_grammar_operations([op])
        except Exception as e:
            show_error_from_exception(self.main.root, e)
            return

        if result["skipped"]:
            skip = result["skipped"][0]
            messagebox.showwarning(
                "Operation nicht anwendbar",
                f"Grund: {skip.get('reason', 'unbekannt')}\n\n"
                f"Operation: {op}",
                parent=self.main.root,
            )
            return

        self.main.project.record_grammar_operation(op)
        self.main.project.save()
        self._refresh()
        self.main._notify_training_done()
        self.main.set_status(
            f"Operation angewandt: {op.get('op')} "
            f"(insgesamt {len(self.main.project.grammar_operations)} Op.)"
        )

    def _rollback_to(self, target_index: int):
        """Rollback auf Index target_index (exklusiv)."""
        chains = [list(c) for c in self.main.project.chains.values()]
        if not chains:
            show_error_dialog(
                self.main.root,
                "Keine Ketten vorhanden.",
                "Rollback braucht Ketten zur Re-Induktion.",
                "Erst LRM-Analyse durchführen.",
            )
            return
        try:
            result = self.main.wrapper.rollback_grammar(
                chains, self.main.project.grammar_operations, target_index
            )
        except Exception as e:
            show_error_from_exception(self.main.root, e)
            return

        self.main.project.rollback_grammar_operations(target_index)
        self.main.project.save()
        self._refresh()
        self.main._notify_training_done()
        self.main.set_status(
            f"Rollback auf {target_index} Operation(en). "
            f"{result['n_applied']} angewandt, {result['n_skipped']} übersprungen."
        )
        if result["n_skipped"]:
            messagebox.showwarning(
                "Einige Operationen übersprungen",
                f"{result['n_skipped']} Operation(en) konnten nicht angewandt "
                f"werden:\n" +
                "\n".join(
                    f"  [{s['index']}] {s['op']}: {s['reason']}"
                    for s in result["skipped"][:10]
                ),
                parent=self.main.root,
            )