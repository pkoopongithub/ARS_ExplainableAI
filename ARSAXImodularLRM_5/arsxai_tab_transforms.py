#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Tab 13: Grammatik-Transformationen (Stufe 5).

6 Transformationen mit je eigenem Parameter-Formular:
1. merge_nonterminals     – zwei NT verschmelzen
2. split_nonterminal      – ein NT aufteilen
3. abstract_terminals     – Terminalsequenz abstrahieren
4. generalize             – Sequenzmuster abstrahieren
5. reduce                 – nicht-erreichbare/nicht-produktive NT entfernen
6. analyze_recursion      – Rekursionen analysieren (keine Änderung)

Vorschau-Prinzip: "Vorschau" zeigt Diff auf Kopie; "Anwenden" wendet auf
echte Grammatik an und speichert als Operation.
"""

import tkinter as tk
from tkinter import ttk, messagebox
from typing import Any, Dict, List, Optional

from arsxai_grammar_transforms import (
    preview_transform, apply_transform, format_diff,
)
from arsxai_grammar_editor import make_operation
from arsxai_dialogs import show_error_dialog, show_error_from_exception


# ============================================================================
# HILFSFUNKTIONEN FÜR PARSE VON TEXT-EINGABEN
# ============================================================================

def _parse_symbol_list(text: str) -> List[str]:
    """Teilt Text an Kommas/Leerzeichen in Symbole."""
    if not text or not text.strip():
        return []
    parts = text.replace("→", " ").replace("->", " ").replace(",", " ").split()
    return [p.strip() for p in parts if p.strip()]


def _parse_rhs_lines(text: str) -> List[List[str]]:
    """
    Parst Text in eine Liste von RHS (jede Zeile = eine RHS).
    """
    rhs_list: List[List[str]] = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        rhs_list.append(_parse_symbol_list(line))
    return rhs_list


# ============================================================================
# TRANSFORMATIONEN-TAB
# ============================================================================

class TransformsTab:
    def __init__(self, notebook, main_window):
        self.notebook = notebook
        self.main = main_window
        self.frame = ttk.Frame(notebook)

        self._current_transform: Optional[str] = None
        self._param_vars: Dict[str, tk.Variable] = {}
        self._param_widgets: List[tk.Widget] = []
        self._last_preview: Optional[Dict[str, Any]] = None
        self._last_op: Optional[Dict[str, Any]] = None

        self._build_ui()

    # ------------------------------------------------------------------
    # UI
    # ------------------------------------------------------------------

    def _build_ui(self):
        top = ttk.Frame(self.frame, padding=(6, 4))
        top.pack(side=tk.TOP, fill=tk.X)

        ttk.Label(top, text="Transformation:").pack(side=tk.LEFT)
        self.transform_var = tk.StringVar()
        self.transform_combo = ttk.Combobox(
            top, textvariable=self.transform_var, state="readonly", width=32,
            values=[
                "1. Nonterminale zusammenführen",
                "2. Nonterminal aufteilen",
                "3. Terminale abstrahieren",
                "4. Sequenz generalisieren",
                "5. Grammatik reduzieren",
                "6. Rekursionen analysieren",
            ],
        )
        self.transform_combo.pack(side=tk.LEFT, padx=(4, 8))
        self.transform_combo.bind("<<ComboboxSelected>>",
                                   self._on_transform_selected)

        ttk.Button(top, text="Vorschau",
                   command=self._on_preview).pack(side=tk.LEFT, padx=2)
        self.btn_apply = ttk.Button(top, text="Anwenden",
                                     command=self._on_apply, state=tk.DISABLED)
        self.btn_apply.pack(side=tk.LEFT, padx=2)

        self.info_var = tk.StringVar(value="")
        ttk.Label(top, textvariable=self.info_var,
                  foreground="darkblue").pack(side=tk.LEFT, padx=(16, 0))

        # Parameter-Bereich (dynamisch)
        self.params_frame = ttk.LabelFrame(self.frame,
                                            text="Parameter",
                                            padding=(8, 8))
        self.params_frame.pack(fill=tk.X, padx=6, pady=(0, 4))

        # Ausgabebereich
        text_frame = ttk.LabelFrame(self.frame, text="Vorschau / Analyse",
                                     padding=(4, 4))
        text_frame.pack(fill=tk.BOTH, expand=True, padx=6, pady=(0, 6))

        self.output = tk.Text(text_frame, wrap=tk.WORD, font=("Courier", 10),
                               state=tk.DISABLED)
        self.output.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scroll = ttk.Scrollbar(text_frame, command=self.output.yview)
        scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.output.configure(yscrollcommand=scroll.set)

        # Standardauswahl
        self.transform_combo.current(0)
        self._on_transform_selected()

    # ------------------------------------------------------------------
    # Auswahl-Wechsel
    # ------------------------------------------------------------------

    def _on_transform_selected(self, event=None):
        idx = self.transform_combo.current()
        names = [
            "merge_nonterminals",
            "split_nonterminal",
            "abstract_terminals",
            "generalize",
            "reduce",
            "analyze_recursion",
        ]
        self._current_transform = names[idx] if 0 <= idx < len(names) else None

        # Parameter-Bereich leeren
        for w in list(self.params_frame.winfo_children()):
            w.destroy()
        self._param_vars = {}
        self._param_widgets = []

        # Letzte Vorschau verwerfen
        self._last_preview = None
        self._last_op = None
        self.btn_apply.configure(state=tk.DISABLED)
        self._set_output("")

        if self._current_transform is None:
            return

        if not self.main.wrapper.is_trained():
            self._set_output(
                "Keine trainierte Grammatik. Erst 'Modelle trainieren'."
            )
            return

        # Parameter-Formular je Transformation
        getattr(self, f"_build_params_{self._current_transform}")()

    # ------------------------------------------------------------------
    # Parameter-Formulare
    # ------------------------------------------------------------------

    def _get_nt_list(self) -> List[str]:
        if not self.main.wrapper.is_trained():
            return []
        return sorted(self.main.wrapper.grammar.nonterminals)

    def _add_entry(self, label: str, key: str, width: int = 40,
                   default: str = "") -> tk.StringVar:
        row = ttk.Frame(self.params_frame)
        row.pack(fill=tk.X, pady=3)
        ttk.Label(row, text=label, width=22).pack(side=tk.LEFT)
        var = tk.StringVar(value=default)
        e = ttk.Entry(row, textvariable=var, width=width)
        e.pack(side=tk.LEFT, fill=tk.X, expand=True)
        self._param_vars[key] = var
        self._param_widgets.append(e)
        return var

    def _add_combobox(self, label: str, key: str, values: List[str],
                       width: int = 40) -> tk.StringVar:
        row = ttk.Frame(self.params_frame)
        row.pack(fill=tk.X, pady=3)
        ttk.Label(row, text=label, width=22).pack(side=tk.LEFT)
        var = tk.StringVar()
        cb = ttk.Combobox(row, textvariable=var, values=values,
                           state="readonly", width=width)
        cb.pack(side=tk.LEFT, fill=tk.X, expand=True)
        self._param_vars[key] = var
        self._param_widgets.append(cb)
        return var

    def _add_text(self, label: str, key: str, height: int = 4) -> tk.Text:
        row = ttk.Frame(self.params_frame)
        row.pack(fill=tk.X, pady=3)
        ttk.Label(row, text=label, width=22, anchor=tk.N).pack(side=tk.LEFT, anchor=tk.N)
        t = tk.Text(row, height=height, width=60, font=("Courier", 10))
        t.pack(side=tk.LEFT, fill=tk.X, expand=True)
        self._param_widgets.append(t)
        return t

    def _add_hint(self, text: str):
        row = ttk.Frame(self.params_frame)
        row.pack(fill=tk.X, pady=(2, 4))
        ttk.Label(row, text=text, foreground="gray",
                  wraplength=600, font=("TkDefaultFont", 9)).pack(anchor=tk.W)

    # --- 1. merge_nonterminals ---

    def _build_params_merge_nonterminals(self):
        nts = self._get_nt_list()
        self._add_combobox("Ziel-NT (bleibt):", "nt_a", nts)
        self._add_combobox("Quell-NT (verschwindet):", "nt_b", nts)
        self._add_entry("Neuer Name (optional):", "new_name",
                         default="")
        self._add_entry("Grund (optional):", "reason")
        self._add_hint(
            "Aktion: Produktionen von nt_b werden an nt_a angehängt "
            "(ohne Duplikate). Alle Referenzen auf nt_b in RHS werden zu "
            "nt_a. nt_b verschwindet. Optional: nt_a in new_name umbenennen."
        )

    # --- 2. split_nonterminal ---

    def _build_params_split_nonterminal(self):
        nts = self._get_nt_list()
        self._add_combobox("NT, das aufgeteilt wird:", "nt", nts)
        self._add_entry("Neuer NT-Name:", "new_name")
        self._add_text("RHS, die zum neuen NT wandern (eine pro Zeile):",
                       "rhs_lines", height=5)
        self._add_entry("Grund (optional):", "reason")
        self._add_hint(
            "Aktion: Ein neues NT (new_name) erhält die angegebenen RHS. "
            "Diese RHS werden aus dem Original-NT entfernt. "
            "Mindestens eine RHS muss im Original-NT verbleiben."
        )

    # --- 3. abstract_terminals ---

    def _build_params_abstract_terminals(self):
        self._add_entry("Terminalsequenz (kommagetrennt):", "terminals")
        self._add_entry("Neuer NT-Name:", "new_name")
        self._add_entry("Wahrscheinlichkeit (optional):", "prob",
                         default="1.0")
        self._add_entry("Grund (optional):", "reason")
        self._add_hint(
            "Aktion: Neue NT mit genau einer Produktion [Terminalsequenz]. "
            "In ALLEN RHS werden Vorkommen der Sequenz durch new_name ersetzt."
        )

    # --- 4. generalize ---

    def _build_params_generalize(self):
        self._add_entry("Sequenz (Terminale/NT, kommagetrennt):", "sequence")
        self._add_entry("Neuer NT-Name:", "new_name")
        self._add_entry("Wahrscheinlichkeit (optional):", "prob",
                         default="1.0")
        self._add_entry("Grund (optional):", "reason")
        self._add_hint(
            "Aktion: Neue NT mit Produktion [Sequenz]. "
            "In ALLEN RHS werden Vorkommen der Sequenz durch new_name ersetzt."
        )

    # --- 5. reduce ---

    def _build_params_reduce(self):
        self._add_combobox("Was entfernen:", "mode", [
            "unreachable", "non_productive", "both"
        ])
        self._add_entry("Grund (optional):", "reason")
        self._add_hint(
            "Aktion: 'unreachable' = NT, die vom Startsymbol nicht erreichbar "
            "sind. 'non_productive' = NT, die nicht zu Terminalen expandieren "
            "können. 'both' = beide entfernen."
        )

    # --- 6. analyze_recursion ---

    def _build_params_analyze_recursion(self):
        self._add_hint(
            "Aktion: Nur Analyse. Zeigt direkte und indirekte Rekursionen. "
            "Die Grammatik wird NICHT geändert."
        )

    # ------------------------------------------------------------------
    # Op-Aufbau
    # ------------------------------------------------------------------

    def _build_op(self) -> Optional[Dict[str, Any]]:
        if not self._current_transform:
            return None
        if not self.main.wrapper.is_trained():
            return None

        t = self._current_transform
        reason = (self._param_vars.get("reason").get().strip()
                  if "reason" in self._param_vars else "")

        if t == "merge_nonterminals":
            nt_a = self._param_vars["nt_a"].get().strip()
            nt_b = self._param_vars["nt_b"].get().strip()
            new_name = self._param_vars["new_name"].get().strip()
            if not nt_a or not nt_b:
                messagebox.showwarning("Eingabe fehlt",
                                       "Bitte Ziel-NT und Quell-NT wählen.",
                                       parent=self.main.root)
                return None
            op = make_operation(
                "transform_merge_nonterminals",
                nt_a=nt_a, nt_b=nt_b, new_name=new_name, reason=reason,
            )
            return op

        if t == "split_nonterminal":
            nt = self._param_vars["nt"].get().strip()
            new_name = self._param_vars["new_name"].get().strip()
            rhs_lines = self._param_vars["rhs_lines"].get("1.0", tk.END)
            if not nt or not new_name:
                messagebox.showwarning("Eingabe fehlt",
                                       "Bitte NT und neuen Namen angeben.",
                                       parent=self.main.root)
                return None
            rhs_list = _parse_rhs_lines(rhs_lines)
            if not rhs_list:
                messagebox.showwarning("Eingabe fehlt",
                                       "Bitte mindestens eine RHS angeben.",
                                       parent=self.main.root)
                return None
            op = make_operation(
                "transform_split_nonterminal",
                nt=nt,
                new_names=[new_name],
                partitions=[rhs_list],
                reason=reason,
            )
            return op

        if t == "abstract_terminals":
            terminals_text = self._param_vars["terminals"].get().strip()
            new_name = self._param_vars["new_name"].get().strip()
            prob_str = self._param_vars["prob"].get().strip() or "1.0"
            if not terminals_text or not new_name:
                messagebox.showwarning("Eingabe fehlt",
                                       "Bitte Terminale und neuen Namen angeben.",
                                       parent=self.main.root)
                return None
            terminals = _parse_symbol_list(terminals_text)
            try:
                prob = float(prob_str)
            except ValueError:
                messagebox.showwarning("Ungültige Zahl",
                                       f"Wahrscheinlichkeit ist keine Zahl: {prob_str}",
                                       parent=self.main.root)
                return None
            op = make_operation(
                "transform_abstract_terminals",
                terminals=terminals, new_name=new_name, prob=prob,
                reason=reason,
            )
            return op

        if t == "generalize":
            seq_text = self._param_vars["sequence"].get().strip()
            new_name = self._param_vars["new_name"].get().strip()
            prob_str = self._param_vars["prob"].get().strip() or "1.0"
            if not seq_text or not new_name:
                messagebox.showwarning("Eingabe fehlt",
                                       "Bitte Sequenz und neuen Namen angeben.",
                                       parent=self.main.root)
                return None
            sequence = _parse_symbol_list(seq_text)
            try:
                prob = float(prob_str)
            except ValueError:
                messagebox.showwarning("Ungültige Zahl",
                                       f"Wahrscheinlichkeit ist keine Zahl: {prob_str}",
                                       parent=self.main.root)
                return None
            op = make_operation(
                "transform_generalize",
                sequence=sequence, new_name=new_name, prob=prob,
                reason=reason,
            )
            return op

        if t == "reduce":
            mode = self._param_vars["mode"].get().strip()
            if not mode:
                messagebox.showwarning("Eingabe fehlt",
                                       "Bitte Modus wählen.",
                                       parent=self.main.root)
                return None
            op = make_operation("transform_reduce", mode=mode, reason=reason)
            return op

        if t == "analyze_recursion":
            return make_operation("transform_analyze_recursion", reason=reason)

        return None

    # ------------------------------------------------------------------
    # Aktionen
    # ------------------------------------------------------------------

    def _on_preview(self):
        if not self.main.wrapper.is_trained():
            self._set_output("Keine trainierte Grammatik. Erst 'Modelle trainieren'.")
            return
        op = self._build_op()
        if op is None:
            return

        try:
            result = preview_transform(self.main.wrapper.grammar, op)
        except Exception as e:
            show_error_from_exception(self.main.root, e)
            return

        self._last_preview = result
        self._last_op = op

        if not result.get("ok"):
            self._set_output(f"Fehler in Vorschau:\n{result.get('error', '')}")
            self.btn_apply.configure(state=tk.DISABLED)
            return

        self.btn_apply.configure(state=tk.NORMAL)

        if op["op"] == "transform_analyze_recursion":
            a = result["analysis"]
            lines = [a.get("summary", ""), ""]
            if a["direct"]:
                lines.append(f"Direkte Rekursionen ({len(a['direct'])}):")
                for r in a["direct"]:
                    lines.append(f"  {r['lhs']} → {' '.join(r['rhs'])}")
                lines.append("")
            if a["indirect"]:
                lines.append(f"Indirekte Rekursionen ({len(a['indirect'])}):")
                for c in a["indirect"]:
                    lines.append(f"  {' → '.join(c['cycle'])}")
                lines.append("")
            if not a["direct"] and not a["indirect"]:
                lines.append("(keine Rekursionen gefunden)")
            self._set_output("\n".join(lines))
            return

        diff = result["diff"]
        self._set_output(format_diff(diff))

    def _on_apply(self):
        if not self._last_op:
            messagebox.showinfo("Keine Vorschau",
                                "Bitte erst 'Vorschau' ausführen.",
                                parent=self.main.root)
            return
        if self._last_op["op"] == "transform_analyze_recursion":
            messagebox.showinfo("Keine Änderung",
                                "Die Rekursions-Analyse ändert nichts an "
                                "der Grammatik. Es gibt nichts anzuwenden.",
                                parent=self.main.root)
            return

        try:
            result = apply_transform(self.main.wrapper.grammar, self._last_op)
        except Exception as e:
            show_error_from_exception(self.main.root, e)
            return

        if not result.get("ok"):
            show_error_dialog(
                self.main.root,
                "Transformation fehlgeschlagen.",
                result.get("reason", "unbekannt"),
                "Prüfen Sie die Parameter.",
            )
            return

        # Operation im Projekt speichern
        self.main.project.record_grammar_operation(self._last_op)
        self.main.project.save()

        # UI aktualisieren
        self.main._notify_training_done()
        self._set_output("Transformation angewandt. Siehe Registerkarte 3 (Grammatik).")

        self._last_preview = None
        self._last_op = None
        self.btn_apply.configure(state=tk.DISABLED)

        self.main.set_status(
            f"Transformation angewandt: {self._last_op['op'] if self._last_op else ''}"
        )

    # ------------------------------------------------------------------
    # Ausgabe
    # ------------------------------------------------------------------

    def _set_output(self, text: str):
        self.output.configure(state=tk.NORMAL)
        self.output.delete("1.0", tk.END)
        self.output.insert("1.0", text)
        self.output.configure(state=tk.DISABLED)

    # ------------------------------------------------------------------
    # Benachrichtigungen
    # ------------------------------------------------------------------

    def on_project_changed(self):
        self._last_preview = None
        self._last_op = None
        self.btn_apply.configure(state=tk.DISABLED)
        self._set_output("")
        self.info_var.set("")

    def on_training_done(self):
        if self._current_transform:
            self._on_transform_selected()