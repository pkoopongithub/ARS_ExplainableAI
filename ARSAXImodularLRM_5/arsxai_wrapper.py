#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Wrapper um die ARSXAI-Klassen für die GUI.

Neu in dieser Version:
- parse_with_tree(chain_str) – Wrapper um parse_with_tree aus parser
- restore_grammar_version(chains, version_operations) – Re-Induktion + Anwendung
"""

import threading
from typing import Any, Callable, Dict, List, Optional

from ARSXAI import (
    ARS20,
    ARSCRFModel,
    ARSHiddenMarkovModel,
    ARSPetriNet,
    GrammarInducer,
    MODULE_STATUS,
    MultiFormatExporter,
    NaturalLanguageExplainer,
)

ProgressCallback = Callable[[int, int, str], None]


class WrapperError(Exception):
    def __init__(self, what: str, why: str, what_to_do: str):
        super().__init__(f"{what} – {why}")
        self.what = what
        self.why = why
        self.what_to_do = what_to_do

    def full_message(self) -> str:
        return (
            f"Was ist passiert?\n{self.what}\n\n"
            f"Warum?\n{self.why}\n\n"
            f"Was kann ich tun?\n{self.what_to_do}"
        )


class WrapperCancelled(Exception):
    pass


class ARSXAIWrapper:
    def __init__(self):
        self.grammar: Optional[GrammarInducer] = None
        self.explainer: Optional[NaturalLanguageExplainer] = None
        self.ars20: Optional[ARS20] = None
        self.petri: Optional[ARSPetriNet] = None
        self.hmm: Optional[ARSHiddenMarkovModel] = None
        self.crf: Optional[ARSCRFModel] = None
        self._last_chains: List[List[str]] = []

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def train_all(self, chains: List[List[str]],
                  grammar_operations: Optional[List[Dict]] = None,
                  progress_callback: Optional[ProgressCallback] = None,
                  cancel_event: Optional[threading.Event] = None) -> Dict[str, Dict[str, Any]]:
        if not chains:
            raise WrapperError(
                what="Es liegen keine Ketten zum Trainieren vor.",
                why="Die ARSXAI-Modelle brauchen mindestens eine kodierte Kette.",
                what_to_do=(
                    "Führen Sie zuerst eine LRM-Analyse durch oder öffnen Sie "
                    "ein Beispielprojekt."
                ),
            )

        self._last_chains = [list(c) for c in chains]
        results: Dict[str, Dict[str, Any]] = {}
        steps = self._get_steps()
        total = len(steps)
        step_index = 0

        def tick(name: str):
            nonlocal step_index
            step_index += 1
            if progress_callback:
                progress_callback(step_index - 1, total, f"Trainiere {name}…")
            if cancel_event is not None and cancel_event.is_set():
                raise WrapperCancelled()

        # 1. GrammarInducer
        tick("GrammarInducer")
        try:
            self.grammar = GrammarInducer()
            self.grammar.train(chains)

            ops_applied = {"applied": [], "skipped": []}
            if grammar_operations:
                from arsxai_grammar_editor import apply_operations
                ops_applied = apply_operations(self.grammar, grammar_operations)

            self.explainer = NaturalLanguageExplainer(self.grammar)
            results["grammar"] = {
                "success": True,
                "error": None,
                "confidence": self.grammar.confidence,
                "n_nonterminals": len(self.grammar.nonterminals),
                "n_terminals": len(self.grammar.terminals),
                "start_symbol": self.grammar.start_symbol,
                "operations_applied": ops_applied,
            }
        except Exception as e:
            self.grammar = None
            self.explainer = None
            results["grammar"] = {"success": False, "error": str(e), "confidence": 0.0}

        # 2. ARS 2.0
        tick("ARS 2.0")
        try:
            self.ars20 = ARS20()
            self.ars20.train(chains)
            results["ars20"] = {"success": True, "error": None,
                                "confidence": self.ars20.confidence}
        except Exception as e:
            self.ars20 = None
            results["ars20"] = {"success": False, "error": str(e)}

        # 3. Petri (optional)
        if MODULE_STATUS.get("networkx"):
            tick("ARSPetriNet")
            try:
                self.petri = ARSPetriNet("gui_petri")
                self.petri.train(chains)
                results["petri"] = {
                    "success": True, "error": None,
                    "confidence": self.petri.confidence,
                    "n_places": len(self.petri.places),
                    "n_transitions": len(self.petri.transitions),
                    "n_arcs": len(self.petri.arcs),
                }
            except Exception as e:
                self.petri = None
                results["petri"] = {"success": False, "error": str(e)}
        else:
            results["petri"] = {"success": False,
                                "error": "Modul 'networkx' nicht installiert – "
                                         "Petri-Netz-Funktion deaktiviert."}

        # 4. HMM (optional)
        if MODULE_STATUS.get("hmmlearn"):
            tick("ARSHiddenMarkovModel")
            try:
                self.hmm = ARSHiddenMarkovModel(n_states=5)
                self.hmm.train(chains)
                results["hmm"] = {"success": True, "error": None,
                                  "confidence": self.hmm.confidence}
            except Exception as e:
                self.hmm = None
                results["hmm"] = {"success": False, "error": str(e)}
        else:
            results["hmm"] = {"success": False,
                              "error": "Modul 'hmmlearn' nicht installiert – "
                                       "HMM-Funktion deaktiviert."}

        # 5. CRF (optional)
        if MODULE_STATUS.get("crf"):
            tick("ARSCRFModel")
            try:
                self.crf = ARSCRFModel()
                self.crf.train(chains)
                results["crf"] = {"success": True, "error": None,
                                  "confidence": self.crf.confidence}
            except Exception as e:
                self.crf = None
                results["crf"] = {"success": False, "error": str(e)}
        else:
            results["crf"] = {"success": False,
                              "error": "Modul 'sklearn-crfsuite' nicht installiert – "
                                       "CRF-Funktion deaktiviert."}

        if progress_callback:
            progress_callback(total, total, "Training abgeschlossen")
        return results

    @staticmethod
    def _get_steps() -> List[str]:
        steps = ["GrammarInducer", "ARS 2.0"]
        if MODULE_STATUS.get("networkx"):
            steps.append("ARSPetriNet")
        if MODULE_STATUS.get("hmmlearn"):
            steps.append("ARSHiddenMarkovModel")
        if MODULE_STATUS.get("crf"):
            steps.append("ARSCRFModel")
        return steps

    # ------------------------------------------------------------------
    # Re-Induktion + Rollback + Version-Restore
    # ------------------------------------------------------------------

    def reinduce_grammar(self, chains: List[List[str]]) -> Dict[str, Any]:
        if not chains:
            raise WrapperError(
                what="Keine Ketten vorhanden.",
                why="Die Grammatik kann nur aus Ketten induziert werden.",
                what_to_do="Erst LRM-Analyse durchführen.",
            )
        self.grammar = GrammarInducer()
        self.grammar.train(chains)
        self.explainer = NaturalLanguageExplainer(self.grammar)
        self._last_chains = [list(c) for c in chains]
        return {
            "success": True,
            "confidence": self.grammar.confidence,
            "n_nonterminals": len(self.grammar.nonterminals),
            "n_terminals": len(self.grammar.terminals),
            "start_symbol": self.grammar.start_symbol,
        }

    def rollback_grammar(self, chains: List[List[str]],
                          operations: List[Dict],
                          target_index: int) -> Dict[str, Any]:
        self.reinduce_grammar(chains)
        ops_to_apply = operations[:target_index]
        if ops_to_apply:
            from arsxai_grammar_editor import apply_operations
            result = apply_operations(self.grammar, ops_to_apply)
        else:
            result = {"applied": [], "skipped": []}
        return {
            "success": True,
            "n_applied": len(result["applied"]),
            "n_skipped": len(result["skipped"]),
            "skipped": result["skipped"],
        }

    def restore_grammar_version(self, chains: List[List[str]],
                                 version_operations: List[Dict]) -> Dict[str, Any]:
        """
        Re-Induktion + wendet die Operations einer Version an.
        """
        self.reinduce_grammar(chains)
        if version_operations:
            from arsxai_grammar_editor import apply_operations
            result = apply_operations(self.grammar, version_operations)
        else:
            result = {"applied": [], "skipped": []}
        return {
            "success": True,
            "n_applied": len(result["applied"]),
            "n_skipped": len(result["skipped"]),
            "skipped": result["skipped"],
        }

    # ------------------------------------------------------------------
    # Operationen anwenden
    # ------------------------------------------------------------------

    def apply_grammar_operations(self, operations: List[Dict]) -> Dict[str, Any]:
        if not self.grammar or not self.grammar.trained:
            raise WrapperError(
                what="Keine trainierte Grammatik.",
                why="Operationen brauchen eine induzierte Grammatik.",
                what_to_do="Erst 'Modelle trainieren' ausführen.",
            )
        from arsxai_grammar_editor import apply_operations
        return apply_operations(self.grammar, operations)

    def rename_nonterminal(self, old: str, new: str) -> Dict[str, Any]:
        if not self.grammar or not self.grammar.trained:
            raise WrapperError(
                what="Keine trainierte Grammatik.",
                why="Nonterminale können nur in einer induzierten Grammatik "
                    "umbenannt werden.",
                what_to_do="Erst 'Modelle trainieren' ausführen.",
            )
        from arsxai_grammar_editor import (
            validate_new_name, op_rename_nonterminal, make_operation,
        )
        ok, msg = validate_new_name(new, self.grammar)
        if not ok:
            raise WrapperError(
                what=f"Ungültiger Name: {new!r}",
                why=msg,
                what_to_do="Nur ASCII-Buchstaben, Ziffern, Unterstriche verwenden.",
            )
        op = make_operation("rename_nonterminal", old=old, new=new, reason="")
        result = op_rename_nonterminal(self.grammar, op)
        if not result.get("ok"):
            raise WrapperError(
                what="Umbenennen fehlgeschlagen.",
                why=result.get("reason", "unbekannt"),
                what_to_do="Prüfen Sie, ob das alte Nonterminal existiert und "
                           "der neue Name frei ist.",
            )
        return result

    def validate_grammar(self) -> Dict[str, Any]:
        if not self.grammar or not self.grammar.trained:
            raise WrapperError(
                what="Keine trainierte Grammatik.",
                why="Validierung braucht eine induzierte Grammatik.",
                what_to_do="Erst 'Modelle trainieren' ausführen.",
            )
        from arsxai_grammar_editor import validate_grammar as _validate
        return _validate(self.grammar)

    # ------------------------------------------------------------------
    # Parsing mit Baum (Stufe 4)
    # ------------------------------------------------------------------

    def parse_with_tree(self, chain_str: str) -> Dict[str, Any]:
        """
        Parst eine Kette gegen self.grammar und liefert einen Ableitungsbaum.
        """
        if not self.grammar or not self.grammar.trained:
            raise WrapperError(
                what="Keine trainierte Grammatik.",
                why="Parsen braucht eine induzierte Grammatik.",
                what_to_do="Erst 'Modelle trainieren' ausführen.",
            )
        from arsxai_parser import parse_with_tree
        return parse_with_tree(self.grammar, chain_str)

    # ------------------------------------------------------------------
    # Grammatik / Muster
    # ------------------------------------------------------------------

    def get_grammar_string(self) -> str:
        if not self.grammar or not self.grammar.trained:
            return (
                "Noch keine Grammatik trainiert. Führen Sie zuerst "
                "'Modelle trainieren' aus."
            )
        return self.grammar.get_grammar_string()

    def get_pattern_summary(self) -> str:
        if not self.grammar or not self.grammar.compression_history:
            return "Keine Muster erkannt."
        return self.grammar.get_pattern_summary()

    def get_pattern_table(self) -> List[Dict[str, Any]]:
        if not self.grammar:
            return []
        chains = self._last_chains
        n_chains = len(chains) if chains else 1
        rows: List[Dict[str, Any]] = []
        for hist in self.grammar.compression_history:
            try:
                rationale = self.grammar.reflection.interpretation_log[
                    hist["iteration"]
                ]["rationale"]
            except (IndexError, KeyError):
                rationale = ""
            terminal_pattern = self._expand_to_terminals(hist["sequence"])
            chains_with = sum(
                1 for chain in chains
                if self._contains_sequence(chain, terminal_pattern)
            )
            frequency = (chains_with / n_chains) * 100 if n_chains else 0.0
            rows.append({
                "name": hist["new_symbol"],
                "sequence": " → ".join(hist["sequence"]),
                "occurrences": hist["occurrences"],
                "frequency": frequency,
                "rationale": rationale,
            })
        return rows

    def _expand_to_terminals(self, sequence: List[str], depth: int = 0) -> List[str]:
        if depth > 20:
            return list(sequence)
        result: List[str] = []
        for sym in sequence:
            if self.grammar and sym in self.grammar.rules:
                prods = self.grammar.rules[sym]
                if prods:
                    result.extend(self._expand_to_terminals(prods[0][0], depth + 1))
                else:
                    result.append(sym)
            else:
                result.append(sym)
        return result

    @staticmethod
    def _contains_sequence(chain: List[str], pattern: List[str]) -> bool:
        if not pattern or len(pattern) > len(chain):
            return False
        n = len(pattern)
        for i in range(len(chain) - n + 1):
            if chain[i:i + n] == pattern:
                return True
        return False

    # ------------------------------------------------------------------
    # XAI-Erklärungen
    # ------------------------------------------------------------------

    def explain_symbol(self, symbol: str) -> str:
        if not self.explainer:
            return "Keine XAI-Erklärung verfügbar. Erst Modelle trainieren."
        return self.explainer.explain_symbol(symbol)

    def explain_sequence(self, sequence: List[str]) -> str:
        if not self.explainer:
            return "Keine XAI-Erklärung verfügbar. Erst Modelle trainieren."
        return self.explainer.explain_sequence(sequence)

    def explain_all_models(self, symbol: str) -> Dict[str, Any]:
        explanations: Dict[str, Any] = {}
        if self.grammar and self.grammar.trained:
            try:
                explanations["ARS30"] = self.grammar.explain(symbol, "detailed")
            except Exception as e:
                explanations["ARS30"] = {"error": str(e)}
        if self.ars20 and self.ars20.trained:
            try:
                explanations["ARS20"] = self.ars20.explain(symbol, "detailed")
            except Exception as e:
                explanations["ARS20"] = {"error": str(e)}
        if self.hmm and self.hmm.trained:
            try:
                explanations["HMM"] = self.hmm.explain(symbol, "detailed")
            except Exception as e:
                explanations["HMM"] = {"error": str(e)}
        return explanations

    # ------------------------------------------------------------------
    # Modell-Detail-Strings
    # ------------------------------------------------------------------

    def get_petri_string(self) -> str:
        if not self.petri:
            return "Petri-Netz nicht verfügbar (networkx fehlt oder Modell nicht trainiert)."
        return self.petri.get_net_string()

    def get_hmm_string(self) -> str:
        if not self.hmm:
            return "HMM nicht verfügbar (hmmlearn fehlt oder Modell nicht trainiert)."
        return self.hmm.get_parameters_string()

    def get_crf_string(self) -> str:
        if not self.crf:
            return "CRF nicht verfügbar (sklearn-crfsuite fehlt oder Modell nicht trainiert)."
        return self.crf.get_feature_string()

    def get_ars20_string(self) -> str:
        if not self.ars20:
            return "ARS 2.0 nicht verfügbar."
        return self.ars20.get_grammar_string()

    # ------------------------------------------------------------------
    # Statistiken
    # ------------------------------------------------------------------

    def get_statistics(self, chains: List[List[str]]) -> Dict[str, Any]:
        symbol_counts: Dict[str, int] = {}
        chain_lengths: List[int] = []
        for chain in chains:
            chain_lengths.append(len(chain))
            for sym in chain:
                symbol_counts[sym] = symbol_counts.get(sym, 0) + 1
        stats: Dict[str, Any] = {
            "n_chains": len(chains),
            "n_distinct_categories": len(symbol_counts),
            "min_length": min(chain_lengths) if chain_lengths else 0,
            "max_length": max(chain_lengths) if chain_lengths else 0,
            "avg_length": (sum(chain_lengths) / len(chain_lengths)
                           if chain_lengths else 0.0),
            "symbol_counts": symbol_counts,
        }
        if self.grammar and self.grammar.trained:
            stats["grammar_confidence"] = self.grammar.confidence
            stats["n_nonterminals"] = len(self.grammar.nonterminals)
            stats["n_terminals"] = len(self.grammar.terminals)
            stats["n_compression_steps"] = len(self.grammar.compression_history)
        return stats

    # ------------------------------------------------------------------
    # Visualisierungen
    # ------------------------------------------------------------------

    def get_grammar_graph_data(self) -> Dict[str, Any]:
        if not self.grammar or not self.grammar.trained:
            return {"nodes": [], "edges": []}
        nodes = []
        for nt in self.grammar.nonterminals:
            nodes.append({"id": nt, "type": "nonterminal"})
        for t in self.grammar.terminals:
            nodes.append({"id": t, "type": "terminal"})
        edges = []
        for nt, productions in self.grammar.rules.items():
            for prod, prob in productions:
                for sym in prod:
                    edges.append({
                        "source": nt, "target": sym,
                        "weight": prob, "label": f"{prob:.2f}",
                    })
        return {"nodes": nodes, "edges": edges}

    def get_pattern_frequency_data(self, top_n: int = 15) -> Dict[str, Any]:
        rows = self.get_pattern_table()[:top_n]
        return {
            "labels": [r["name"] for r in rows],
            "values": [r["frequency"] for r in rows],
        }

    # ------------------------------------------------------------------
    # Export
    # ------------------------------------------------------------------

    def export_data(self) -> Dict[str, Any]:
        patterns = []
        for row in self.get_pattern_table():
            patterns.append({
                "name": row["name"],
                "sequence": row["sequence"].split(" → "),
                "occurrences": row["occurrences"],
                "frequency": row["frequency"],
                "rationale": row["rationale"],
            })
        return {
            "grammar": {
                "patterns": patterns,
                "terminals": sorted(self.grammar.terminals) if self.grammar else [],
                "nonterminals": sorted(self.grammar.nonterminals) if self.grammar else [],
                "confidence": self.grammar.confidence if self.grammar else 0.0,
            },
        }

    def export_json(self, path) -> str:
        exp = MultiFormatExporter()
        return exp.to_json(self.export_data(), str(path))

    def export_html(self, path) -> str:
        exp = MultiFormatExporter()
        return exp.to_html(self.export_data(), str(path))

    def export_latex(self, path) -> str:
        exp = MultiFormatExporter()
        return exp.to_latex(self.export_data(), str(path))

    # ------------------------------------------------------------------
    # Prüfung
    # ------------------------------------------------------------------

    def is_trained(self) -> bool:
        return bool(self.grammar and self.grammar.trained)

    def available_models(self) -> Dict[str, bool]:
        return {
            "grammar": self.grammar is not None and self.grammar.trained,
            "ars20": self.ars20 is not None and self.ars20.trained,
            "petri": self.petri is not None,
            "hmm": self.hmm is not None and self.hmm.trained,
            "crf": self.crf is not None and self.crf.trained,
        }

    # ------------------------------------------------------------------
    # Phase C – Verifikation
    # ------------------------------------------------------------------

    def verify_against_framing(self, transcript_framing: Dict[str, Any],
                                induced_nonterminals: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        if not self.grammar or not self.grammar.trained:
            return {
                "error": "Keine trainierte Grammatik vorhanden",
                "sections_matched": [], "sections_unmatched": [],
                "unexpected_nonterminals": [],
                "summary": "Zuerst Modelle trainieren.",
            }
        if induced_nonterminals is None:
            induced_nonterminals = {}
            for nt, prods in self.grammar.rules.items():
                if prods:
                    induced_nonterminals[nt] = list(prods[0][0])
        sections = transcript_framing.get("sections", [])
        matched = []
        unmatched = []
        for sec in sections:
            sec_turns = sec.get("turns", [])
            sec_name = sec.get("name", "?")
            if not sec_turns:
                unmatched.append({"section": sec_name, "reason": "keine Turns in Section", "turns": []})
                continue
            length = len(sec_turns)
            matches = []
            for nt, seq in induced_nonterminals.items():
                n_terminals = self._count_terminals_in_sequence(seq)
                if n_terminals == length:
                    matches.append({"nonterminal": nt, "length": n_terminals})
            if matches:
                matched.append({
                    "section": sec_name, "turns": sec_turns, "length": length,
                    "candidate_nonterminals": [m["nonterminal"] for m in matches],
                })
            else:
                unmatched.append({
                    "section": sec_name, "turns": sec_turns, "length": length,
                    "reason": f"Kein Nonterminal mit Länge {length} gefunden",
                })
        matched_nts = set()
        for m in matched:
            matched_nts.update(m["candidate_nonterminals"])
        unexpected = [
            {"nonterminal": nt, "sequence": seq}
            for nt, seq in induced_nonterminals.items()
            if nt not in matched_nts
        ]
        summary = (
            f"{len(matched)} von {len(sections)} Sections erkannt; "
            f"{len(unmatched)} ohne Nonterminal; "
            f"{len(unexpected)} Nonterminale ohne Section"
        )
        return {
            "sections_matched": matched,
            "sections_unmatched": unmatched,
            "unexpected_nonterminals": unexpected,
            "summary": summary,
        }

    def _count_terminals_in_sequence(self, sequence: List[str], depth: int = 0) -> int:
        if depth > 20:
            return len(sequence)
        count = 0
        for sym in sequence:
            if sym in self.grammar.rules:
                prods = self.grammar.rules[sym]
                if prods:
                    count += self._count_terminals_in_sequence(prods[0][0], depth + 1)
                else:
                    count += 1
            else:
                count += 1
        return count