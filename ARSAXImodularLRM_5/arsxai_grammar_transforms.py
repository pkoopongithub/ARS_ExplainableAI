#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Grammatik-Transformationen (Stufe 5).

Enthält 6 Transformationen:
- merge_nonterminals    : zwei NT verschmelzen
- split_nonterminal     : ein NT in mehrere aufteilen
- abstract_terminals    : Terminalsequenz → neues NT
- generalize            : Sequenzmuster → neues NT
- reduce                : nicht-erreichbare/nicht-produktive NT entfernen
- analyze_recursion     : nur Analyse, keine Änderung

Jede Transformation ist als Operation-Dict definiert:
    {"op": "transform_<name>", "param1": ..., "param2": ..., "reason": ""}

Vorschau-Prinzip:
- preview_transform(grammar, op) → arbeitet auf Kopie, liefert Diff
- apply_transform(grammar, op)   → arbeitet auf der echten Grammatik

Integration in arsxai_grammar_editor:
- Die transform_*-Handler in OP_HANDLERS eintragen
- apply_operation/apply_operations funktionieren automatisch mit
"""

import copy
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple


# ============================================================================
# GRAMMATIK-KOPIE (für Vorschau)
# ============================================================================

def _make_grammar_copy(grammar) -> SimpleNamespace:
    """
    Erstellt eine tiefe Kopie der relevanten Grammatik-Felder.
    Die Transformationen arbeiten nur auf diesen vier Attributen.
    """
    return SimpleNamespace(
        rules=copy.deepcopy(grammar.rules),
        terminals=set(grammar.terminals) if hasattr(grammar, "terminals") else set(),
        nonterminals=set(grammar.nonterminals) if hasattr(grammar, "nonterminals") else set(),
        start_symbol=grammar.start_symbol,
    )


# ============================================================================
# DIFF-BERECHNUNG
# ============================================================================

def _rules_to_dict(grammar) -> Dict[str, List[Tuple[List[str], float]]]:
    """Normalisiert rules in ein vergleichbares Dict."""
    return {
        nt: [(list(seq), round(prob, 6)) for seq, prob in prods]
        for nt, prods in grammar.rules.items()
    }


def compute_diff(grammar_before, grammar_after) -> Dict[str, Any]:
    """
    Vergleicht zwei Grammatiken anhand ihrer rules.

    Returns:
        {
          "added": [(nt, rhs), ...],
          "removed": [(nt, rhs), ...],
          "modified": [(nt, old_rhs, new_rhs), ...],
          "new_nonterminals": [nt, ...],
          "removed_nonterminals": [nt, ...],
          "new_terminals": [t, ...],
          "removed_terminals": [t, ...],
          "start_symbol_changed": None | {"from": ..., "to": ...},
          "summary": str,
        }
    """
    before = _rules_to_dict(grammar_before)
    after = _rules_to_dict(grammar_after)

    before_nts = set(before.keys())
    after_nts = set(after.keys())

    added: List[Tuple[str, List[str]]] = []
    removed: List[Tuple[str, List[str]]] = []
    modified: List[Tuple[str, List[str], List[str]]] = []

    for nt in after_nts:
        after_rhs = {tuple(seq) for seq, _ in after[nt]}
        before_rhs = {tuple(seq) for seq, _ in before.get(nt, [])} if nt in before_nts else set()
        for seq in after_rhs - before_rhs:
            added.append((nt, list(seq)))
        for seq in before_rhs - after_rhs:
            removed.append((nt, list(seq)))
        if nt in before_nts and before_rhs == after_rhs:
            # Keine Änderung an den Regeln dieses NT
            pass
        elif nt in before_nts and before_rhs != after_rhs:
            # Nur die hinzugefügten/entfernten Regeln zählen als geändert
            pass

    for nt in before_nts - after_nts:
        # Alle Produktionen des entfernten NT
        for seq, _ in before[nt]:
            removed.append((nt, list(seq)))

    new_terminals = sorted(
        set(grammar_after.terminals) - set(grammar_before.terminals)
    ) if hasattr(grammar_before, "terminals") else []
    removed_terminals = sorted(
        set(grammar_before.terminals) - set(grammar_after.terminals)
    ) if hasattr(grammar_before, "terminals") else []

    start_changed = None
    if grammar_before.start_symbol != grammar_after.start_symbol:
        start_changed = {
            "from": grammar_before.start_symbol,
            "to": grammar_after.start_symbol,
        }

    summary_parts = []
    if added:
        summary_parts.append(f"{len(added)} hinzugefügt")
    if removed:
        summary_parts.append(f"{len(removed)} entfernt")
    if start_changed:
        summary_parts.append(
            f"Startsymbol: {start_changed['from']} → {start_changed['to']}"
        )
    if new_terminals:
        summary_parts.append(f"{len(new_terminals)} neue Terminale")
    if removed_terminals:
        summary_parts.append(f"{len(removed_terminals)} Terminale entfernt")
    if not summary_parts:
        summary_parts.append("keine Änderung")

    return {
        "added": added,
        "removed": removed,
        "modified": modified,
        "new_nonterminals": sorted(after_nts - before_nts),
        "removed_nonterminals": sorted(before_nts - after_nts),
        "new_terminals": new_terminals,
        "removed_terminals": removed_terminals,
        "start_symbol_changed": start_changed,
        "summary": ", ".join(summary_parts),
    }


def format_diff(diff: Dict[str, Any]) -> str:
    """Formatiert einen Diff als lesbaren Text."""
    lines: List[str] = []
    lines.append(f"Zusammenfassung: {diff['summary']}")
    lines.append("")
    if diff["new_nonterminals"]:
        lines.append(f"Neue Nonterminale ({len(diff['new_nonterminals'])}):")
        for nt in diff["new_nonterminals"]:
            lines.append(f"  + {nt}")
        lines.append("")
    if diff["removed_nonterminals"]:
        lines.append(f"Entfernte Nonterminale ({len(diff['removed_nonterminals'])}):")
        for nt in diff["removed_nonterminals"]:
            lines.append(f"  - {nt}")
        lines.append("")
    if diff["new_terminals"]:
        lines.append(f"Neue Terminale: {diff['new_terminals']}")
        lines.append("")
    if diff["removed_terminals"]:
        lines.append(f"Entfernte Terminale: {diff['removed_terminals']}")
        lines.append("")
    if diff["added"]:
        lines.append(f"Hinzugefügte Produktionen ({len(diff['added'])}):")
        for nt, seq in diff["added"]:
            lines.append(f"  + {nt} → {' '.join(seq)}")
        lines.append("")
    if diff["removed"]:
        lines.append(f"Entfernte Produktionen ({len(diff['removed'])}):")
        for nt, seq in diff["removed"]:
            lines.append(f"  - {nt} → {' '.join(seq)}")
        lines.append("")
    if diff["start_symbol_changed"]:
        sc = diff["start_symbol_changed"]
        lines.append(f"Startsymbol: {sc['from']} → {sc['to']}")
        lines.append("")
    if not (diff["added"] or diff["removed"]
            or diff["new_nonterminals"] or diff["removed_nonterminals"]
            or diff["start_symbol_changed"]):
        lines.append("(keine Änderung)")
    return "\n".join(lines)


# ============================================================================
# HILFSFUNKTIONEN (gemeinsam für alle Transformationen)
# ============================================================================

def _ensure_nt_in_sets(grammar, name: str) -> None:
    """Fügt name zu nonterminals hinzu und erzeugt rules[new] = [] falls nicht da."""
    if name not in grammar.nonterminals:
        grammar.nonterminals.add(name)
    if name not in grammar.rules:
        grammar.rules[name] = []


def _remove_nt_from_sets(grammar, name: str) -> None:
    grammar.nonterminals.discard(name)
    grammar.rules.pop(name, None)


def _rewrite_rhs_sequence(rhs: List[str],
                           old: str, new: str) -> List[str]:
    return [new if sym == old else sym for sym in rhs]


def _normalize_probs(prods: List[Tuple[List[str], float]]) -> List[Tuple[List[str], float]]:
    """Normalisiert Wahrscheinlichkeiten auf Summe 1."""
    if not prods:
        return []
    total = sum(p for _, p in prods)
    if total <= 0:
        return [(seq, 1.0 / len(prods)) for seq, _ in prods]
    return [(seq, p / total) for seq, p in prods]


def _deduplicate_prods(prods: List[Tuple[List[str], float]]) -> List[Tuple[List[str], float]]:
    """Entfernt doppelte RHS (behält die erste Wahrscheinlichkeit)."""
    seen = set()
    out = []
    for seq, p in prods:
        key = tuple(seq)
        if key in seen:
            continue
        seen.add(key)
        out.append((list(seq), p))
    return out


# ============================================================================
# TRANSFORMATION 1: merge_nonterminals
# ============================================================================

def op_transform_merge_nonterminals(grammar, op: Dict) -> Dict[str, Any]:
    """
    Parameter:
        nt_a       : Nonterminal, das erhalten bleibt (Ziel)
        nt_b       : Nonterminal, das verschwindet (Quelle)
        new_name   : optional – neuer Name für das Ziel-NT (default nt_a)

    Aktion:
        - Produktionen von nt_b werden an nt_a angehängt (ohne Duplikate)
        - Alle Referenzen auf nt_b in RHS werden zu nt_a
        - nt_b verschwindet aus rules/nonterminals
        - Falls start_symbol == nt_b, wird start_symbol zu nt_a
        - Falls new_name gesetzt: nt_a wird umbenannt (kann nicht mit nt_b kollidieren)
    """
    nt_a = op.get("nt_a")
    nt_b = op.get("nt_b")
    new_name = op.get("new_name", "")

    if not nt_a or not nt_b:
        return {"ok": False, "reason": "nt_a und nt_b erforderlich."}
    if nt_a == nt_b:
        return {"ok": False, "reason": "nt_a und nt_b sind identisch."}
    if nt_a not in grammar.rules:
        return {"ok": False, "reason": f"'{nt_a}' existiert nicht."}
    if nt_b not in grammar.rules:
        return {"ok": False, "reason": f"'{nt_b}' existiert nicht."}

    target = new_name if new_name else nt_a
    if target != nt_a and target != nt_b and target in grammar.rules:
        return {"ok": False, "reason": f"'{target}' existiert bereits."}

    # 1. Produktionen von nt_b zu nt_a
    combined = list(grammar.rules[nt_a]) + list(grammar.rules[nt_b])
    combined = _deduplicate_prods(combined)
    combined = _normalize_probs(combined)
    grammar.rules[nt_a] = combined

    # 2. nt_b entfernen
    _remove_nt_from_sets(grammar, nt_b)

    # 3. Referenzen auf nt_b in RHS → nt_a
    for nt, prods in list(grammar.rules.items()):
        if nt == nt_a:
            # Eigene RHS auch umschreiben (Selbst-Referenz)
            pass
        new_prods = []
        for seq, p in prods:
            new_seq = _rewrite_rhs_sequence(seq, nt_b, nt_a)
            new_prods.append((new_seq, p))
        grammar.rules[nt] = new_prods

    # 4. start_symbol
    if grammar.start_symbol == nt_b:
        grammar.start_symbol = nt_a

    # 5. Umbenennen (falls new_name != nt_a)
    if target != nt_a:
        grammar.rules[target] = grammar.rules.pop(nt_a)
        grammar.nonterminals.discard(nt_a)
        grammar.nonterminals.add(target)
        # Referenzen auf nt_a in RHS → target
        for nt, prods in list(grammar.rules.items()):
            new_prods = []
            for seq, p in prods:
                new_seq = _rewrite_rhs_sequence(seq, nt_a, target)
                new_prods.append((new_seq, p))
            grammar.rules[nt] = new_prods
        if grammar.start_symbol == nt_a:
            grammar.start_symbol = target

    return {"ok": True}


# ============================================================================
# TRANSFORMATION 2: split_nonterminal
# ============================================================================

def op_transform_split_nonterminal(grammar, op: Dict) -> Dict[str, Any]:
    """
    Parameter:
        nt         : Nonterminal, das aufgeteilt wird
        new_names  : Liste neuer NT-Namen (mindestens 1)
        partitions : Liste von RHS-Listen – partitions[i] sind die Produktionen,
                     die an new_names[i] gehen. Die übrigen Produktionen bleiben bei nt.

    Aktion:
        - Für jede Partition: neues NT new_names[i] mit genau diesen Produktionen
        - Falls eine RHS in partitions[i] vorkommt UND in der verbleibenden nt-RHS,
          wird sie aus nt entfernt (sie wandert in new_names[i])
        - Alle Referenzen auf nt in RHS bleiben vorerst nt (der Nutzer entscheidet
          später, welche Referenzen auf welches neue NT zeigen sollen)
    """
    nt = op.get("nt")
    new_names = op.get("new_names") or []
    partitions = op.get("partitions") or []

    if not nt:
        return {"ok": False, "reason": "nt erforderlich."}
    if nt not in grammar.rules:
        return {"ok": False, "reason": f"'{nt}' existiert nicht."}
    if len(new_names) != len(partitions):
        return {"ok": False, "reason": "new_names und partitions müssen gleich lang sein."}

    for nn in new_names:
        if nn in grammar.rules:
            return {"ok": False, "reason": f"'{nn}' existiert bereits."}
        if nn in grammar.terminals:
            return {"ok": False, "reason": f"'{nn}' ist Terminal."}
        if not nn or not all(c.isascii() and (c.isalnum() or c == "_") for c in nn):
            return {"ok": False, "reason": f"Ungültiger Name: '{nn}'."}

    # Partitionen validieren
    remaining = list(grammar.rules[nt])
    partition_sets: List[List[Tuple[List[str], float]]] = []
    for part in partitions:
        part_list: List[Tuple[List[str], float]] = []
        for rhs in part:
            rhs_list = list(rhs)
            # Suchen in remaining
            found_idx = None
            for i, (seq, p) in enumerate(remaining):
                if list(seq) == rhs_list:
                    found_idx = i
                    break
            if found_idx is None:
                return {
                    "ok": False,
                    "reason": f"Produktion nicht gefunden: {nt} → {' '.join(rhs_list)}",
                }
            seq, p = remaining.pop(found_idx)
            part_list.append((seq, p))
        partition_sets.append(part_list)

    if not remaining:
        return {
            "ok": False,
            "reason": "Mindestens eine Produktion muss bei nt verbleiben.",
        }

    # Anwenden
    grammar.rules[nt] = remaining
    for nn, part in zip(new_names, partition_sets):
        _ensure_nt_in_sets(grammar, nn)
        grammar.rules[nn] = part

    return {"ok": True}


# ============================================================================
# TRANSFORMATION 3: abstract_terminals
# ============================================================================

def op_transform_abstract_terminals(grammar, op: Dict) -> Dict[str, Any]:
    """
    Parameter:
        terminals  : Terminalsequenz, die abstrahiert wird (z.B. ["KBBd", "VBBd"])
        new_name   : Name des neuen Nonterminals
        prob       : optional (default 1.0)

    Aktion:
        - Neues NT new_name mit genau einer Produktion terminals
        - In ALLEN RHS: Vorkommen der Terminalsequenz (als zusammenhängende
          Sequenz) werden durch new_name ersetzt
        - Die Terminale bleiben in grammar.terminals (sie können anderswo vorkommen)
    """
    terminals_seq = [t for t in (op.get("terminals") or []) if t]
    new_name = op.get("new_name", "")
    prob = float(op.get("prob", 1.0))

    if not terminals_seq:
        return {"ok": False, "reason": "Terminalsequenz erforderlich."}
    if not new_name:
        return {"ok": False, "reason": "new_name erforderlich."}
    if new_name in grammar.rules:
        return {"ok": False, "reason": f"'{new_name}' existiert bereits."}
    if new_name in grammar.terminals:
        return {"ok": False, "reason": f"'{new_name}' ist Terminal."}
    if not all(c.isascii() and (c.isalnum() or c == "_") for c in new_name):
        return {"ok": False, "reason": f"Ungültiger Name: '{new_name}'."}

    # Terminale prüfen
    invalid = [t for t in terminals_seq if t not in grammar.terminals]
    if invalid:
        return {"ok": False, "reason": f"Unbekannte Terminale: {invalid}"}

    # Neues NT anlegen
    _ensure_nt_in_sets(grammar, new_name)
    grammar.rules[new_name] = [(list(terminals_seq), prob)]

    # Alle RHS durchsuchen und ersetzen
    length = len(terminals_seq)
    for nt, prods in list(grammar.rules.items()):
        if nt == new_name:
            continue  # eigene Produktion nicht umschreiben
        new_prods = []
        for seq, p in prods:
            new_seq = []
            i = 0
            while i < len(seq):
                if i <= len(seq) - length and seq[i:i + length] == terminals_seq:
                    new_seq.append(new_name)
                    i += length
                else:
                    new_seq.append(seq[i])
                    i += 1
            new_prods.append((new_seq, p))
        grammar.rules[nt] = new_prods

    return {"ok": True}


# ============================================================================
# TRANSFORMATION 4: generalize
# ============================================================================

def op_transform_generalize(grammar, op: Dict) -> Dict[str, Any]:
    """
    Parameter:
        sequence   : Sequenz aus Terminalen und/oder Nonterminalen
        new_name   : Name des neuen Nonterminals
        prob       : optional (default 1.0)

    Aktion:
        - Neues NT new_name mit genau einer Produktion sequence
        - In ALLEN RHS: Vorkommen von sequence (als zusammenhängende Sequenz)
          werden durch new_name ersetzt
    """
    sequence = list(op.get("sequence") or [])
    new_name = op.get("new_name", "")
    prob = float(op.get("prob", 1.0))

    if not sequence:
        return {"ok": False, "reason": "sequence erforderlich."}
    if not new_name:
        return {"ok": False, "reason": "new_name erforderlich."}
    if new_name in grammar.rules:
        return {"ok": False, "reason": f"'{new_name}' existiert bereits."}
    if new_name in grammar.terminals:
        return {"ok": False, "reason": f"'{new_name}' ist Terminal."}
    if not all(c.isascii() and (c.isalnum() or c == "_") for c in new_name):
        return {"ok": False, "reason": f"Ungültiger Name: '{new_name}'."}

    # Symbole prüfen
    valid = set(grammar.terminals) | set(grammar.nonterminals)
    invalid = [s for s in sequence if s not in valid]
    if invalid:
        return {"ok": False, "reason": f"Unbekannte Symbole: {invalid}"}

    _ensure_nt_in_sets(grammar, new_name)
    grammar.rules[new_name] = [(list(sequence), prob)]

    length = len(sequence)
    for nt, prods in list(grammar.rules.items()):
        if nt == new_name:
            continue
        new_prods = []
        for seq, p in prods:
            new_seq = []
            i = 0
            while i < len(seq):
                if i <= len(seq) - length and seq[i:i + length] == sequence:
                    new_seq.append(new_name)
                    i += length
                else:
                    new_seq.append(seq[i])
                    i += 1
            new_prods.append((new_seq, p))
        grammar.rules[nt] = new_prods

    return {"ok": True}


# ============================================================================
# TRANSFORMATION 5: reduce
# ============================================================================

def op_transform_reduce(grammar, op: Dict) -> Dict[str, Any]:
    """
    Parameter:
        mode : "unreachable" | "non_productive" | "both"

    Aktion:
        - unreachable: NT, die vom start_symbol nicht erreichbar sind
        - non_productive: NT, die nicht zu Terminalen expandieren können
        - both: beide entfernen

    Hinweis: Wenn NT entfernt wird, werden auch seine Produktionen entfernt.
    Verweise in anderen RHS auf dieses NT bleiben – das kann zu inkonsistenten
    Grammatiken führen. Nutzer sollte danach 'validate_grammar' prüfen.
    """
    mode = op.get("mode", "both")
    if mode not in ("unreachable", "non_productive", "both"):
        return {"ok": False, "reason": f"Unbekannter mode: {mode}"}

    to_remove: set = set()

    if mode in ("unreachable", "both"):
        if grammar.start_symbol and grammar.start_symbol in grammar.rules:
            reachable = set()
            queue = [grammar.start_symbol]
            while queue:
                nt = queue.pop()
                if nt in reachable:
                    continue
                reachable.add(nt)
                if nt in grammar.rules:
                    for seq, _ in grammar.rules[nt]:
                        for sym in seq:
                            if sym in grammar.rules and sym not in reachable:
                                queue.append(sym)
            to_remove.update(
                nt for nt in grammar.rules if nt not in reachable
            )

    if mode in ("non_productive", "both"):
        productive = set()
        changed = True
        while changed:
            changed = False
            for nt, prods in grammar.rules.items():
                if nt in productive:
                    continue
                for seq, _ in prods:
                    if all(
                        (sym not in grammar.rules) or (sym in productive)
                        for sym in seq
                    ):
                        productive.add(nt)
                        changed = True
                        break
        to_remove.update(
            nt for nt in grammar.rules if nt not in productive
        )

    # start_symbol darf nicht entfernt werden
    if grammar.start_symbol in to_remove:
        return {
            "ok": False,
            "reason": "start_symbol kann nicht entfernt werden.",
        }

    for nt in to_remove:
        _remove_nt_from_sets(grammar, nt)

    return {"ok": True, "removed": sorted(to_remove)}


# ============================================================================
# TRANSFORMATION 6: analyze_recursion (nur Analyse)
# ============================================================================

def op_transform_analyze_recursion(grammar, op: Dict) -> Dict[str, Any]:
    """
    Analyse-only. Keine Änderung an der Grammatik.

    Returns:
        {
          "ok": True,
          "direct": [{"lhs": nt, "rhs": [...]}, ...],
          "indirect": [{"cycle": [nt1, nt2, ...]}, ...],
        }
    """
    direct: List[Dict[str, Any]] = []
    for nt, prods in grammar.rules.items():
        for seq, _ in prods:
            if seq and seq[0] == nt:
                direct.append({"lhs": nt, "rhs": list(seq)})
            elif len(seq) >= 2 and seq[-1] == nt:
                direct.append({"lhs": nt, "rhs": list(seq)})

    # Indirekte Rekursion: Zyklus im NT-Graph
    graph: Dict[str, set] = {nt: set() for nt in grammar.rules}
    for nt, prods in grammar.rules.items():
        for seq, _ in prods:
            for sym in seq:
                if sym in grammar.rules and sym != nt:
                    graph[nt].add(sym)

    cycles: List[Dict[str, Any]] = []
    visited_global: set = set()
    for start in grammar.rules:
        if start in visited_global:
            continue
        # DFS mit Rekursions-Stack
        stack: List[Tuple[str, List[str]]] = [(start, [start])]
        local_visited: set = set()
        while stack:
            nt, path = stack.pop()
            if nt in local_visited:
                continue
            local_visited.add(nt)
            for nxt in graph.get(nt, set()):
                if nxt in path:
                    # Zyklus gefunden
                    idx = path.index(nxt)
                    cycle = path[idx:] + [nxt]
                    # Kanonisch: kleinster NT zuerst
                    key = tuple(cycle[:-1])
                    if not any(set(c["cycle"][:-1]) == set(key) for c in cycles):
                        cycles.append({"cycle": cycle})
                elif nxt not in local_visited:
                    stack.append((nxt, path + [nxt]))
        visited_global.update(local_visited)

    return {
        "ok": True,
        "direct": direct,
        "indirect": cycles,
        "summary": (
            f"{len(direct)} direkte Rekursion(en), "
            f"{len(cycles)} indirekte Rekursion(en)"
        ),
    }


# ============================================================================
# HANDLER-TABELLE
# ============================================================================

TRANSFORM_HANDLERS = {
    "transform_merge_nonterminals": op_transform_merge_nonterminals,
    "transform_split_nonterminal": op_transform_split_nonterminal,
    "transform_abstract_terminals": op_transform_abstract_terminals,
    "transform_generalize": op_transform_generalize,
    "transform_reduce": op_transform_reduce,
    "transform_analyze_recursion": op_transform_analyze_recursion,
}


# ============================================================================
# VORSCHAU + ANWENDUNG
# ============================================================================

def preview_transform(grammar, op: Dict) -> Dict[str, Any]:
    """
    Führt die Transformation auf einer Kopie aus und liefert Diff.

    Returns:
        {
          "ok": bool,
          "error": str | None,
          "diff": dict | None,
          "analysis": dict | None (nur bei analyze_recursion),
          "grammar_after": SimpleNamespace (Kopie – für Anzeige),
        }
    """
    op_name = op.get("op")
    handler = TRANSFORM_HANDLERS.get(op_name)
    if handler is None:
        return {"ok": False, "error": f"Unbekannte Transformation: {op_name}",
                "diff": None, "analysis": None, "grammar_after": None}

    grammar_copy = _make_grammar_copy(grammar)
    try:
        result = handler(grammar_copy, op)
    except Exception as e:
        return {"ok": False, "error": f"Fehler bei Vorschau: {e}",
                "diff": None, "analysis": None, "grammar_after": None}

    if not result.get("ok"):
        return {"ok": False, "error": result.get("reason", "unbekannt"),
                "diff": None, "analysis": None, "grammar_after": None}

    # Analyse-only
    if op_name == "transform_analyze_recursion":
        return {
            "ok": True,
            "error": None,
            "diff": None,
            "analysis": result,
            "grammar_after": grammar_copy,
        }

    # Diff berechnen
    diff = compute_diff(grammar, grammar_copy)
    return {
        "ok": True,
        "error": None,
        "diff": diff,
        "analysis": None,
        "grammar_after": grammar_copy,
    }


def apply_transform(grammar, op: Dict) -> Dict[str, Any]:
    """
    Wendet die Transformation auf die ECHTE Grammatik an.
    """
    op_name = op.get("op")
    handler = TRANSFORM_HANDLERS.get(op_name)
    if handler is None:
        return {"ok": False, "reason": f"Unbekannte Transformation: {op_name}"}
    return handler(grammar, op)