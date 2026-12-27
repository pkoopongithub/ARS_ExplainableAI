#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Grammatik-Editor: Operationen auf Nonterminalen und Produktionsregeln.

Operationen:
- rename_nonterminal   : Nonterminal umbenennen (Deep Rename)
- add_production       : Produktionsregel hinzufügen
- remove_production    : Produktionsregel entfernen
- modify_production    : Produktionsregel ändern
- add_nonterminal      : Neues Nonterminal mit Produktionen
- remove_nonterminal   : Nonterminal und seine Produktionen entfernen
- set_start_symbol     : Startsymbol ändern
- transform_*          : Transformationen (Stufe 5, siehe arsxai_grammar_transforms)
"""

from collections import defaultdict
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

from arsxai_grammar_transforms import TRANSFORM_HANDLERS


# ============================================================================
# HILFSFUNKTIONEN
# ============================================================================

def validate_new_name(name: str, grammar) -> Tuple[bool, str]:
    if not name:
        return False, "Name darf nicht leer sein."
    if not all(c.isascii() and (c.isalnum() or c == "_") for c in name):
        return False, "Nur ASCII-Buchstaben, Ziffern, Unterstriche erlaubt."
    if grammar is not None:
        if name in grammar.terminals:
            return False, f"'{name}' ist bereits ein Terminal."
    return True, ""


def validate_rhs(rhs: List[str], grammar) -> Tuple[bool, str]:
    if not rhs:
        return False, "Rechte Seite darf nicht leer sein."
    valid_symbols = set(grammar.terminals) | set(grammar.nonterminals)
    for s in rhs:
        if s not in valid_symbols:
            return False, f"Symbol '{s}' ist weder Terminal noch Nonterminal."
    return True, ""


def make_operation(op: str, **kwargs) -> Dict[str, Any]:
    d = {"op": op, "ts": datetime.now().isoformat(timespec="seconds")}
    d.update(kwargs)
    return d


# ============================================================================
# EINZELOPERATIONEN
# ============================================================================

def op_rename_nonterminal(grammar, op: Dict) -> Dict[str, Any]:
    old_name = op["old"]
    new_name = op["new"]

    if old_name not in grammar.rules:
        return {"ok": False, "reason": f"'{old_name}' existiert nicht."}
    if new_name == old_name:
        return {"ok": True, "changed_refs": 0}
    if new_name in grammar.rules:
        return {"ok": False, "reason": f"'{new_name}' existiert bereits."}
    if new_name in grammar.terminals:
        return {"ok": False, "reason": f"'{new_name}' ist bereits Terminal."}

    changed_refs = 0
    grammar.rules[new_name] = grammar.rules.pop(old_name)

    for nt, prods in grammar.rules.items():
        new_prods = []
        for seq, prob in prods:
            new_seq = []
            for s in seq:
                if s == old_name:
                    new_seq.append(new_name)
                    changed_refs += 1
                else:
                    new_seq.append(s)
            new_prods.append((new_seq, prob))
        grammar.rules[nt] = new_prods

    if old_name in grammar.nonterminals:
        grammar.nonterminals.remove(old_name)
        grammar.nonterminals.add(new_name)

    if grammar.start_symbol == old_name:
        grammar.start_symbol = new_name
        changed_refs += 1

    new_s2nt = defaultdict(set)
    for sym, nts in grammar.symbol_to_nonterminals.items():
        new_sym = new_name if sym == old_name else sym
        new_nts = set()
        for nt in nts:
            if nt == old_name:
                new_nts.add(new_name)
                changed_refs += 1
            else:
                new_nts.add(nt)
        new_s2nt[new_sym] = new_nts
    grammar.symbol_to_nonterminals = new_s2nt

    for hist in grammar.compression_history:
        if hist.get("new_symbol") == old_name:
            hist["new_symbol"] = new_name
            changed_refs += 1
        if "sequence" in hist:
            hist["sequence"] = [
                new_name if s == old_name else s for s in hist["sequence"]
            ]

    if old_name in grammar.hierarchy_levels:
        grammar.hierarchy_levels[new_name] = grammar.hierarchy_levels.pop(old_name)

    if hasattr(grammar, "reflection") and grammar.reflection:
        for log in grammar.reflection.interpretation_log:
            if log.get("new_nonterminal") == old_name:
                log["new_nonterminal"] = new_name
                changed_refs += 1
            if "sequence" in log:
                log["sequence"] = tuple(
                    new_name if s == old_name else s for s in log["sequence"]
                )

    return {"ok": True, "changed_refs": changed_refs}


def op_add_production(grammar, op: Dict) -> Dict[str, Any]:
    lhs = op["lhs"]
    rhs = list(op["rhs"])
    prob = op.get("prob")

    if lhs not in grammar.rules:
        return {"ok": False, "reason": f"Nonterminal '{lhs}' existiert nicht."}

    ok, msg = validate_rhs(rhs, grammar)
    if not ok:
        return {"ok": False, "reason": msg}

    for seq, _ in grammar.rules[lhs]:
        if list(seq) == rhs:
            return {"ok": False, "reason": "Produktion existiert bereits."}

    if prob is None:
        n = len(grammar.rules[lhs]) + 1
        existing = grammar.rules[lhs]
        new_prob_each = 1.0 / n
        grammar.rules[lhs] = [(seq, new_prob_each) for seq, _ in existing]
        grammar.rules[lhs].append((rhs, new_prob_each))
    else:
        grammar.rules[lhs].append((rhs, float(prob)))
        total = sum(p for _, p in grammar.rules[lhs])
        if total > 0:
            grammar.rules[lhs] = [
                (seq, p / total) for seq, p in grammar.rules[lhs]
            ]

    return {"ok": True}


def op_remove_production(grammar, op: Dict) -> Dict[str, Any]:
    lhs = op["lhs"]
    rhs = list(op["rhs"])

    if lhs not in grammar.rules:
        return {"ok": False, "reason": f"Nonterminal '{lhs}' existiert nicht."}

    new_list = []
    found = False
    for seq, prob in grammar.rules[lhs]:
        if list(seq) == rhs:
            found = True
            continue
        new_list.append((seq, prob))

    if not found:
        return {"ok": False, "reason": "Produktion nicht gefunden."}

    if not new_list:
        return {
            "ok": False,
            "reason": "Letzte Produktion – Nonterminal würde leer. "
                      "Nutze 'Nonterminal löschen' oder füge zuerst eine "
                      "Alternative hinzu.",
        }

    grammar.rules[lhs] = new_list
    return {"ok": True}


def op_modify_production(grammar, op: Dict) -> Dict[str, Any]:
    lhs = op["lhs"]
    old_rhs = list(op["old_rhs"])
    new_rhs = list(op["new_rhs"])
    prob = op.get("prob")

    if lhs not in grammar.rules:
        return {"ok": False, "reason": f"Nonterminal '{lhs}' existiert nicht."}

    ok, msg = validate_rhs(new_rhs, grammar)
    if not ok:
        return {"ok": False, "reason": msg}

    found_idx = None
    for i, (seq, _) in enumerate(grammar.rules[lhs]):
        if list(seq) == old_rhs:
            found_idx = i
            break

    if found_idx is None:
        return {"ok": False, "reason": "Alte Produktion nicht gefunden."}

    for i, (seq, _) in enumerate(grammar.rules[lhs]):
        if i != found_idx and list(seq) == new_rhs:
            return {"ok": False, "reason": "Neue Produktion existiert bereits."}

    old_prob = grammar.rules[lhs][found_idx][1]
    new_prob = float(prob) if prob is not None else old_prob
    grammar.rules[lhs][found_idx] = (new_rhs, new_prob)

    total = sum(p for _, p in grammar.rules[lhs])
    if total > 0:
        grammar.rules[lhs] = [
            (seq, p / total) for seq, p in grammar.rules[lhs]
        ]

    return {"ok": True}


def op_add_nonterminal(grammar, op: Dict) -> Dict[str, Any]:
    name = op["name"]
    productions = op.get("productions", [])

    ok, msg = validate_new_name(name, grammar)
    if not ok:
        return {"ok": False, "reason": msg}
    if name in grammar.rules:
        return {"ok": False, "reason": f"'{name}' existiert bereits."}
    if not productions:
        return {"ok": False, "reason": "Mindestens eine Produktion nötig."}

    prods_normalized = []
    for p in productions:
        rhs = list(p[0]) if isinstance(p, (list, tuple)) and len(p) >= 2 else list(p)
        prob = float(p[1]) if isinstance(p, (list, tuple)) and len(p) >= 2 else 1.0
        prods_normalized.append((rhs, prob))

    temp_grammar_nt = set(grammar.nonterminals) | {name}
    valid = set(grammar.terminals) | temp_grammar_nt
    for rhs, _ in prods_normalized:
        for sym in rhs:
            if sym not in valid:
                return {
                    "ok": False,
                    "reason": f"Symbol '{sym}' ist weder Terminal noch "
                              f"Nonterminal (in Produktion {rhs}).",
                }

    total = sum(p for _, p in prods_normalized)
    if total > 0:
        prods_normalized = [(r, p / total) for r, p in prods_normalized]

    grammar.rules[name] = prods_normalized
    grammar.nonterminals.add(name)
    return {"ok": True}


def op_remove_nonterminal(grammar, op: Dict) -> Dict[str, Any]:
    name = op["name"]
    force = bool(op.get("force", False))

    if name not in grammar.rules:
        return {"ok": False, "reason": f"'{name}' existiert nicht."}
    if name == grammar.start_symbol:
        return {"ok": False, "reason": "Startsymbol kann nicht gelöscht werden."}

    references = []
    for nt, prods in grammar.rules.items():
        if nt == name:
            continue
        for seq, _ in prods:
            if name in seq:
                references.append({"in": nt, "sequence": list(seq)})

    if references and not force:
        return {
            "ok": False,
            "reason": f"'{name}' wird noch in {len(references)} Produktion(en) "
                      f"referenziert. Erst Referenzen entfernen, oder "
                      f"'force' verwenden (Grammatik wird inkonsistent).",
            "references": references,
        }

    grammar.rules.pop(name, None)
    grammar.nonterminals.discard(name)
    grammar.hierarchy_levels.pop(name, None)
    return {"ok": True, "forced": bool(force and references)}


def op_set_start_symbol(grammar, op: Dict) -> Dict[str, Any]:
    name = op["name"]
    if name not in grammar.rules:
        return {"ok": False, "reason": f"'{name}' ist kein Nonterminal."}
    grammar.start_symbol = name
    return {"ok": True}


# ============================================================================
# HANDLER-TABELLE (Stufe 2 + Stufe 5)
# ============================================================================

OP_HANDLERS = {
    # Stufe 2: Regel-Operationen
    "rename_nonterminal": op_rename_nonterminal,
    "add_production": op_add_production,
    "remove_production": op_remove_production,
    "modify_production": op_modify_production,
    "add_nonterminal": op_add_nonterminal,
    "remove_nonterminal": op_remove_nonterminal,
    "set_start_symbol": op_set_start_symbol,
    # Stufe 5: Transformationen
    **TRANSFORM_HANDLERS,
}


# ============================================================================
# ANWENDUNG
# ============================================================================

def apply_operation(grammar, op: Dict) -> Dict[str, Any]:
    op_name = op.get("op")
    handler = OP_HANDLERS.get(op_name)
    if handler is None:
        return {"ok": False, "reason": f"Unbekannte Operation: {op_name}"}
    try:
        return handler(grammar, op)
    except KeyError as e:
        return {"ok": False, "reason": f"Fehlendes Feld: {e}"}
    except Exception as e:
        return {"ok": False, "reason": f"Unerwarteter Fehler: {e}"}


def apply_operations(grammar, operations: List[Dict]) -> Dict[str, Any]:
    applied = []
    skipped = []
    for i, op in enumerate(operations):
        result = apply_operation(grammar, op)
        if result.get("ok"):
            applied.append({"index": i, "op": op.get("op")})
        else:
            skipped.append({
                "index": i,
                "op": op.get("op"),
                "reason": result.get("reason", "unbekannt"),
            })
    return {"applied": applied, "skipped": skipped}


def apply_grammar_renames(grammar, renames: Dict[str, str]) -> Dict[str, Any]:
    ops = [
        make_operation("rename_nonterminal", old=o, new=n, reason="")
        for o, n in renames.items()
    ]
    return apply_operations(grammar, ops)


# ============================================================================
# VALIDIERUNG
# ============================================================================

def validate_grammar(grammar) -> Dict[str, Any]:
    issues: Dict[str, Any] = {
        "unreachable_nonterminals": [],
        "non_productive_nonterminals": [],
        "unused_terminals": [],
        "duplicate_productions": [],
        "left_recursion": [],
        "right_recursion": [],
        "circular_productions": [],
    }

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
        issues["unreachable_nonterminals"] = sorted(
            nt for nt in grammar.rules if nt not in reachable
        )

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
    issues["non_productive_nonterminals"] = sorted(
        nt for nt in grammar.rules if nt not in productive
    )

    used = set()
    for nt, prods in grammar.rules.items():
        for seq, _ in prods:
            for sym in seq:
                if sym not in grammar.rules:
                    used.add(sym)
    issues["unused_terminals"] = sorted(
        t for t in grammar.terminals if t not in used
    )

    for nt, prods in grammar.rules.items():
        seen: Dict[tuple, int] = {}
        for seq, _ in prods:
            key = tuple(seq)
            if key in seen:
                issues["duplicate_productions"].append({
                    "lhs": nt,
                    "rhs": list(seq),
                    "count": seen[key] + 1,
                })
            seen[key] = seen.get(key, 0) + 1

    for nt, prods in grammar.rules.items():
        for seq, _ in prods:
            if seq and seq[0] == nt:
                issues["left_recursion"].append({"lhs": nt, "rhs": list(seq)})

    for nt, prods in grammar.rules.items():
        for seq, _ in prods:
            if seq and seq[-1] == nt:
                issues["right_recursion"].append({"lhs": nt, "rhs": list(seq)})

    for nt in grammar.rules:
        visited = set()
        stack = [nt]
        found = False
        while stack and not found:
            cur = stack.pop()
            if cur in visited:
                continue
            visited.add(cur)
            if cur in grammar.rules:
                for seq, _ in grammar.rules[cur]:
                    for sym in seq:
                        if sym == nt and cur != nt:
                            found = True
                            break
                        if sym in grammar.rules and sym not in visited:
                            stack.append(sym)
                    if found:
                        break
        if found:
            issues["circular_productions"].append({"nonterminal": nt})

    parts = []
    if issues["unreachable_nonterminals"]:
        parts.append(f"{len(issues['unreachable_nonterminals'])} unerreichbar")
    if issues["non_productive_nonterminals"]:
        parts.append(f"{len(issues['non_productive_nonterminals'])} nicht produktiv")
    if issues["unused_terminals"]:
        parts.append(f"{len(issues['unused_terminals'])} ungenutzte Terminale")
    if issues["duplicate_productions"]:
        parts.append(f"{len(issues['duplicate_productions'])} Duplikate")
    if issues["left_recursion"]:
        parts.append(f"{len(issues['left_recursion'])} Linksrekursionen")
    if issues["right_recursion"]:
        parts.append(f"{len(issues['right_recursion'])} Rechtsrekursionen")
    if issues["circular_productions"]:
        parts.append(f"{len(issues['circular_productions'])} Zyklen")
    issues["summary"] = ", ".join(parts) if parts else "konsistent"
    return issues