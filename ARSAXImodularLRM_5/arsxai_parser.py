#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Earley-Parser + Top-down-Baum-Parser für die induzierte ARSXAI-Grammatik.

Enthält:
- parse_chain_string        : String → Tokenliste
- earley_parse              : Nur Akzeptanz (bool)
- parse_with_tree           : Top-down Backtracking + Baum
- tree_to_ascii_top_down    : ASCII-Darstellung (Wurzel oben)
- tree_to_ascii_bottom_up   : ASCII-Darstellung (Blätter zuerst)
- parse_with_diagnostics    : Bequeme Fassung (String → Dict)
"""

import re
from typing import Any, Dict, List, Optional, Tuple


# ============================================================================
# HILFSFUNKTIONEN
# ============================================================================

def _normalize_rules(grammar) -> Dict[str, List[Tuple[List[str], float]]]:
    rules: Dict[str, List[Tuple[List[str], float]]] = {}
    for nt, prods in grammar.rules.items():
        if not prods:
            continue
        rules[nt] = [(list(seq), prob) for seq, prob in prods]
    return rules


def parse_chain_string(chain_str: str) -> List[str]:
    if not chain_str or not chain_str.strip():
        return []
    tokens = re.split(r"\s*(?:→|->|,|;|\|)\s*", chain_str.strip())
    return [t for t in tokens if t]


# ============================================================================
# EARLEY-PARSER (nur Akzeptanz)
# ============================================================================

def earley_parse(grammar, tokens: List[str]) -> Tuple[bool, List[str]]:
    trace: List[str] = []
    rules = _normalize_rules(grammar)
    start = grammar.start_symbol

    if not rules:
        trace.append("Grammatik hat keine Produktionsregeln.")
        return False, trace
    if start is None:
        trace.append("Grammatik hat kein Startsymbol.")
        return False, trace
    if start not in rules:
        trace.append(f"Startsymbol '{start}' hat keine Produktionen.")
        return False, trace
    if not tokens:
        trace.append("Leere Tokenliste.")
        return False, trace

    n = len(tokens)
    chart: List[set] = [set() for _ in range(n + 1)]
    for prod, _ in rules[start]:
        chart[0].add((start, tuple(prod), 0, 0))

    for i in range(n + 1):
        changed = True
        while changed:
            changed = False
            for item in list(chart[i]):
                lhs, rhs, dot, origin = item
                if dot < len(rhs):
                    sym = rhs[dot]
                    if sym in rules:
                        for prod, _ in rules[sym]:
                            new_item = (sym, tuple(prod), 0, i)
                            if new_item not in chart[i]:
                                chart[i].add(new_item)
                                changed = True
                    else:
                        if i < n and tokens[i] == sym:
                            new_item = (lhs, rhs, dot + 1, origin)
                            if new_item not in chart[i + 1]:
                                chart[i + 1].add(new_item)
                                changed = True
                else:
                    for item2 in list(chart[origin]):
                        lhs2, rhs2, dot2, origin2 = item2
                        if dot2 < len(rhs2) and rhs2[dot2] == lhs:
                            new_item = (lhs2, rhs2, dot2 + 1, origin2)
                            if new_item not in chart[i]:
                                chart[i].add(new_item)
                                changed = True

    accepted = any(
        (start, tuple(prod), len(prod), 0) in chart[n]
        for prod, _ in rules[start]
    )

    trace.append(f"Eingabe: {n} Token(s)")
    trace.append(f"Chart-Größen: {[len(c) for c in chart]}")
    if accepted:
        trace.append("Ergebnis: ERKANNT")
    else:
        first_empty = None
        for i in range(n + 1):
            if not chart[i]:
                first_empty = i
                break
        if first_empty is not None:
            trace.append(
                f"Ergebnis: NICHT ERKANNT (Chart leer ab Position {first_empty})"
            )
            if 0 < first_empty <= n:
                trace.append(
                    f"Letztes verarbeitetes Token: '{tokens[first_empty - 1]}' "
                    f"(Position {first_empty})"
                )
        else:
            trace.append("Ergebnis: NICHT ERKANNT (Kette nicht ableitbar)")

    return accepted, trace


# ============================================================================
# TOP-DOWN-BAUM-PARSER
# ============================================================================

def parse_with_tree(grammar, chain_str: str) -> Dict[str, Any]:
    """
    Top-down Backtracking mit Memoization. Liefert einen Ableitungsbaum.

    Returns:
        {
          "ok": bool,
          "tokens": [str, ...],
          "n_tokens": int,
          "tree": {...} | None,
          "trace": [str, ...]
        }

    Baumstruktur:
        {
          "symbol": "P_...",
          "type": "nonterminal",
          "production": ["KBBd", "VBBd"],
          "children": [
            {"symbol": "KBBd", "type": "terminal"},
            {"symbol": "VBBd", "type": "terminal"}
          ]
        }
    """
    tokens = parse_chain_string(chain_str)
    trace: List[str] = []

    if not tokens:
        return {"ok": False, "tokens": [], "n_tokens": 0, "tree": None,
                "trace": ["Leere Tokenliste."]}

    rules = _normalize_rules(grammar)
    start = grammar.start_symbol

    if not rules or start is None or start not in rules:
        return {"ok": False, "tokens": tokens, "n_tokens": len(tokens),
                "tree": None, "trace": ["Grammatik unvollständig."]}

    n = len(tokens)
    memo: Dict[Tuple[str, int, int], bool] = {}
    in_progress: set = set()

    def match_rhs(rhs: List[str], i: int, j: int) -> Optional[List[Tuple]]:
        if not rhs:
            return [] if i == j else None
        first = rhs[0]
        if len(rhs) == 1:
            if first in rules:
                if can_derive(first, i, j):
                    return [("NT", first, i, j)]
                return None
            else:
                if j == i + 1 and tokens[i] == first:
                    return [("TERM", first, i, j)]
                return None
        # len(rhs) >= 2
        if first not in rules:
            if i < j and tokens[i] == first:
                rest = match_rhs(rhs[1:], i + 1, j)
                if rest is not None:
                    return [("TERM", first, i, i + 1)] + rest
            return None
        # first ist Nonterminal
        max_split = j - (len(rhs) - 1)
        for split in range(i + 1, max_split + 1):
            if can_derive(first, i, split):
                rest = match_rhs(rhs[1:], split, j)
                if rest is not None:
                    return [("NT", first, i, split)] + rest
        return None

    def can_derive(nt: str, i: int, j: int) -> bool:
        key = (nt, i, j)
        if key in memo:
            return memo[key]
        if key in in_progress:
            return False
        in_progress.add(key)
        for seq, _ in rules[nt]:
            if match_rhs(seq, i, j) is not None:
                memo[key] = True
                in_progress.discard(key)
                return True
        memo[key] = False
        in_progress.discard(key)
        return False

    if not can_derive(start, 0, n):
        trace.append("Kein Ableitungsbaum gefunden.")
        return {"ok": False, "tokens": tokens, "n_tokens": n,
                "tree": None, "trace": trace}

    def build(nt: str, i: int, j: int) -> Optional[Dict[str, Any]]:
        for seq, _ in rules[nt]:
            parts = match_rhs(seq, i, j)
            if parts is not None:
                children = []
                for p in parts:
                    if p[0] == "TERM":
                        children.append({"symbol": p[1], "type": "terminal"})
                    else:
                        sub = build(p[1], p[2], p[3])
                        if sub is not None:
                            children.append(sub)
                return {
                    "symbol": nt,
                    "type": "nonterminal",
                    "production": list(seq),
                    "children": children,
                }
        return None

    tree = build(start, 0, n)
    if tree is None:
        trace.append("Baum konnte nicht rekonstruiert werden.")
        return {"ok": False, "tokens": tokens, "n_tokens": n,
                "tree": None, "trace": trace}

    trace.append(f"Baum rekonstruiert ({n} Token).")
    return {"ok": True, "tokens": tokens, "n_tokens": n,
            "tree": tree, "trace": trace}


# ============================================================================
# ASCII-DARSTELLUNG
# ============================================================================

def tree_to_ascii_top_down(tree: Optional[Dict]) -> str:
    """Top-down: Wurzel oben, Kinder darunter."""
    if tree is None:
        return "(kein Baum)"

    lines: List[str] = []

    def visit(node: Dict, prefix: str, is_last: bool, is_root: bool):
        if is_root:
            lines.append(node["symbol"])
        else:
            connector = "└── " if is_last else "├── "
            lines.append(prefix + connector + node["symbol"])
        children = node.get("children", [])
        new_prefix = prefix + ("    " if is_last else "│   ") if not is_root else ""
        for i, child in enumerate(children):
            visit(child, new_prefix, i == len(children) - 1, False)

    visit(tree, "", True, True)
    return "\n".join(lines)


def tree_to_ascii_bottom_up(tree: Optional[Dict]) -> str:
    """Bottom-up: Blätter zuerst, Wurzel zuletzt."""
    if tree is None:
        return "(kein Baum)"

    lines: List[str] = []

    def visit(node: Dict, depth: int):
        for child in node.get("children", []):
            visit(child, depth + 1)
        indent = "  " * depth
        lines.append(f"{indent}{node['symbol']}")

    visit(tree, 0)
    return "\n".join(lines)


def tree_to_dict(tree: Optional[Dict]) -> Optional[Dict]:
    """JSON-freundliche Kopie (für Export)."""
    if tree is None:
        return None
    return {
        "symbol": tree["symbol"],
        "type": tree["type"],
        "production": tree.get("production", []),
        "children": [tree_to_dict(c) for c in tree.get("children", [])],
    }


# ============================================================================
# BEQUEME FASSUNG
# ============================================================================

def parse_with_diagnostics(grammar, chain_str: str) -> Dict[str, Any]:
    """String → Tokens → Earley-Parse → Dict."""
    tokens = parse_chain_string(chain_str)
    ok, trace = earley_parse(grammar, tokens)
    return {
        "ok": ok,
        "tokens": tokens,
        "n_tokens": len(tokens),
        "trace": trace,
    }