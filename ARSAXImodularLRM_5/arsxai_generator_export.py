#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Generator-Export: erzeugt eigenständige Skripte (Python, Lisp, Scheme),
die aus einer ARSXAI-Grammatik zufällige Terminalketten generieren.

Zusätzlich: generate_from_grammar – In-Process-Generator für den Parser-Tab.
"""

import json
import random
from pathlib import Path
from typing import Dict, List, Tuple


def _normalize_grammar(
    grammar,
) -> Tuple[Dict[str, List[Tuple[List[str], float]]], str, List[str]]:
    """
    Konvertiert GrammarInducer.rules in eine JSON-freundliche Struktur.

    Returns:
        (rules, start_symbol, terminals)
        rules: {NT: [(list_of_symbols, prob), ...]}
    """
    rules: Dict[str, List[Tuple[List[str], float]]] = {}
    for nt, prods in grammar.rules.items():
        if not prods:
            continue
        normalized = []
        total = sum(p[1] for p in prods)
        for seq, prob in prods:
            w = prob / total if total > 0 else 1.0 / len(prods)
            normalized.append((list(seq), round(w, 6)))
        rules[nt] = normalized
    start = grammar.start_symbol or (list(rules.keys())[0] if rules else None)
    terminals = sorted(grammar.terminals) if hasattr(grammar, "terminals") else []
    return rules, start, terminals


def _grammar_to_python_dict(rules: Dict[str, List[Tuple[List[str], float]]]) -> str:
    lines = ["{"]
    for nt, prods in rules.items():
        lines.append(f"    {nt!r}: [")
        for seq, prob in prods:
            seq_tuple = tuple(seq)
            lines.append(f"        ({seq_tuple!r}, {prob!r}),")
        lines.append("    ],")
    lines.append("}")
    return "\n".join(lines)


def _grammar_to_lisp_alist(rules: Dict[str, List[Tuple[List[str], float]]]) -> str:
    lines = ["'("]
    for nt, prods in rules.items():
        lines.append(f'  ("{nt}"')
        for seq, prob in prods:
            seq_list = " ".join(f'"{s}"' for s in seq)
            lines.append(f'    (({seq_list}) {prob!r})')
        lines.append("  )")
    lines.append(")")
    return "\n".join(lines)


def _grammar_to_scheme_alist(rules: Dict[str, List[Tuple[List[str], float]]]) -> str:
    return _grammar_to_lisp_alist(rules)


def export_python(grammar, path: Path) -> Path:
    """Schreibt eine eigenständige Python-Generator-Datei."""
    rules, start, terminals = _normalize_grammar(grammar)
    if not rules:
        raise ValueError("Grammatik hat keine Produktionsregeln.")
    if start is None:
        raise ValueError("Grammatik hat kein Startsymbol.")

    grammar_dict = _grammar_to_python_dict(rules)

    code = (
        "#!/usr/bin/env python3\n"
        "# -*- coding: utf-8 -*-\n"
        '"""\n'
        "ARSXAI Terminalketten-Generator (Python)\n"
        "========================================\n"
        "Automatisch aus einer ARSXAI-Grammatik exportiert.\n"
        "Erzeugt zufällige Terminalketten gemäß den Produktionsregeln.\n"
        "\n"
        "Nutzung:\n"
        "    python <diese_datei>            # eine Kette\n"
        "    python <diese_datei> 20         # eine Kette mit max. Tiefe 20\n"
        "    python <diese_datei> 20 5       # fünf Ketten\n"
        '"""\n'
        "\n"
        "import random\n"
        "import sys\n"
        "\n"
        f"GRAMMAR = {grammar_dict}\n"
        "\n"
        f"START = {start!r}\n"
        f"TERMINALS = {terminals!r}\n"
        "\n"
        "\n"
        "def _is_nonterminal(sym: str) -> bool:\n"
        "    return sym in GRAMMAR\n"
        "\n"
        "\n"
        "def expand(sym: str, depth: int = 0, max_depth: int = 20) -> list:\n"
        '    """Expandiert ein Symbol rekursiv zu Terminalen."""\n'
        "    if depth >= max_depth or not _is_nonterminal(sym):\n"
        "        return [sym]\n"
        "    prods = GRAMMAR[sym]\n"
        "    if not prods:\n"
        "        return [sym]\n"
        "    weights = [p[1] for p in prods]\n"
        "    chosen = random.choices(prods, weights=weights, k=1)[0][0]\n"
        "    result = []\n"
        "    for s in chosen:\n"
        "        result.extend(expand(s, depth + 1, max_depth))\n"
        "    return result\n"
        "\n"
        "\n"
        "def generate(max_depth: int = 20) -> list:\n"
        '    """Erzeugt eine zufällige Terminalkette ab START."""\n'
        "    return expand(START, 0, max_depth)\n"
        "\n"
        "\n"
        "def main():\n"
        "    max_depth = int(sys.argv[1]) if len(sys.argv) > 1 else 20\n"
        "    n = int(sys.argv[2]) if len(sys.argv) > 2 else 1\n"
        "    for _ in range(n):\n"
        "        chain = generate(max_depth)\n"
        "        print(\" → \".join(chain))\n"
        "\n"
        "\n"
        'if __name__ == "__main__":\n'
        "    main()\n"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(code, encoding="utf-8")
    return path


def export_lisp(grammar, path: Path) -> Path:
    """Schreibt eine Common-Lisp-Generator-Datei."""
    rules, start, terminals = _normalize_grammar(grammar)
    if not rules:
        raise ValueError("Grammatik hat keine Produktionsregeln.")
    if start is None:
        raise ValueError("Grammatik hat kein Startsymbol.")

    grammar_alist = _grammar_to_lisp_alist(rules)

    code = (
        "; ARSXAI Terminalketten-Generator (Common Lisp)\n"
        "; Automatisch aus einer ARSXAI-Grammatik exportiert.\n"
        "\n"
        "(defparameter *grammar*\n"
        f"  {grammar_alist})\n"
        "\n"
        f'(defparameter *start* "{start}")\n'
        "(defparameter *max-depth* 20)\n"
        "\n"
        "(defun weighted-choice (prods)\n"
        '  "Wählt ein (sequence probability)-Paar gewichtet."\n'
        "  (let* ((total (reduce #\'+ (mapcar #\'second prods)))\n"
        "         (r (random total))\n"
        "         (cum 0))\n"
        "    (dolist (p prods)\n"
        "      (incf cum (second p))\n"
        "      (when (<= r cum) (return p)))\n"
        "    (first prods)))\n"
        "\n"
        "(defun expand (sym depth)\n"
        "  (if (or (>= depth *max-depth*)\n"
        "          (null (assoc sym *grammar* :test #\'string=)))\n"
        "      (list sym)\n"
        "      (let* ((prods (cdr (assoc sym *grammar* :test #\'string=)))\n"
        "             (chosen (weighted-choice prods)))\n"
        "        (mapcan (lambda (s) (expand s (1+ depth))) (first chosen)))))\n"
        "\n"
        "(defun generate (&optional max-depth)\n"
        "  (let ((*max-depth* (or max-depth *max-depth*)))\n"
        "    (expand *start* 0)))\n"
        "\n"
        "(defun main ()\n"
        '  (format t "~{~A~^ → ~}~%" (generate)))\n'
        "\n"
        "(main)\n"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(code, encoding="utf-8")
    return path


def export_scheme(grammar, path: Path) -> Path:
    """Schreibt eine Scheme-Generator-Datei (R7RS-kompatibel)."""
    rules, start, terminals = _normalize_grammar(grammar)
    if not rules:
        raise ValueError("Grammatik hat keine Produktionsregeln.")
    if start is None:
        raise ValueError("Grammatik hat kein Startsymbol.")

    grammar_alist = _grammar_to_scheme_alist(rules)

    code = (
        ";; ARSXAI Terminalketten-Generator (Scheme)\n"
        ";; Automatisch aus einer ARSXAI-Grammatik exportiert.\n"
        ";; R7RS-kompatibel (Guile, Chibi, Racket).\n"
        "\n"
        "(import (scheme base) (scheme write) (scheme random))\n"
        "\n"
        "(define *grammar*\n"
        f"  {grammar_alist})\n"
        "\n"
        f'(define *start* "{start}")\n'
        "(define *max-depth* 20)\n"
        "\n"
        "(define (weighted-choice prods)\n"
        "  (let* ((total (apply + (map cadr prods)))\n"
        "         (r (* (random-real) total)))\n"
        "    (let loop ((ps prods) (cum 0.0))\n"
        "      (if (null? ps)\n"
        "          (caar prods)\n"
        "          (let ((next (+ cum (cadar ps))))\n"
        "            (if (<= r next)\n"
        "                (caar ps)\n"
        "                (loop (cdr ps) next)))))))\n"
        "\n"
        "(define (lookup sym)\n"
        "  (let ((entry (assoc sym *grammar*)))\n"
        "    (and entry (cdr entry))))\n"
        "\n"
        "(define (expand sym depth)\n"
        "  (let ((prods (lookup sym)))\n"
        "    (if (or (>= depth *max-depth*) (not prods))\n"
        "        (list sym)\n"
        "        (let ((chosen (weighted-choice prods)))\n"
        "          (apply append (map (lambda (s) (expand s (+ depth 1))) chosen))))))\n"
        "\n"
        "(define (string-join lst sep)\n"
        '  (if (null? lst) ""\n'
        "      (let loop ((xs (cdr lst)) (acc (car lst)))\n"
        "        (if (null? xs) acc\n"
        "            (loop (cdr xs) (string-append acc sep (car xs)))))))\n"
        "\n"
        "(define (main)\n"
        "  (let ((chain (expand *start* 0)))\n"
        '    (display (string-join chain " → "))\n'
        "    (newline)))\n"
        "\n"
        "(main)\n"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(code, encoding="utf-8")
    return path


# ============================================================================
# In-Process-Generator (für Parser-Tab: "Kette generieren")
# ============================================================================

def generate_from_grammar(grammar, max_depth: int = 20) -> List[str]:
    """Erzeugt eine Terminalkette direkt aus GrammarInducer (ohne Export)."""
    rules, start, _ = _normalize_grammar(grammar)
    if not rules or start is None:
        return []

    def expand(sym: str, depth: int) -> List[str]:
        if depth >= max_depth or sym not in rules:
            return [sym]
        prods = rules[sym]
        if not prods:
            return [sym]
        weights = [p[1] for p in prods]
        chosen = random.choices(prods, weights=weights, k=1)[0][0]
        out: List[str] = []
        for s in chosen:
            out.extend(expand(s, depth + 1))
        return out

    return expand(start, 0)