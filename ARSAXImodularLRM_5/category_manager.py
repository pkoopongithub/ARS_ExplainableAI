#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Kategorienkatalog-Verwaltung.

Operationen:
  - Verwendungszähler (wie oft jede Kategorie in Ketten vorkommt)
  - Ähnlichkeitssuche (potenzielle Duplikate finden)
  - Umbenennen (global)
  - Merge mit Vorschau
  - Konsistenzprüfung (Ketten vs. Katalog)
"""

from collections import Counter
from difflib import SequenceMatcher
from typing import Dict, List, Optional, Tuple


class CategoryError(Exception):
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


# ============================================================================
# KATEGORIEN-MANAGER
# ============================================================================

class CategoryManager:
    """
    Arbeitet auf einem Project (siehe project.py).

    Verwendung:
        cm = CategoryManager(project)
        counts = cm.usage_counts()
        similar = cm.find_similar("Kunde_eroeffnet_Bedarf")
        cm.rename("Kunde_eroeffnet_Bedarf", "Kunde_startet_Bedarf")
        preview = cm.merge_preview("Kunde_fragt", "Kunde_stellt_Frage")
        cm.merge("Kunde_fragt", "Kunde_stellt_Frage")
    """

    def __init__(self, project):
        self.project = project

    # ------------------------------------------------------------------
    # Verwendungszähler
    # ------------------------------------------------------------------

    def usage_counts(self) -> Dict[str, int]:
        """
        Zählt, wie oft jede Kategorie in allen Ketten vorkommt.
        Kategorien, die nur im Katalog stehen (nicht in Ketten), erscheinen
        mit 0.
        """
        counts: Counter = Counter()
        for chain in self.project.chains.values():
            for cat in chain:
                counts[cat] += 1
        for cat in self.project.established_categories:
            if cat not in counts:
                counts[cat] = 0
        return dict(counts)

    def categories_sorted(self) -> List[Tuple[str, int]]:
        """Kategorien mit Verwendungszähler, absteigend nach Häufigkeit."""
        counts = self.usage_counts()
        return sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))

    def unused_categories(self) -> List[str]:
        """Kategorien im Katalog, die in keiner Kette verwendet werden."""
        counts = self.usage_counts()
        return [c for c, n in counts.items() if n == 0]

    def orphan_categories(self) -> List[str]:
        """
        Kategorien in Ketten, die nicht im Katalog stehen.
        Sollte nicht vorkommen – falls doch, ist der Katalog inkonsistent.
        """
        catalog = set(self.project.established_categories)
        found: set = set()
        for chain in self.project.chains.values():
            for cat in chain:
                if cat not in catalog:
                    found.add(cat)
        return sorted(found)

    # ------------------------------------------------------------------
    # Ähnlichkeitssuche (potenzielle Duplikate)
    # ------------------------------------------------------------------

    def find_similar(
        self,
        reference: str,
        threshold: float = 0.65,
        max_results: int = 10,
    ) -> List[Tuple[str, float]]:
        """
        Findet Kategorien, deren Namen dem Referenznamen ähnlich sind.
        Nützlich, um Duplikate wie "Kunde_fragt" / "Kunde_fragt_nach" zu
        erkennen.

        Returns:
            Liste von (Kategorie, Ähnlichkeitswert 0.0–1.0), absteigend.
        """
        results: List[Tuple[str, float]] = []
        for cat in self.project.established_categories:
            if cat == reference:
                continue
            score = SequenceMatcher(None, reference.lower(), cat.lower()).ratio()
            if score >= threshold:
                results.append((cat, round(score, 3)))
        results.sort(key=lambda x: -x[1])
        return results[:max_results]

    def find_all_similar_pairs(
        self,
        threshold: float = 0.75,
    ) -> List[Tuple[str, str, float]]:
        """
        Findet alle Paare ähnlicher Kategorien im Katalog.
        Nützlich für einen "Dubletten prüfen"-Dialog.
        """
        cats = list(self.project.established_categories)
        pairs: List[Tuple[str, str, float]] = []
        for i in range(len(cats)):
            for j in range(i + 1, len(cats)):
                a, b = cats[i], cats[j]
                score = SequenceMatcher(None, a.lower(), b.lower()).ratio()
                if score >= threshold:
                    pairs.append((a, b, round(score, 3)))
        pairs.sort(key=lambda x: -x[2])
        return pairs

    # ------------------------------------------------------------------
    # Umbenennen
    # ------------------------------------------------------------------

    def rename(self, old: str, new: str) -> int:
        """
        Benennt eine Kategorie in Ketten und Katalog um.

        Returns:
            Anzahl geänderter Kettenpositionen.

        Raises:
            CategoryError bei ungültigem Namen oder bereits existierender
            Zielkategorie.
        """
        new = new.strip()
        if not new:
            raise CategoryError(
                what="Der neue Name ist leer.",
                why="Eine Kategorie braucht einen Namen.",
                what_to_do="Geben Sie einen Namen ein.",
            )
        if not self._is_valid_category_name(new):
            raise CategoryError(
                what=f"Der Name '{new}' enthält unerlaubte Zeichen.",
                why="Kategorienamen dürfen nur ASCII-Buchstaben, Ziffern und "
                    "Unterstriche enthalten (KEINE Umlaute, Leerzeichen, "
                    "Sonderzeichen).",
                what_to_do=(
                    "Verwenden Sie z.B. 'Kunde_fragt_Nachbarn' statt "
                    "'Kunde fragt Nachbarn'. Umlaute ersetzen: ä→ae, ö→oe, "
                    "ü→ue, ß→ss."
                ),
            )
        if old == new:
            return 0
        if new in self.project.established_categories:
            raise CategoryError(
                what=f"Die Kategorie '{new}' existiert bereits.",
                why="Beim Umbenennen darf kein Name doppelt im Katalog "
                    "vorkommen.",
                what_to_do=(
                    "Wählen Sie einen anderen Namen, oder nutzen Sie "
                    "'Kategorien zusammenführen', wenn die beiden "
                    "Kategorien dasselbe bedeuten."
                ),
            )
        count = self.project.rename_category(old, new)
        return count

    def rename_preview(self, old: str, new: str) -> Dict:
        """
        Zeigt, was ein Rename bewirken würde (ohne auszuführen).

        Returns:
            {"affected_positions": int, "affected_transcripts": [stem, ...]}
        """
        affected_transcripts: List[str] = []
        affected_positions = 0
        for stem, chain in self.project.chains.items():
            n = sum(1 for c in chain if c == old)
            if n > 0:
                affected_transcripts.append(stem)
                affected_positions += n
        return {
            "old": old,
            "new": new,
            "affected_positions": affected_positions,
            "affected_transcripts": affected_transcripts,
            "new_exists": new in self.project.established_categories,
        }

    # ------------------------------------------------------------------
    # Merge
    # ------------------------------------------------------------------

    def merge_preview(self, source: str, target: str) -> Dict:
        """
        Zeigt, was ein Merge bewirken würde (ohne auszuführen).

        Returns:
            {
              "source": str, "target": str,
              "affected_positions": int,
              "affected_transcripts": [stem, ...],
              "before_chains": {stem: [Kategorien...]},
              "after_chains":  {stem: [Kategorien...]},
            }
        """
        before: Dict[str, List[str]] = {}
        after: Dict[str, List[str]] = {}
        affected_positions = 0

        for stem, chain in self.project.chains.items():
            before_chain = list(chain)
            after_chain = [target if c == source else c for c in chain]
            if before_chain != after_chain:
                before[stem] = before_chain
                after[stem] = after_chain
                affected_positions += sum(1 for c in chain if c == source)

        return {
            "source": source,
            "target": target,
            "affected_positions": affected_positions,
            "affected_transcripts": sorted(before.keys()),
            "before_chains": before,
            "after_chains": after,
        }

    def merge(self, source: str, target: str) -> int:
        """
        Verschmilzt source in target.

        Returns:
            Anzahl geänderter Kettenpositionen.
        """
        if source == target:
            raise CategoryError(
                what="Source und Target sind identisch.",
                why="Ein Merge mit sich selbst ist nicht sinnvoll.",
                what_to_do="Wählen Sie zwei verschiedene Kategorien.",
            )
        if source not in self.project.established_categories:
            raise CategoryError(
                what=f"Kategorie '{source}' nicht im Katalog.",
                why="Nur existierende Kategorien können zusammengeführt werden.",
                what_to_do="Prüfen Sie die Schreibweise.",
            )
        if target not in self.project.established_categories:
            raise CategoryError(
                what=f"Zielkategorie '{target}' nicht im Katalog.",
                why="Die Zielkategorie muss existieren.",
                what_to_do="Wählen Sie eine existierende Zielkategorie.",
            )
        count = self.project.merge_categories(source, target)
        return count

    # ------------------------------------------------------------------
    # Konsistenzprüfung
    # ------------------------------------------------------------------

    def validate_consistency(self) -> Dict:
        """
        Prüft die Konsistenz zwischen Ketten und Katalog.

        Returns:
            {
              "orphan_categories": [in Ketten, nicht im Katalog],
              "unused_categories": [im Katalog, nicht in Ketten],
              "empty_chains":     [stems mit leerer Kette],
              "chain_lengths":    {stem: len(chain)},
              "is_consistent":    bool
            }
        """
        orphans = self.orphan_categories()
        unused = self.unused_categories()
        empty = [stem for stem, chain in self.project.chains.items() if not chain]
        lengths = {stem: len(chain) for stem, chain in self.project.chains.items()}

        return {
            "orphan_categories": orphans,
            "unused_categories": unused,
            "empty_chains": empty,
            "chain_lengths": lengths,
            "is_consistent": (
                len(orphans) == 0 and len(empty) == 0
            ),
        }

    def repair_consistency(self) -> Dict:
        """
        Repariert Inkonsistenzen:
        - Orphans werden in den Katalog aufgenommen
        - Unused bleiben im Katalog (könnten später noch verwendet werden)

        Returns:
            {"orphans_added": [str, ...]}
        """
        orphans = self.orphan_categories()
        for cat in orphans:
            self.project.register_categories([cat])
        return {"orphans_added": orphans}

    # ------------------------------------------------------------------
    # Hilfsfunktionen
    # ------------------------------------------------------------------

    @staticmethod
    def _is_valid_category_name(name: str) -> bool:
        """
        Prüft, ob ein Kategoriename gültig ist:
        - Nur ASCII-Buchstaben, Ziffern, Unterstriche
        - Mindestens 1 Zeichen
        - Keine Umlaute, keine Leerzeichen, keine Sonderzeichen
        """
        if not name:
            return False
        for c in name:
            if not (c.isascii() and (c.isalnum() or c == "_")):
                return False
        return True

    # ------------------------------------------------------------------
    # Vorschläge zur Bereinigung
    # ------------------------------------------------------------------

    def suggest_merges(self, threshold: float = 0.75) -> List[Dict]:
        """
        Liefert Merge-Vorschläge basierend auf Namensähnlichkeit.

        Returns:
            Liste von {"source", "target", "score", "affected_positions"}
        """
        counts = self.usage_counts()
        suggestions: List[Dict] = []
        for a, b, score in self.find_all_similar_pairs(threshold):
            # Häufigere Kategorie als Target vorschlagen
            if counts.get(a, 0) >= counts.get(b, 0):
                target, source = a, b
            else:
                target, source = b, a
            preview = self.merge_preview(source, target)
            suggestions.append({
                "source": source,
                "target": target,
                "score": score,
                "affected_positions": preview["affected_positions"],
            })
        return suggestions