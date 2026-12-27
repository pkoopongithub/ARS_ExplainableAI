
# ARSXAI – Handbuch für die Praxis

Eine Anleitung für Forscher:innen ohne Python-Kenntnisse.

---

## Überblick: Was die Anwendung tut

Die Anwendung unterstützt Sie bei der qualitativen Sequenzanalyse
nach der ARSXAI-Methodik:

1. Sie geben ein Transkript ein (z. B. ein Verkaufsgespräch).
2. Optional: Ein Large Reasoning Model (LRM) formuliert einen
   **globalen Rahmen** (Phase A) – Interaktionstyp, Teilnehmer,
   Abschnitte.
3. Ein LRM konstruiert für jede Äußerung **Lesarten** – was der
   Sprecher tut, nicht welche Worte er verwendet (Phase B).
4. Sie prüfen die Lesarten und bestätigen die primäre Lesart.
5. Aus den primären Lesarten entsteht eine Kette von Kategorien.
6. Die ARSXAI-Modelle induzieren daraus eine Grammatik, ein Petri-Netz,
   ein HMM und ein CRF.
7. Eine Verifikation (Phase C) vergleicht die induzierten Muster mit
   dem postulierten Rahmen.
8. Sie können die Grammatik bearbeiten (Nonterminale umbenennen,
   Produktionsregeln ändern, Transformationen anwenden).
9. Sie können die Grammatik testen (Generator → Kette → Parser →
   Ableitungsbaum).
10. Sie sehen die Ergebnisse als Text, Tabelle und Diagramm und
    exportieren sie.

Die Anwendung ersetzt **nicht** Ihre interpretative Arbeit. Sie
unterstützt Sie bei der **Strukturierung** und macht Vorschläge, die
Sie prüfen und freigeben.

---

## Schritt 1: Anwendung starten
┌─────────────────────────────────────────────────────────────┐
│ ARSXAI.bat (Windows) │
│ ARSXAI.command (macOS) │
│ ARSXAI.desktop (Linux) │
└─────────────────────────────────────────────────────────────┘



Doppelklick auf die passende Startdatei. Falls Windows beim ersten
Mal eine Meldung „Windows hat den Computer geschützt" zeigt:
„Weitere Informationen" → „Trotzdem ausführen".

Beim ersten Start erscheint ein **Assistent**:
┌─────────────────────────────────────────────────────────────┐
│ Willkommen bei ARSXAI │
│ │
│ Schritt 1: Projektordner │
│ [C:\Users\IhrName\ARSXAI-Projekte ] │
│ │
│ Schritt 2: API-Schlüssel (optional) │
│ [●●●●●●●●●●●●●●●●●●●●●●●●●●●●●●●● ] │
│ │
│ [ Abbrechen ] [ Weiter ] │
└─────────────────────────────────────────────────────────────┘



- **Projektordner**: Hier werden Ihre Projekte gespeichert.
- **API-Schlüssel**: Wenn Sie einen haben, einfügen. Sonst leer
  lassen.

Nach „Weiter" öffnet sich das **Hauptfenster** mit 13 Tabs.

---

## Schritt 2: API-Schlüssel hinterlegen

Menü **`Datei → Einstellungen → API …`**
┌─────────────────────────────────────────────────────────────┐
│ API-Schlüssel │
│ │
│ Schlüssel: [●●●●●●●●●●●●●●●●●●●●●●●●●●●●●● ] [ ] anzeigen │
│ [ ] Schlüssel auf diesem Rechner speichern │
│ │
│ Modell: [gemini-helium ▼] │
│ Base-URL: [https://generativelanguage.googleapis.com/… ] │
│ │
│ Status: ✓ Verbindung erfolgreich (Modell: gemini-helium) │
│ │
│ [ Abbrechen ] [ Testen ] [ Speichern ] │
└─────────────────────────────────────────────────────────────┘


- **Schlüssel**: Ihr API-Schlüssel (beginnt oft mit `sk-`, `AIza…`
  oder `AQ.…`).
- **Modell**: Vorschläge oder eigener Name.
- **Base-URL**: Nur ändern, wenn Sie einen anderen Anbieter nutzen.
- **Testen**: Prüft die Verbindung, bevor Sie speichern.

**Sicherheitshinweis**: Auf öffentlichen Rechnern den Haken
„Schlüssel speichern" nicht setzen.

---

## Schritt 3: Neues Projekt anlegen

Menü **`Datei → Neues Projekt …`** (Strg+N)

Wählen Sie einen Ordner. Die Anwendung legt darin an:
MeinProjekt/
├── project.json (Projektdaten – nicht direkt bearbeiten)
├── transcripts/ (Ihre Transkripte)
└── exports/ (Ihre Exporte)



**Alternativ**: `Datei → Projekt öffnen …` und den Ordner
`example_project` wählen – ein mitgeliefertes Beispielprojekt, das
ohne API-Key trainiert und erkundet werden kann.

---

## Schritt 4: Transkript eingeben

**Registerkarte 1: Transkript**

Format: Eine Zeile pro Äußerung, `Sprecher: Äußerung`.
Kommentare mit `#` am Anfang werden ignoriert, aber **erhalten**
(grau dargestellt).
┌──────────────────────────────────────────────────────────────┐
│ 1. Transkript │
├───────────────────────────────────┬──────────────────────────┤
│ Kunde: Guten Tag, ich hätte ... │ Interakt-Metadaten │
│ Berater: Gern. Welche Sorte? │ ───────────────── │
│ Kunde: Die Körnerbrötchen bitte. │ Interakt 1 / 7 │
│ ... │ ID: text1_t1 │
│ │ Kategorie: [utterance ▼]│
│ │ Sprecher: Kunde │
│ │ Start: Kunde: │
│ │ Ende: │
│ │ Ts Start: [ ] │
│ │ Ts Ende: [ ] │
│ │ ───────────────── │
│ │ (Unter-Tabs: │
│ │ Ebene 1, Merkmale, │
│ │ ARS-Annotation) │
│ │ [Verwerfen] [Übernehmen]│
└───────────────────────────────────┴──────────────────────────┘



**Aktionen**:

- **Neues Transkript**: legt ein leeres Transkript an
- **Laden (.txt/.json)**: importiert eine Datei
- **Speichern**: speichert das aktuelle Transkript (Strg+S)
- **Finden** (Strg+F): sucht im Text

**Metadaten-Panel** (rechts):

- **Auto-Populate**: Cursor auf eine Zeile setzen → Panel füllt sich
- Drei Unter-Tabs:
  - **Ebene 1**: Kategorie, Zeitmarken, Status
  - **Merkmale**: Lautstärke, Betonung, Pause, Prosodie, …
  - **ARS-Annotation**: Sequenz, Grammatik, Konfidenz (für Stufe 4)
- **„Übernehmen"** speichert die Änderungen für den aktuellen Interakt
- **„Verwerfen"** setzt das Panel auf den gespeicherten Stand zurück

**Wichtig**: Wenn Sie ein Transkript nach einer LRM-Analyse ändern,
muss die LRM-Analyse neu gestartet werden.

---

## Schritt 5: Globales Framing (Phase A) – empfohlen

**Registerkarte 2: LRM-Analyse**

Klicken Sie auf **„Zwei-Phasen-Analyse starten"**. Die Anwendung führt
Phase A aus – das LRM formuliert eine globale Einordnung als
Hypothese.

### Was in Phase A passiert

**Projekt-Ebene (`project_framing`)**, einmal pro Projekt:
┌─────────────────────────────────────────────────────────────┐
│ Global Framing (Phase A) │
│ ───────────────────────────── │
│ Projekt: sales_conversation (Konfidenz 0.92); │
│ Rollen: ['customer', 'vendor'] │
│ │
│ Transkript: (noch nicht berechnet) │
│ │
│ [ Framing-Details anzeigen ] │
└─────────────────────────────────────────────────────────────┘

text

**Transkript-Ebene (`transcript_framing`)**, einmal pro Transkript:

Die Anwendung sendet einen API-Aufruf mit dem aktuellen Transkript
und dem Projektrahmen. Der Transkriptrahmen enthält:

- Teilnehmer mit Sprecher-Labels und Turn-Indizes
- Abschnitte (welche Turns gehören zusammen?)
- Abweichungen vom Projektrahmen
- Wiederholungsmuster
- `new_customer_turns`

### Der Abweichungsdialog

Wenn der Transkriptrahmen vom Projektrahmen abweicht:
┌─────────────────────────────────────────────────────────────┐
│ Abweichung vom Projekt-Framing │
│ │
│ - no explicit greeting │
│ - two consecutive customers (Kunde 1, Kunde 2) │
│ │
│ Ja = Projekt-Framing neu (alle Transkripte neu) │
│ Nein = Abweichung dokumentieren, Rahmen behalten │
│ Abbrechen = Transkript-Framing verwerfen │
└─────────────────────────────────────────────────────────────┘

text

- **Ja**: Projektrahmen zurücksetzen (teuer)
- **Nein**: Abweichung dokumentieren (empfohlen)
- **Abbrechen**: Transkriptrahmen verwerfen

### Projekt-Framing löschen

Menü **`Analyse → Projekt-Framing löschen …`** setzt den Rahmen
zurück. Ketten und Lesarten bleiben erhalten – müssen aber neu
analysiert werden.

---

## Schritt 6: LRM-Analyse (Phase B)

### Mit Rahmen (empfohlen)

Nach Phase A läuft Phase B automatisch. Ein Fortschrittsfenster:
┌─────────────────────────────────────────────────────────────┐
│ Phase B: text1 │
│ │
│ Turn 3/7: Kunde: Die Körnerbrötchen bitte. │
│ [████████████░░░░░░░░░░░░░░░░░░] 3 / 7 │
│ [ Abbrechen ] │
└─────────────────────────────────────────────────────────────┘

text

**Abbrechen**: jederzeit möglich. Der Dialog schließt sich nach der
laufenden API-Anfrage (bis zu 60 Sekunden).

### Ohne Rahmen (nur Phase B)

Button **„LRM-Analyse starten (Phase B)"** führt nur Phase B aus –
mit Warnung, wenn kein Rahmen vorhanden ist.

---

## Schritt 7: Lesarten prüfen

Für jeden Turn sehen Sie 1–3 Lesarten. Die **primäre Lesart** ist mit
`★` markiert.

**Navigation**: Dropdown `Turn:` oder `◀ Vorheriger` / `Nächster ▶`.

**Wenn Sie eine andere Lesart für die primäre halten**:

1. Klicken Sie die gewünschte Lesart in der Liste an.
2. Klicken Sie auf **„Als primäre Lesart übernehmen"**.
3. Die Kette wird aktualisiert.

**Tipp**: Sie müssen nicht alle Turns prüfen. Prüfen Sie gezielt
jene, bei denen Sie unsicher sind.

---

## Schritt 8: Kategorien verwalten

Unten auf Registerkarte 2 sehen Sie den **Kategorienkatalog** mit
Verwendungszähler.

**Umbenennen**:

1. Kategorie in der Tabelle auswählen
2. Auf `Umbenennen` klicken
3. Neuen Namen eingeben (nur ASCII-Buchstaben, Ziffern, Unterstriche)
4. Bestätigen

Alle Vorkommen in allen Ketten werden mitgeändert.

**Zusammenführen (Merge)**: Wenn zwei Kategorien dasselbe bedeuten:

1. Quell-Kategorie auswählen
2. Auf `Zusammenführen` klicken
3. Ziel-Kategorie eingeben
4. Eine Vorschau zeigt, welche Ketten sich ändern
5. Bestätigen

---

## Schritt 9: Modelle trainieren

Klicken Sie auf **„Modelle trainieren"** (Registerkarte 2 oder Menü
`Analyse → Modelle trainieren`).

Ein Fortschrittsfenster zeigt den Fortschritt. Nach Erfolg füllen
sich die Registerkarten 3–7.

**Wichtig bei mehreren Transkripten**: Nach jeder neuen LRM-Analyse
eines weiteren Transkripts müssen Sie **erneut trainieren**.

### Verifikation (Phase C)

Nach dem Training vergleicht die Anwendung automatisch:

- Induzierte Nonterminale (aus `GrammarInducer`)
- Postulierte Abschnitte (aus `transcript_framing.sections`)

Die Statusleiste zeigt:
Training abgeschlossen. Verifikation: 3 von 4 Sections erkannt;
1 ohne Nonterminal; 2 Nonterminale ohne Section

text

Das ist ein **Audit-Signal** – keine Fehlermeldung.

---

## Schritt 10: Grammatik anzeigen und bearbeiten

### Registerkarte 3: Grammatik

Zeigt die induzierte PCFG mit Terminalen, Nonterminalen, Startsymbol,
Konfidenz und Produktionsregeln.

**Buttons**:

- **Aktualisieren** – Anzeige neu laden
- **Nonterminal umbenennen …** – Dialog mit Alt/Neu/Grund
- **Original wiederherstellen** – Re-Induktion + Operations-Reset
- **Operationen anzeigen** – Liste aller Änderungen
- **Als Textdatei exportieren** – `.txt`

### Nonterminal umbenennen
┌─────────────────────────────────────────────────────────────┐
│ Nonterminal umbenennen │
│ │
│ Alt: [P_KBBd_VBBd_2 ▼] │
│ Neu: [Bedarf ] │
│ Grund: [Bedarfsschritt zusammenfassen] │
│ │
│ [ Abbrechen ] [ Umbenennen ] │
└─────────────────────────────────────────────────────────────┘

text

Der Name wird **tief umbenannt**:
- In allen Produktionsregeln (linke und rechte Seite)
- In `start_symbol`
- In der Kompressionshistorie
- In der Muster-Liste
- In XAI-Erklärungen

### Versionierung

**Versionen-Dropdown** unter der Grammatik-Anzeige:

- `v1 – Original (0 Op.)`
- `v2 – nach Rename (3 Op.)`
- `v3 – nach Merge (5 Op.)`

**„Version speichern"** – speichert die aktuelle Operations-Liste als
Version mit Label und Beschreibung.

**„Zu Version wechseln"** – Re-Induktion + Anwendung der Version-Operations.

**„Versionen vergleichen …"** – Diff zwischen zwei Versionen.

**„Version löschen"** – entfernt eine gespeicherte Version (aktuelle
Grammatik bleibt).

### Registerkarte 11: Regeln

Tabelle aller Produktionsregeln. Aktionen:

- **Neue Regel** – Dialog (LHS + RHS + Prob + Grund)
- **Bearbeiten** – Zeile auswählen, Doppelklick oder Button
- **Löschen** – letzte Produktion einer LHS wird geschützt
- **Neues Nonterminal** – Dialog (Name + Produktionen)
- **Nonterminal löschen** – mit Referenz-Prüfung (Force-Option)
- **Startsymbol ändern** – Dropdown
- **Konsistenz prüfen** – 8 Kategorien (unerreichbar, nicht produktiv,
  Duplikate, Rekursionen, Zyklen, …)
- **Undo** – letzte Operation rückgängig

---

## Schritt 11: Transformationen (Stufe 5)

**Registerkarte 13: Transformationen**

6 Transformationen mit je eigenem Parameter-Formular:

| # | Transformation | Wirkung |
|---|---|---|
| 1 | Nonterminale zusammenführen | Zwei NT verschmelzen |
| 2 | Nonterminal aufteilen | Ein NT in mehrere aufteilen |
| 3 | Terminale abstrahieren | Terminalsequenz → neues NT |
| 4 | Sequenz generalisieren | Sequenzmuster → neues NT |
| 5 | Grammatik reduzieren | Nicht-erreichbare/nicht-produktive NT entfernen |
| 6 | Rekursionen analysieren | Nur Analyse (keine Änderung) |

**Vorschau-Prinzip**:

1. Transformation + Parameter wählen
2. **„Vorschau"** klicken → Diff wird angezeigt
3. Bei Gefallen: **„Anwenden"** → Operation wird gespeichert
4. Bei Missfallen: Parameter ändern, neue Vorschau

Die Transformation wird **auf einer Kopie** ausgeführt – erst nach
Bestätigung wird die echte Grammatik geändert.

**Beispiel: Terminale abstrahieren**
Terminalsequenz: KBBd, VBBd
Neuer NT-Name: Bedarf

Vorschau zeigt:
Zusammenfassung: 1 hinzugefügt, 3 entfernt, 1 neue Terminale

Neue Nonterminale (1):

Bedarf

Hinzugefügte Produktionen (1):

Bedarf → KBBd VBBd

Entfernte Produktionen (3):

P_... → KBBd VBBd

P_... → KBBd VBBd

...

text

---

## Schritt 12: Parser und Ableitungsbaum (Stufe 4)

**Registerkarte 10: Parser**
┌─────────────────────────────────────────────────────────────┐
│ Kette: [KBBd → VBBd → KBA ] [Parsen] │
│ [Aus Grammatik generieren] [Leeren] │
│ │
│ [Baum Top-down] [Baum Bottom-up] │
├─────────────────────────────────────────────────────────────┤
│ Eingabe: KBBd → VBBd → KBA │
│ Token: 3 │
│ Ergebnis: ✓ ERKANNT │
│ │
│ Ableitungsbaum (Top-down): │
│ │
│ P_Bedarf_KBA_3 │
│ ├── P_Bedarf_2 │
│ │ ├── KBBd │
│ │ └── VBBd │
│ └── KBA │
└─────────────────────────────────────────────────────────────┘

text

**Buttons**:

- **Parsen** – prüft die Kette, zeigt Top-down-Baum
- **Aus Grammatik generieren** – erzeugt zufällige Kette
- **Baum Top-down** – Wurzel oben (Voreinstellung)
- **Baum Bottom-up** – Blätter zuerst, Wurzel zuletzt
- **Leeren** – Eingabe und Ausgabe löschen

### Testkreislauf

1. Registerkarte 10 → **„Aus Grammatik generieren"** → Kette erscheint
2. **„Parsen"** → `✓ ERKANNT` + Baum
3. Kette verändern (Symbol austauschen) → **„Parsen"** → `✗ NICHT ERKANNT`
4. **„Baum Bottom-up"** → andere Darstellung

---

## Schritt 13: Generator-Export (Stufe a)

Menü **`Datei → Exportieren → Generator → Python / Common Lisp / Scheme`**

Erzeugt eine eigenständige Datei, die ohne die Anwendung läuft und
zufällige Terminalketten gemäß der Grammatik generiert.

**Beispiel Python-Generator**:

```python
#!/usr/bin/env python3
import random
import sys

GRAMMAR = {
    'P_Bedarf_KBA_3': [(('P_Bedarf_2', 'KBA'), 1.0)],
    ...
}
START = 'P_Bedarf_KBA_3'

def generate(max_depth=20):
    ...

if __name__ == "__main__":
    print(" → ".join(generate()))
Nutzung:

cmd
python generator.py              # eine Kette
python generator.py 20 5         # fünf Ketten
Testkreislauf: Generierte Kette → in Parser-Tab einfügen → ✓ ERKANNT.

Schritt 14: Interakte-Übersicht (Stufe 3)
Registerkarte 12: Interakte

text
┌─────────────────────────────────────────────────────────────┐
│  Transkript: [text1         ▼]  [Aktualisieren]             │
├────┬──────────┬──────────┬───────────┬──────┬───────┬───────┤
│ Nr │ ID       │ Sprecher │ Kategorie │ Text │ Komm. │ Bearb.│
├────┼──────────┼──────────┼───────────┼──────┼───────┼───────┤
│ 1  │ text1_t1 │ Kunde    │ utterance │ Guten│ none  │ orig. │
│ 2  │ text1_t2 │ Berater  │ utterance │ Gern.│ none  │ orig. │
│ ...                                                         │
└────┴──────────┴──────────┴───────────┴──────┴───────┴───────┘
Doppelklick auf eine Zeile → springt in Registerkarte 1

Cursor auf den entsprechenden Turn, Panel zeigt Metadaten

Verwendung: Übersicht für Massenbearbeitung. Für schnelle
Einzelbearbeitung ist das Panel in Registerkarte 1 besser.

Schritt 15: Ergebnisse ansehen und exportieren
Registerkarte 4: Muster
Tabelle der erkannten Muster:

Nonterminal	Sequenz	Vorkommen	Häufigkeit	Begründung
P_...	KBBd → VBBd	3	100,0 %	Die Zweierfolge …
P_...	Berater_nennt_Preis → Kunde_zahlt	3	100,0 %	…
Häufigkeit = Anteil der Ketten mit diesem Muster (0–100 %).

Registerkarte 5: XAI-Erklärungen
Symbol oder Sequenz eingeben, Erklärung abrufen. Mit „Alle Modelle"
erscheint ein Vergleich über alle trainierten Modelle.

Registerkarte 6: Modelle
Detailansichten: Petri-Netz, HMM, CRF, ARS 2.0 (je in eigenem
Unter-Tab).

Registerkarte 7: Visualisierung
Grammatikhierarchie zeichnen – Netzdiagramm

Musterhäufigkeiten zeichnen – Balkendiagramm

Registerkarte 8: Statistiken
Daten- und Modellkennzahlen.

Registerkarte 9: Export
Vier Formate:

JSON: maschinenlesbar

HTML-Bericht: Weitergabe an Kolleg:innen

LaTeX: für Publikationen

Projekt als ZIP: vollständige Weitergabe

Häufige Fragen
Kann ich ohne API-Schlüssel arbeiten?
Ja – für Beispielprojekte, gespeicherte Ketten, Training, Grammatik,
Muster, XAI, Visualisierung, Export, Metadaten, Grammatik-Editor,
Parser, Generator, Transformationen. Nur neue LRM-Analysen
brauchen einen Schlüssel.

Was ist der Unterschied zwischen „Zwei-Phasen-Analyse" und „LRM-Analyse"?
Zwei-Phasen-Analyse: Phase A (globales Framing) + Phase B
(Turn-für-Turn mit Rahmen). Empfohlen.

LRM-Analyse (Phase B): nur Phase B, ohne Rahmen.

Kann ich mehrere Transkripte in einem Projekt haben?
Ja. Die Grammatik wird über alle Ketten gemeinsam induziert.
Nach jeder neuen Analyse erneut trainieren.

Was passiert, wenn ich ein Transkript ändere?
Die Kette dieses Transkripts wird zurückgesetzt. Die Metadaten werden
reconciled (Text geändert → editing_status = corrected, Zeile
eingefügt → editing_status = extended). Die LRM-Analyse muss neu
gestartet werden.

Was mache ich, wenn das Framing falsch ist?
Menü Analyse → Projekt-Framing löschen … → bestätigen → neue
Zwei-Phasen-Analyse starten.

Wie kann ich die Grammatik zurücksetzen?
Registerkarte 3 → „Original wiederherstellen". Alle Operationen
werden zurückgenommen, die Grammatik neu induziert. Versionen bleiben
erhalten.

Wie kann ich eine bestimmte Grammatik-Version wiederherstellen?
Registerkarte 3 → Version im Dropdown auswählen → „Zu Version
wechseln". Die Grammatik wird neu induziert und die Operations der
Version angewandt.

Was passiert bei einer Transformation?
Die Transformation wird auf einer Kopie ausgeführt und als Diff
angezeigt. Erst nach „Anwenden" wird die echte Grammatik geändert und
die Operation gespeichert. Die Transformation ist rückrollbar über
Registerkarte 11 → Undo oder Registerkarte 3 → Original
wiederherstellen.

Wie kann ich die Grammatik testen?
Registerkarte 10 → „Aus Grammatik generieren" → „Parsen" →
✓ ERKANNT + Baum. Oder: Generator exportieren und lokal ausführen,
dann Kette in Parser-Tab einfügen.

Wo sind meine Daten?
Projekte: in dem Ordner, den Sie beim Anlegen gewählt haben

Konfiguration (API-Key, Modell):

Windows: %APPDATA%\ARSXAI\config.json

macOS: ~/Library/Application Support/ARSXAI/config.json

Linux: ~/.config/arsxai/config.json

Exporte: im Unterordner exports/ des Projekts

Was mache ich bei einem Absturz?
Beim nächsten Start prüft die Anwendung, ob eine .autosave-Datei im
Projektordner liegt, und bietet die Wiederherstellung an.

Die Anwendung friert ein – was tun?
Sollte nicht passieren (alle langen Operationen laufen in Threads).
Falls doch: warten Sie einige Sekunden. Bei dauerhaftem Einfrieren:
Anwendung schließen, neu starten. Das Projekt wurde automatisch
gespeichert.

Was bedeutet „Frozen Corpus Framing"?
Der Projektrahmen wird einmal aus den ersten Transkripten
abgeleitet und eingefroren. Er gilt als methodologische
Verpflichtung. Wenn ein neues Transkript abweicht, wird das
dokumentiert, nicht normalisiert.

Tastaturkürzel
Kürzel	Aktion
Strg+N	Neues Projekt
Strg+O	Projekt öffnen
Strg+S	Projekt speichern
Strg+Z / Strg+Y	Undo / Redo im Transkript-Editor
Strg+F	Suchen im Transkript-Editor
F1	Schnellstart
Was die Anwendung nicht kann (bewusst)
Keine echte .exe/.app-Paketierung (mit pyinstaller nachholbar)

Keine automatische Auflösung menschlicher Kodier-Dissense (nur
Messung via Cohen's Kappa)

Keine Verifikation des LRM-Reasoning-Trace (nur Protokollierung)

Keine Operationalisierung der NIST-XAI-Kriterien über Protokollierung
hinaus

Keine CNF/GNF-Normalisierung (Ausblick)