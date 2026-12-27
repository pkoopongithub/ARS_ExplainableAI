# ARSXAI – Qualitative Sequenzanalyse mit Explainable AI und LRM-Unterstützung

Eine Desktop-Anwendung für qualitative Sozialforscher:innen. Keine
Python-Kenntnisse erforderlich. Kein Terminal. Keine Umgebungsvariablen.

Die Anwendung unterstützt den Arbeitsablauf:

1. Transkript eingeben oder importieren (mit Kommentaren und Metadaten)
2. Optional: Globales Framing (Phase A) berechnen lassen
3. Ein Large Reasoning Model (LRM) konstruiert Lesarten pro Turn (Phase B)
4. Lesarten prüfen, Kategorien verwalten, Modelle trainieren
5. Verifikation (Phase C) gegen das Framing
6. Grammatik anzeigen und bearbeiten (Nonterminale, Produktionsregeln,
   Transformationen, Versionierung)
7. Testkreislauf: Generator → Parser → Ableitungsbaum
8. Ergebnisse einsehen, visualisieren, exportieren

Die Anwendung ersetzt **nicht** die interpretative Arbeit. Sie
unterstützt die Strukturierung und macht Vorschläge, die der/die
Forscher:in prüft und freigibt.

---

## 1. Schnellstart

### Voraussetzungen

| Komponente | Mindestversion | Installation |
|---|---|---|
| Python | 3.8 | https://www.python.org/downloads/ |
| numpy | aktuell | `pip install numpy` |
| matplotlib | aktuell | `pip install matplotlib` |
| tkinter | bei Python dabei (Windows/macOS); Linux: `apt install python3-tk` | – |

Optional (schalten weitere Modelle frei):

| Paket | Modell | Installation |
|---|---|---|
| `networkx` | Petri-Netz | `pip install networkx` |
| `hmmlearn` | HMM | `pip install hmmlearn` |
| `sklearn-crfsuite` | CRF | `pip install sklearn-crfsuite` |
| `seaborn` | (wird von ARSXAI.py importiert) | `pip install seaborn` |

Fehlende optionale Pakete führen zu **keinem Fehler**: Die Anwendung
zeigt im Modulstatus, welche Funktionen deaktiviert sind.

### API-Schlüssel

Für neue LRM-Analysen brauchen Sie einen API-Schlüssel eines
OpenAI-kompatiblen Anbieters (Google Gemini über den
OpenAI-kompatiblen Endpunkt, Groq, OpenRouter, OpenAI oder ein lokal
gehostetes Modell). Der Schlüssel wird **nur über einen Dialog**
eingegeben und in einer plattformspezifischen Konfigurationsdatei
gespeichert – nicht in Umgebungsvariablen.

Ohne Schlüssel können Sie:
- Beispielprojekte öffnen
- Gespeicherte Ketten neu trainieren
- Grammatik, Muster, XAI-Erklärungen, Visualisierungen einsehen
- Metadaten und Kommentare bearbeiten
- Grammatik-Editor, Parser, Generator, Transformationen nutzen
- Exportieren

Ohne Schlüssel können Sie **nicht**: neue LRM-Analysen starten.

### Anwendung starten

- **Windows**: Doppelklick auf `ARSXAI.bat`
- **macOS**: Doppelklick auf `ARSXAI.command` (beim ersten Mal Rechtsklick → Öffnen)
- **Linux**: Doppelklick auf `ARSXAI.desktop` (nach Anpassung des Pfads und Kopie nach `~/.local/share/applications/`)

Beim ersten Start erscheint ein Assistent:
1. Projektordner wählen (Vorschlag: `~/ARSXAI-Projekte`)
2. API-Schlüssel eingeben (optional – kann später nachgeholt werden)

Danach öffnet sich das Hauptfenster. Falls ein Beispielprojekt
mitgeliefert wurde, wird es automatisch geladen und trainiert –
**ohne API-Schlüssel**.

---

## 2. Die 13 Tabs

Die Anwendung hat 13 Registerkarten, die dem Arbeitsablauf folgen.

### 1. Transkript (Editor + Metadaten-Panel)

- Format: `Sprecher: Äußerung` pro Zeile
- Kommentare mit `#` werden grau dargestellt und **bleiben erhalten**
- Rechtes Panel: Interakt-Metadaten (Ebene 1, Merkmale, ARS-Annotation)
- Auto-Populate: Cursor-Wechsel lädt den zugehörigen Interakt ins Panel
- „Übernehmen" / „Verwerfen" pro Interakt

### 2. LRM-Analyse

- Button **„Zwei-Phasen-Analyse starten"** (empfohlen)
- Button **„LRM-Analyse starten (Phase B)"** (nur Phase B, ohne Rahmen)
- Panel **„Global Framing"** zeigt Projekt- und Transkript-Rahmen
- Lesarten pro Turn, primäre Lesart änderbar
- Kategorienkatalog mit Verwendungszähler, Umbenennen, Merge
- Button **„Modelle trainieren"**

### 3. Grammatik

- Anzeige der induzierten PCFG
- **Nonterminal umbenennen** (Dialog)
- **Original wiederherstellen** (Re-Induktion + Operations-Reset)
- **Operationen anzeigen** (Liste aller Änderungen)
- **Versionen**: Dropdown, „Version speichern", „Zu Version wechseln",
  „Versionen vergleichen", „Version löschen"
- **Als Textdatei exportieren**

### 4. Muster

- Tabelle der erkannten Nonterminale
- Spalten: Name, Sequenz, Vorkommen, Häufigkeit, Begründung
- Häufigkeit = Anteil der Ketten mit diesem Muster (0–100 %)

### 5. XAI-Erklärungen

- Symbol eingeben → Erklärung aus der Grammatik
- Sequenz eingeben → hierarchische Erklärung
- „Alle Modelle" → Vergleich über ARS 3.0, ARS 2.0, HMM

### 6. Modelle

- Detailansichten: Petri-Netz, HMM, CRF, ARS 2.0
- Jedes Modell in eigenem Unter-Tab

### 7. Visualisierung

- Grammatikhierarchie (Netzdiagramm)
- Musterhäufigkeiten (Balkendiagramm)
- Eingebettete matplotlib-Figuren (keine Popups)

### 8. Statistiken

- Daten- und Modellkennzahlen
- Kettenlängen, Kategorienhäufigkeiten
- Grammatik-Konfidenz

### 9. Export

- JSON (maschinenlesbar)
- HTML-Bericht (für Weitergabe)
- LaTeX (für Publikationen)
- Projekt als ZIP (vollständige Weitergabe)

### 10. Parser

- Terminalkette eingeben (oder generieren)
- **Parsen** → `✓ ERKANNT` / `✗ NICHT ERKANNT` + Diagnose
- **Ableitungsbaum Top-down** (Wurzel oben, Voreinstellung)
- **Ableitungsbaum Bottom-up** (Blätter zuerst)
- **Aus Grammatik generieren** → Kette erzeugen

### 11. Regeln

- Produktionsregeln als Tabelle
- **Neue Regel**, **Bearbeiten**, **Löschen**
- **Neues Nonterminal**, **Nonterminal löschen**
- **Startsymbol ändern**
- **Konsistenz prüfen** (8 Kategorien)
- **Undo** (letzte Operation)

### 12. Interakte

- Tabelle aller Turns mit Metadaten
- Doppelklick → springt in den Transkript-Editor (Tab 1)
- Übersicht für Massenbearbeitung

### 13. Transformationen

- 6 Transformationen mit eigenem Parameter-Formular
- Vorschau-Prinzip (Diff auf Kopie)
- **Anwenden** speichert als Operation (rückrollbar)

| Transformation | Wirkung |
|---|---|
| Nonterminale zusammenführen | Zwei NT verschmelzen, Referenzen umschreiben |
| Nonterminal aufteilen | Ein NT in mehrere aufteilen |
| Terminale abstrahieren | Terminalsequenz → neues NT |
| Sequenz generalisieren | Sequenzmuster → neues NT |
| Grammatik reduzieren | Nicht-erreichbare/nicht-produktive NT entfernen |
| Rekursionen analysieren | Nur Analyse (keine Änderung) |

---

## 3. Zwei-Phasen-Architektur

Die Anwendung implementiert eine **Zwei-Phasen-Architektur** mit
Verifikation (Phase C).

### Phase A – Global Framing (mit API)

**Projekt-Ebene (`project_framing`)**, einmal pro Projekt:
- Interaktionstyp (Verkaufsgespräch, Polizeikontrolle, …)
- Allgemeine Rollen (Kunde, Berater, …)
- Alternation, Interaktionsmodus
- Erwartete Abschnitte, Wiederholungsmuster

**Transkript-Ebene (`transcript_framing[stem]`)**, einmal pro Transkript:
- Konkrete Teilnehmer mit Turn-Indizes
- Abschnitte (welche Turns gehören zusammen?)
- Abweichungen vom Projekt-Framing
- `new_customer_turns`

### Phase B – Sequenzielle Analyse (mit API)

Jeder Turn wird streng sequenziell analysiert – mit dem fixierten
Rahmen als Kontext. Der System-Prompt verbietet Vorgriffe auf spätere
Äußerungen.

### Phase C – Verifikation (ohne API)

Nach dem Training vergleicht die Anwendung:
- Induzierte Nonterminale (aus `GrammarInducer`)
- Postulierte Abschnitte (aus `transcript_framing.sections`)

Audit-Signal: Übereinstimmung zwischen postulierter und induzierter
Struktur.

### Strategie A: Frozen Corpus Framing

Der `project_framing` wird **einmal** abgeleitet und **eingefroren**.
Bei einem neuen Transkript:

- Das `transcript_framing` wird neu berechnet (1 API-Aufruf)
- Bei Abweichung: Dialog *Beibehalten / Projekt-Framing ändern /
  Abbrechen*
- „Projekt-Framing ändern" setzt den Rahmen zurück → alle Transkripte
  müssen neu analysiert werden

Menü **`Analyse → Projekt-Framing löschen …`** setzt den Rahmen zurück.

---

## 4. Dateiliste

### Kern (unverändert aus dem ARSXAI-Forschungsprogramm)

| Datei | Zweck |
|---|---|
| `ARSXAI.py` | Kern: GrammarInducer, Petri, HMM, CRF, ARS 2.0, Explainer, Exporter |
| `__init__.py` | Paket-Init |
| `arsxai_ext_depth.py` | optional: DepthBoundedGrammarInducer |
| `arsxai_ext_mdl.py` | optional: MDLGrammarInducer, MDLOptimizer |

### Anwendung – Start und GUI

| Datei | Zweck |
|---|---|
| `arsxai_app.py` | Einstiegspunkt; Assistent beim ersten Start |
| `arsxai_gui.py` | Hauptfenster: Menü, Toolbar, 13 Tabs, Statusleiste |

### Anwendung – Tabs

| Datei | Zweck |
|---|---|
| `arsxai_tab_transcript.py` | Tab 1: Editor + Metadaten-Panel |
| `arsxai_tab_lrm.py` | Tab 2: LRM-Analyse, Kategorien, Training |
| `arsxai_tab_grammar.py` | Tab 3: Grammatik, Versionierung |
| `arsxai_tab_patterns.py` | Tab 4: Muster-Tabelle |
| `arsxai_tab_xai.py` | Tab 5: XAI-Erklärungen |
| `arsxai_tab_models.py` | Tab 6: Modelle (Petri, HMM, CRF, ARS 2.0) |
| `arsxai_tab_visualize.py` | Tab 7: Visualisierung |
| `arsxai_tab_stats.py` | Tab 8: Statistiken |
| `arsxai_tab_export.py` | Tab 9: Export |
| `arsxai_tab_parser.py` | Tab 10: Parser + Ableitungsbaum |
| `arsxai_tab_rules.py` | Tab 11: Produktionsregeln bearbeiten |
| `arsxai_tab_interacts.py` | Tab 12: Interakt-Übersicht |
| `arsxai_tab_transforms.py` | Tab 13: Transformationen |

### Anwendung – Module

| Datei | Zweck |
|---|---|
| `config.py` | Konfigurationsverwaltung |
| `transcript_io.py` | Transkript-Laden/Speichern (mit Kommentaren) |
| `project.py` | Projektzustand, Autosave, Versionen, Operationen |
| `lrm_client.py` | HTTP-Client für OpenAI-kompatible Endpunkte |
| `category_manager.py` | Kategorienkatalog, Rename, Merge |
| `arsxai_wrapper.py` | Wrapper um ARSXAI-Klassen |
| `arsxai_dialogs.py` | Dialoge: API-Key, Fortschritt, Fehler, Merge |
| `arsxai_threads.py` | Worker-Threads (LRM, Framing, Training) |
| `system_prompts.py` | System-Prompts (Phase A, Phase B) |
| `interakt_metadata.py` | Interakt-Metadaten: Schema, Migration, Abgleich |
| `arsxai_parser.py` | Earley-Parser + Top-down-Baum-Parser |
| `arsxai_generator_export.py` | Generator-Export (Python, Lisp, Scheme) |
| `arsxai_grammar_editor.py` | Operationen auf Nonterminalen/Regeln |
| `arsxai_grammar_transforms.py` | 6 Transformationen (Stufe 5) |

### Startdateien und Dokumentation

| Datei | Zweck |
|---|---|
| `ARSXAI.bat` | Windows-Start (pythonw, kein Terminal) |
| `ARSXAI.command` | macOS-Start |
| `ARSXAI.desktop` | Linux-Start |
| `README.md` | Diese Datei |
| `HANDBUCH.md` | Praxis-Anleitung (10 Schritte) |
| `config.json.example` | Konfigurationsvorlage |

### Beispielprojekt
example_project/
├── project.json
└── transcripts/
├── text1.txt
├── text2.txt
└── text3.txt



---

## 5. Datenstruktur `project.json`

```json
{
  "schema_version": 2,
  "name": "MeinProjekt",
  "transcripts": { "text1": [...] },
  "transcript_metadata": { "text1": [...] },
  "transcript_comments": { "text1": [...] },
  "chains": { "text1": ["KBBd", "VBBd", ...] },
  "readings_log": { "text1": [...] },
  "established_categories": ["KBBd", ...],
  "last_training": { "grammar": {...}, ... },
  "project_framing": { ... },
  "transcript_framings": { "text1": { ... } },
  "framing_verified": true,
  "project_framing_frozen": true,
  "grammar_operations": [ ... ],
  "grammar_versions": [ ... ]
}
Wichtige Felder
Feld	Zweck
transcripts	Turns (Sprecher, Äußerung) – kompakt
transcript_metadata	Interakt-Metadaten (Ebene 1, 1b, 2/3)
transcript_comments	Kommentare (mit Position)
chains	Primäre Kategorie pro Turn
readings_log	Volle Lesarten (mit Reasoning, Falsifikation)
grammar_operations	Alle Grammatik-Änderungen (Stufe 2 + 5)
grammar_versions	Explizit gespeicherte Versionen (Stufe 4)
project_framing	Globales Framing (Ebene A)
transcript_framings	Pro Transkript (Ebene B)
Alle neuen Felder sind optional. Alte Projekte (Schema 1 oder 2
ohne Metadaten) werden beim Öffnen lazy migriert.

6. Konfiguration und Speicherung
Projekte: in einem vom Nutzer gewählten Ordner mit
project.json, transcripts/, exports/.

Konfiguration (API-Key, Modell, Base-URL, letzte Projekte):

Betriebssystem	Speicherort
Windows	%APPDATA%\ARSXAI\config.json
macOS	~/Library/Application Support/ARSXAI/config.json
Linux	~/.config/arsxai/config.json
Der API-Schlüssel wird nicht im Projektordner gespeichert.

Datenschutz: API-Aufrufe gehen nur an den konfigurierten Anbieter.
Alle anderen Funktionen laufen lokal und offline. Keine
Telemetrie, keine Update-Prüfung.

7. Unterstützte API-Anbieter
Anbieter	Base-URL	Modell-Beispiel
OpenAI	https://api.openai.com/v1/chat/completions	gpt-4o-mini
Google Gemini (OpenAI-kompatibel)	https://generativelanguage.googleapis.com/v1beta/openai/chat/completions	gemini-helium
Groq	https://api.groq.com/openai/v1/chat/completions	openai/gpt-oss-120b
OpenRouter	https://openrouter.ai/api/v1/chat/completions	google/gemma-4-31b-it:free
Die Base-URL muss auf /chat/completions enden.

Hinweis zu Google Gemini: Schlüssel mit dem neuen AQ.-Präfix
werden vom OpenAI-kompatiblen Endpunkt möglicherweise abgelehnt.
Falls ja: nativen Gemini-Endpunkt verwenden oder auf einen anderen
Anbieter ausweichen (Groq, OpenRouter).

8. Bekannte Grenzen
Echte .exe/.app-Paketierung ist nicht enthalten. Die
.bat/.command/.desktop-Startdateien rufen Python im Hintergrund
auf. Für eigenständige .exe/.app müssten Sie pyinstaller auf
dem Zielsystem ausführen.

Screenshots im Handbuch sind ASCII-Skizzen.

Kategorienkonsistenz hängt vom LRM ab. Wenn das Modell
Kategorienamen variiert, sinkt die Induktionsleistung.

Phase-C-Verifikation ist eine Heuristik. Sie vergleicht
Nonterminal-Längen mit Section-Längen – ein Audit-Signal, kein
Beweis.

Sequenzialität in Phase B ist durch Prompt-Disziplin garantiert,
nicht durch Architektur.

Projekt-Framing ist eine methodologische Verpflichtung –
Abweichungen werden dokumentiert, nicht automatisch normalisiert.

Transformationen (Stufe 5) arbeiten in-place; ein inkonsistenter
Zustand ist möglich. Nach jeder Transformation sollte die
Konsistenzprüfung (Registerkarte 11) laufen.

9. Implementierungsstand (Stufen)
Stufe	Was	Status
0	Kommentar-Fix (Erhalt beim Speichern)	✅
a	Generator-Export (Python, Lisp, Scheme)	✅
b	Parser + Ableitungsbaum	✅
1	Nonterminal umbenennen (Deep Rename)	✅
2	Produktionsregeln bearbeiten (Undo, Rollback)	✅
3	Interakt-Metadaten (Panel + Tab, Schema-Migration)	✅
4	Versionierung + Ableitungsbäume	✅
5	6 Transformationen (Vorschau, rückrollbar)	✅
Ausblick (nicht implementiert):

CNF/GNF-Normalisierung

Alternative Grammatikmodelle (mehrere Grammatiken parallel)

Multi-Version-Vergleich (mehr als 2 Versionen)

Erweiterte Transformationen

10. Lizenz
ARSXAI – Algorithmic Recursive Sequence Analysis with Explainable AI.
Kern: ARSXAI.py (aus dem ARSXAI-Forschungsprogramm).
GUI-Anwendung: diese Dateien.
Lizenz siehe Repository.

11. Verwandte Publikationen
Methodologische Reflexion: Koop, P. (2024/2026). ARS 2.0–5.0,
ERIA 1.0, AQSA, CGTI. Schriftenreihe ARS-XAI / Zenodo
(DOI: 10.5281/zenodo.24696768).

Kritische Bilanz zu ERIA 2.0 mit LRMs: Working Papers
(begleitend zu diesem Repository, siehe Zenodo).

Werkstatt-Aufsatz zur Anwendung: Die Anwendung als epistemisches
Werkzeug (begleitend zu diesem Repository, siehe Zenodo).