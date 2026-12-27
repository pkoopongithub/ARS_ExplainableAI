#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
HTTP-Client für LRM-API-Aufrufe.

Erweitert um die Zwei-Phasen-Architektur:
- construct_project_framing   : Phase A, Projekt-Ebene (1 API-Aufruf)
- construct_transcript_framing: Phase A, Transkript-Ebene (1 API-Aufruf)
- construct_transcript        : Phase B (1 API-Aufruf pro Turn, mit Rahmen)
"""

import json
import threading
import time
import urllib.error
import urllib.request
from typing import Callable, Dict, List, Optional, Tuple

from system_prompts import (
    SYSTEM_PROMPT,
    GLOBAL_FRAMING_PROMPT,
    TRANSCRIPT_FRAMING_PROMPT,
    SEQUENTIAL_ANALYSIS_PROMPT,
    build_framing_payload_text,
)

ProgressCallback = Callable[[int, int, str], None]


class LRMError(Exception):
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


class LRMCancelled(Exception):
    pass


class LRMClient:
    def __init__(
        self,
        api_key: str,
        model: str = "gpt-4o-mini",
        base_url: str = "https://api.openai.com/v1/chat/completions",
        timeout: int = 60,
        max_retries: int = 2,
    ):
        if not api_key:
            raise LRMError(
                what="Kein API-Schlüssel vorhanden.",
                why="Ohne Schlüssel kann die Anwendung nicht beim Anbieter anfragen.",
                what_to_do="Öffnen Sie Datei → Einstellungen → API.",
            )
        self.api_key = api_key
        self.model = model
        self.base_url = base_url
        self.timeout = timeout
        self.max_retries = max_retries

    # ------------------------------------------------------------------
    # Phase A – Projekt-Framing
    # ------------------------------------------------------------------

    def construct_project_framing(
        self,
        transcripts: Dict[str, List[Dict[str, str]]],
        cancel_event: Optional[threading.Event] = None,
    ) -> Dict:
        """
        Ein API-Aufruf: alle Transkripte zusammen → project_framing.
        """
        self._check_cancel(cancel_event)

        # Kompakte Darstellung aller Transkripte
        transcripts_summary = {
            stem: [
                {"turn": i, "speaker": t["speaker"], "utterance": t["utterance"]}
                for i, t in enumerate(turns, 1)
            ]
            for stem, turns in transcripts.items()
        }

        payload = json.dumps(
            {
                "transcripts": transcripts_summary,
                "n_transcripts": len(transcripts),
            },
            ensure_ascii=False,
        )

        raw = self._call_api(
            system_prompt=GLOBAL_FRAMING_PROMPT,
            user_payload=payload,
            cancel_event=cancel_event,
        )
        parsed = self._parse_json_response(raw, expected_key="interaction_type")
        return parsed

    # ------------------------------------------------------------------
    # Phase A – Transkript-Framing
    # ------------------------------------------------------------------

    def construct_transcript_framing(
        self,
        turns: List[Dict[str, str]],
        project_framing: Dict,
        cancel_event: Optional[threading.Event] = None,
    ) -> Dict:
        """
        Ein API-Aufruf: ein Transkript + project_framing → transcript_framing.
        """
        self._check_cancel(cancel_event)

        payload = json.dumps(
            {
                "project_framing": project_framing,
                "turns": [
                    {"turn": i, "speaker": t["speaker"], "utterance": t["utterance"]}
                    for i, t in enumerate(turns, 1)
                ],
            },
            ensure_ascii=False,
        )

        raw = self._call_api(
            system_prompt=TRANSCRIPT_FRAMING_PROMPT,
            user_payload=payload,
            cancel_event=cancel_event,
        )
        parsed = self._parse_json_response(raw, expected_key="participants")
        return parsed

    # ------------------------------------------------------------------
    # Phase B – Sequenzielle Analyse mit Rahmen
    # ------------------------------------------------------------------

    def construct_transcript(
        self,
        turns: List[Dict[str, str]],
        established_categories: List[str],
        project_framing: Optional[Dict] = None,
        transcript_framing: Optional[Dict] = None,
        progress_callback: Optional[ProgressCallback] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> Dict:
        """
        Phase B: Turn für Turn. Wenn project_framing und transcript_framing
        übergeben werden, wird SEQUENTIAL_ANALYSIS_PROMPT als System-Prompt
        verwendet und der Rahmen im User-Payload mitgesendet.
        """
        established = list(established_categories)
        chain: List[str] = []
        log: List[Dict] = []
        history: List[str] = []
        total = len(turns)

        use_framing = project_framing is not None and transcript_framing is not None
        system_prompt = SEQUENTIAL_ANALYSIS_PROMPT if use_framing else SYSTEM_PROMPT

        for i, turn in enumerate(turns, 1):
            self._check_cancel(cancel_event)
            if progress_callback:
                progress_callback(
                    i - 1, total,
                    f"Turn {i}/{total}: {turn['speaker']}: "
                    f"{turn['utterance'][:50]}…"
                )

            payload_dict = {
                "speaker": turn["speaker"],
                "utterance": turn["utterance"],
                "observed_history": history,
                "established_categories": established,
            }
            if use_framing:
                payload_dict["project_framing"] = project_framing
                payload_dict["transcript_framing"] = transcript_framing

            raw = self._call_api(
                system_prompt=system_prompt,
                user_payload=json.dumps(payload_dict, ensure_ascii=False),
                cancel_event=cancel_event,
            )
            result = self._parse_json_response(raw, expected_key="readings")

            readings = result["readings"]
            primary_idx = self._resolve_primary_index(result, readings)
            primary = readings[primary_idx]
            primary_cat = primary["category"]

            chain.append(primary_cat)

            for r in readings:
                cat = r["category"]
                if cat not in established:
                    established.append(cat)

            log.append({
                "turn": i,
                "speaker": turn["speaker"],
                "utterance": turn["utterance"],
                "readings": readings,
                "primary_category": primary_cat,
                "primary_reading_index": primary_idx,
                "new_customer": bool(result.get("new_customer", False)),
            })
            history.append(f"{turn['speaker']}: {turn['utterance']}")

        if progress_callback:
            progress_callback(total, total, "Fertig")

        return {
            "chain": chain,
            "readings_log": log,
            "established_categories": established,
        }

    # ------------------------------------------------------------------
    # Rückwärtskompatibler Wrapper (wie vorher)
    # ------------------------------------------------------------------

    def construct_categories(
        self,
        speaker: str,
        utterance: str,
        history: List[str],
        established_categories: List[str],
        system_prompt: str = SYSTEM_PROMPT,
        cancel_event: Optional[threading.Event] = None,
    ) -> Dict:
        self._check_cancel(cancel_event)
        payload = json.dumps(
            {
                "speaker": speaker,
                "utterance": utterance,
                "observed_history": history,
                "established_categories": established_categories,
            },
            ensure_ascii=False,
        )
        raw = self._call_api(
            system_prompt=system_prompt,
            user_payload=payload,
            cancel_event=cancel_event,
        )
        return self._parse_json_response(raw, expected_key="readings")

    # ------------------------------------------------------------------
    # Intern: API-Aufruf
    # ------------------------------------------------------------------

    def _call_api(
        self,
        system_prompt: str,
        user_payload: str,
        cancel_event: Optional[threading.Event] = None,
    ) -> dict:
        body = json.dumps(
            {
                "model": self.model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_payload},
                ],
                "response_format": {"type": "json_object"},
            }
        ).encode("utf-8")
        return self._post_with_retry(body, cancel_event)

    def _post_with_retry(
        self,
        body: bytes,
        cancel_event: Optional[threading.Event],
        retries: Optional[int] = None,
    ) -> dict:
        max_attempts = (self.max_retries if retries is None else retries) + 1
        last_exc: Optional[Exception] = None

        for attempt in range(1, max_attempts + 1):
            self._check_cancel(cancel_event)
            try:
                return self._post_once(body)
            except urllib.error.HTTPError as e:
                last_exc = e
                if e.code == 401:
                    raise LRMError(
                        what="Der API-Schlüssel wurde abgelehnt.",
                        why=f"HTTP 401 ({e.reason}).",
                        what_to_do="Prüfen Sie den Schlüssel unter Datei → Einstellungen → API.",
                    )
                if e.code == 403:
                    raise LRMError(
                        what="Der Zugriff wurde verweigert.",
                        why=f"HTTP 403 ({e.reason}).",
                        what_to_do="Prüfen Sie Ihr Anbieter-Konto oder wählen Sie ein anderes Modell.",
                    )
                if e.code == 404:
                    raise LRMError(
                        what="Modell nicht gefunden.",
                        why=f"HTTP 404 ({e.reason}). Modell '{self.model}' existiert nicht.",
                        what_to_do="Wählen Sie ein anderes Modell.",
                    )
                if e.code == 429:
                    if attempt < max_attempts:
                        time.sleep(2 ** attempt)
                        continue
                    raise LRMError(
                        what="Rate-Limit erreicht.",
                        why=f"HTTP 429 ({e.reason}).",
                        what_to_do="Warten Sie 1-2 Minuten oder reduzieren Sie Turns pro Lauf.",
                    )
                if e.code in (500, 502, 503, 504):
                    if attempt < max_attempts:
                        time.sleep(2 ** attempt)
                        continue
                    raise LRMError(
                        what="Serverfehler beim Anbieter.",
                        why=f"HTTP {e.code} ({e.reason}).",
                        what_to_do="Warten Sie 1-2 Minuten und versuchen Sie es erneut.",
                    )
                raise LRMError(
                    what=f"API-Anfrage fehlgeschlagen (HTTP {e.code}).",
                    why=f"{e.reason}",
                    what_to_do="Prüfen Sie Base-URL und Modellname.",
                )
            except urllib.error.URLError as e:
                last_exc = e
                if attempt < max_attempts:
                    time.sleep(2 ** attempt)
                    continue
                raise LRMError(
                    what="Keine Verbindung zum Anbieter.",
                    why=f"Netzwerkfehler: {e.reason}.",
                    what_to_do="Internetverbindung und Base-URL prüfen.",
                )
            except TimeoutError:
                last_exc = TimeoutError("Timeout")
                if attempt < max_attempts:
                    continue
                raise LRMError(
                    what="Anfrage hat zu lange gedauert.",
                    why=f"Anbieter hat nicht innerhalb {self.timeout}s geantwortet.",
                    what_to_do="Erneut versuchen oder kleineres Modell wählen.",
                )

        raise LRMError(
            what="Anfrage fehlgeschlagen.",
            why=f"Letzter Fehler: {last_exc}",
            what_to_do="Erneut versuchen oder Einstellungen prüfen.",
        )

    def _post_once(self, body: bytes) -> dict:
        req = urllib.request.Request(
            self.base_url,
            data=body,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    # ------------------------------------------------------------------
    # Intern: Antwort parsen
    # ------------------------------------------------------------------

    def _parse_json_response(self, raw: dict, expected_key: str) -> Dict:
        try:
            content = raw["choices"][0]["message"]["content"]
        except (KeyError, IndexError) as e:
            raise LRMError(
                what="Unerwartete API-Antwortstruktur.",
                why=f"Kein 'choices'-Feld ({e}).",
                what_to_do="Base-URL prüfen.",
            )

        content = content.strip()
        if content.startswith("```"):
            lines = content.split("\n")
            if lines[0].startswith("```"):
                lines = lines[1:]
            if lines and lines[-1].strip().startswith("```"):
                lines = lines[:-1]
            content = "\n".join(lines).strip()

        try:
            parsed = json.loads(content)
        except json.JSONDecodeError as e:
            raise LRMError(
                what="LRM hat keine gültige JSON-Antwort geliefert.",
                why=f"JSON-Fehler: {e}. Erst 200 Zeichen: {content[:200]!r}",
                what_to_do="Erneut versuchen oder anderes Modell wählen.",
            )

        if not isinstance(parsed, dict):
            raise LRMError(
                what="Antwort ist kein JSON-Objekt.",
                why=f"Erhalten: {type(parsed).__name__}.",
                what_to_do="Anderes Modell wählen.",
            )

        if expected_key not in parsed:
            raise LRMError(
                what=f"Antwort enthält '{expected_key}' nicht.",
                why=f"Das Modell hat das Ausgabeformat nicht eingehalten. "
                    f"Vorhandene Schlüssel: {list(parsed.keys())}",
                what_to_do="Erneut versuchen oder anderes Modell wählen.",
            )

        return parsed

    @staticmethod
    def _resolve_primary_index(result: Dict, readings: List[Dict]) -> int:
        idx = result.get("primary_reading_index")
        if isinstance(idx, int) and 0 <= idx < len(readings):
            return idx
        return max(
            range(len(readings)),
            key=lambda i: readings[i].get("confidence", 0.0),
        )

    @staticmethod
    def _check_cancel(cancel_event: Optional[threading.Event]) -> None:
        if cancel_event is not None and cancel_event.is_set():
            raise LRMCancelled()