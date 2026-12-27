#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Worker-Threads für die GUI.

- FramingWorker   : Phase A
- LRMWorker       : Phase B
- TrainingWorker  : Training aller Modelle (mit grammar_operations)
"""

import threading
import traceback
from typing import Callable, Dict, List, Optional


class LRMWorker(threading.Thread):
    def __init__(
        self,
        root,
        client,
        turns: List[Dict[str, str]],
        established_categories: List[str],
        project_framing: Optional[Dict] = None,
        transcript_framing: Optional[Dict] = None,
        on_progress: Optional[Callable[[int, int, str], None]] = None,
        on_success: Optional[Callable[[Dict], None]] = None,
        on_error: Optional[Callable[[Exception], None]] = None,
        on_cancel: Optional[Callable[[], None]] = None,
    ):
        super().__init__(daemon=True)
        self.root = root
        self.client = client
        self.turns = turns
        self.established_categories = established_categories
        self.project_framing = project_framing
        self.transcript_framing = transcript_framing
        self.on_progress = on_progress
        self.on_success = on_success
        self.on_error = on_error
        self.on_cancel = on_cancel
        self.cancel_event = threading.Event()

    def cancel(self) -> None:
        self.cancel_event.set()

    def _safe(self, fn, *args) -> None:
        if fn is None:
            return
        try:
            self.root.after(0, lambda: fn(*args))
        except Exception:
            pass

    def run(self) -> None:
        from lrm_client import LRMError, LRMCancelled

        def progress(current, total, message):
            self._safe(self.on_progress, current, total, message)

        try:
            result = self.client.construct_transcript(
                turns=self.turns,
                established_categories=self.established_categories,
                project_framing=self.project_framing,
                transcript_framing=self.transcript_framing,
                progress_callback=progress,
                cancel_event=self.cancel_event,
            )
            self._safe(self.on_success, result)
        except LRMCancelled:
            self._safe(self.on_cancel)
        except LRMError as e:
            self._safe(self.on_error, e)
        except Exception as e:
            traceback.print_exc()
            self._safe(self.on_error, e)


class FramingWorker(threading.Thread):
    def __init__(
        self,
        root,
        client,
        mode: str,
        transcripts: Optional[Dict[str, List[Dict[str, str]]]] = None,
        turns: Optional[List[Dict[str, str]]] = None,
        project_framing: Optional[Dict] = None,
        on_success: Optional[Callable[[Dict], None]] = None,
        on_error: Optional[Callable[[Exception], None]] = None,
        on_cancel: Optional[Callable[[], None]] = None,
    ):
        super().__init__(daemon=True)
        self.root = root
        self.client = client
        self.mode = mode
        self.transcripts = transcripts or {}
        self.turns = turns or []
        self.project_framing = project_framing
        self.on_success = on_success
        self.on_error = on_error
        self.on_cancel = on_cancel
        self.cancel_event = threading.Event()

    def cancel(self) -> None:
        self.cancel_event.set()

    def _safe(self, fn, *args) -> None:
        if fn is None:
            return
        try:
            self.root.after(0, lambda: fn(*args))
        except Exception:
            pass

    def run(self) -> None:
        from lrm_client import LRMError, LRMCancelled

        try:
            if self.mode == "project":
                result = self.client.construct_project_framing(
                    transcripts=self.transcripts,
                    cancel_event=self.cancel_event,
                )
            elif self.mode == "transcript":
                result = self.client.construct_transcript_framing(
                    turns=self.turns,
                    project_framing=self.project_framing or {},
                    cancel_event=self.cancel_event,
                )
            else:
                raise ValueError(f"Unbekannter Modus: {self.mode}")
            self._safe(self.on_success, result)
        except LRMCancelled:
            self._safe(self.on_cancel)
        except LRMError as e:
            self._safe(self.on_error, e)
        except Exception as e:
            traceback.print_exc()
            self._safe(self.on_error, e)


class TrainingWorker(threading.Thread):
    def __init__(
        self,
        root,
        wrapper,
        chains: List[List[str]],
        grammar_operations: Optional[List[Dict]] = None,
        on_progress: Optional[Callable[[int, int, str], None]] = None,
        on_success: Optional[Callable[[Dict], None]] = None,
        on_error: Optional[Callable[[Exception], None]] = None,
        on_cancel: Optional[Callable[[], None]] = None,
    ):
        super().__init__(daemon=True)
        self.root = root
        self.wrapper = wrapper
        self.chains = chains
        self.grammar_operations = grammar_operations or []
        self.on_progress = on_progress
        self.on_success = on_success
        self.on_error = on_error
        self.on_cancel = on_cancel
        self.cancel_event = threading.Event()

    def cancel(self) -> None:
        self.cancel_event.set()

    def _safe(self, fn, *args) -> None:
        if fn is None:
            return
        try:
            self.root.after(0, lambda: fn(*args))
        except Exception:
            pass

    def run(self) -> None:
        from arsxai_wrapper import WrapperCancelled, WrapperError

        def progress(current, total, message):
            self._safe(self.on_progress, current, total, message)

        try:
            result = self.wrapper.train_all(
                chains=self.chains,
                grammar_operations=self.grammar_operations,
                progress_callback=progress,
                cancel_event=self.cancel_event,
            )
            self._safe(self.on_success, result)
        except WrapperCancelled:
            self._safe(self.on_cancel)
        except WrapperError as e:
            self._safe(self.on_error, e)
        except Exception as e:
            traceback.print_exc()
            self._safe(self.on_error, e)