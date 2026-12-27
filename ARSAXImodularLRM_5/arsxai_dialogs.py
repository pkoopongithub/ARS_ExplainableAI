#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Dialoge für die ARSXAI-GUI.

- APIKeyDialog          (maskiert, "nicht speichern"-Option)
- ModelSelectionDialog  (Dropdown + Freitext)
- ProgressDialog        (nicht modal, Cancel)
- ErrorDialog           (Was/Warum/Tun)
- MergePreviewDialog    (Merge-Vorschau)
"""

import tkinter as tk
from tkinter import ttk, messagebox
from typing import Callable, Dict, List, Optional


# ============================================================================
# MODELL-LISTE
# ============================================================================

COMMON_MODELS = [
    "gpt-4o-mini",
    "gpt-4o",
    "gpt-4.1-mini",
    "gpt-4.1",
    "o3-mini",
    "claude-3-5-sonnet",
    "claude-3-5-haiku",
    "deepseek-chat",
    "deepseek-reasoner",
]


# ============================================================================
# FEHLER-DIALOG
# ============================================================================

def show_error_dialog(parent, what: str, why: str, what_to_do: str,
                      title: str = "Fehler") -> None:
    """Zeigt einen Fehlerdialog im Was/Warum/Tun-Format."""
    dialog = tk.Toplevel(parent)
    dialog.title(title)
    dialog.geometry("560x340")
    dialog.transient(parent)
    dialog.grab_set()

    frame = ttk.Frame(dialog, padding=16)
    frame.pack(fill=tk.BOTH, expand=True)

    ttk.Label(frame, text="Was ist passiert?",
              font=("TkDefaultFont", 10, "bold")).pack(anchor=tk.W)
    ttk.Label(frame, text=what, wraplength=520).pack(anchor=tk.W, pady=(0, 12))

    ttk.Label(frame, text="Warum?",
              font=("TkDefaultFont", 10, "bold")).pack(anchor=tk.W)
    ttk.Label(frame, text=why, wraplength=520).pack(anchor=tk.W, pady=(0, 12))

    ttk.Label(frame, text="Was kann ich tun?",
              font=("TkDefaultFont", 10, "bold")).pack(anchor=tk.W)
    ttk.Label(frame, text=what_to_do, wraplength=520).pack(anchor=tk.W, pady=(0, 12))

    btn_frame = ttk.Frame(frame)
    btn_frame.pack(fill=tk.X, pady=(8, 0))
    ttk.Button(btn_frame, text="Schließen",
               command=dialog.destroy).pack(side=tk.RIGHT)


def show_error_from_exception(parent, exc: Exception, title: str = "Fehler") -> None:
    """Zieht Was/Warum/Tun aus einer Exception (falls vorhanden)."""
    if hasattr(exc, "what") and hasattr(exc, "why") and hasattr(exc, "what_to_do"):
        show_error_dialog(parent, exc.what, exc.why, exc.what_to_do, title=title)
        return
    show_error_dialog(
        parent,
        what=f"Ein Fehler ist aufgetreten: {type(exc).__name__}",
        why=str(exc),
        what_to_do=(
            "Prüfen Sie Ihre Eingaben und versuchen Sie es erneut. "
            "Bei anhaltendem Problem wenden Sie sich an die Person, "
            "die die Anwendung installiert hat."
        ),
        title=title,
    )


# ============================================================================
# API-KEY-DIALOG
# ============================================================================

class APIKeyDialog(tk.Toplevel):
    """Dialog zur API-Key-Eingabe."""

    def __init__(self, parent, config):
        super().__init__(parent)
        self.config_obj = config
        self.result: Optional[str] = None  # None = abgebrochen

        self.title("API-Schlüssel")
        self.geometry("560x360")
        self.transient(parent)
        self.grab_set()

        frame = ttk.Frame(self, padding=16)
        frame.pack(fill=tk.BOTH, expand=True)

        ttk.Label(
            frame,
            text="API-Schlüssel für das Sprachmodell",
            font=("TkDefaultFont", 12, "bold"),
        ).pack(anchor=tk.W)

        ttk.Label(
            frame,
            text=(
                "Der Schlüssel wird bei Ihrem Anbieter (z.B. OpenAI, DeepSeek) "
                "erzeugt und beginnt oft mit 'sk-'. Er wird nur auf diesem "
                "Rechner gespeichert."
            ),
            wraplength=520,
        ).pack(anchor=tk.W, pady=(4, 12))

        key_frame = ttk.Frame(frame)
        key_frame.pack(fill=tk.X, pady=(0, 8))

        ttk.Label(key_frame, text="Schlüssel:").pack(side=tk.LEFT)

        self.key_var = tk.StringVar(value=config.api_key or "")
        self.key_entry = ttk.Entry(
            key_frame, textvariable=self.key_var, show="●", width=50
        )
        self.key_entry.pack(side=tk.LEFT, padx=(8, 4), fill=tk.X, expand=True)

        self.show_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(
            key_frame, text="anzeigen", variable=self.show_var,
            command=self._toggle_show,
        ).pack(side=tk.LEFT)

        save_frame = ttk.Frame(frame)
        save_frame.pack(fill=tk.X, pady=(4, 12))
        self.save_var = tk.BooleanVar(value=bool(config.get("api_key_saved", False)))
        ttk.Checkbutton(
            save_frame,
            text="Schlüssel auf diesem Rechner speichern (nicht empfohlen auf öffentlichen Rechnern)",
            variable=self.save_var,
        ).pack(anchor=tk.W)

        # Modell + Base-URL
        ttk.Label(frame, text="Modell").pack(anchor=tk.W, pady=(8, 2))
        model_frame = ttk.Frame(frame)
        model_frame.pack(fill=tk.X)

        self.model_var = tk.StringVar(value=config.model)
        self.model_combo = ttk.Combobox(
            model_frame, textvariable=self.model_var, values=COMMON_MODELS,
            width=35,
        )
        self.model_combo.pack(side=tk.LEFT)

        ttk.Label(frame, text="Base-URL (optional, für DeepSeek oder lokale Modelle)").pack(
            anchor=tk.W, pady=(8, 2)
        )
        self.base_url_var = tk.StringVar(value=config.base_url)
        ttk.Entry(frame, textvariable=self.base_url_var, width=60).pack(fill=tk.X)

        btn_frame = ttk.Frame(frame)
        btn_frame.pack(fill=tk.X, pady=(16, 0))
        ttk.Button(btn_frame, text="Abbrechen", command=self._on_cancel).pack(side=tk.RIGHT)
        ttk.Button(btn_frame, text="Testen", command=self._on_test).pack(side=tk.RIGHT, padx=(0, 8))
        ttk.Button(btn_frame, text="Speichern", command=self._on_save).pack(side=tk.RIGHT, padx=(0, 8))

        self.status_var = tk.StringVar(value="")
        ttk.Label(frame, textvariable=self.status_var, foreground="blue").pack(
            anchor=tk.W, pady=(8, 0)
        )

        self.key_entry.focus_set()

    def _toggle_show(self):
        self.key_entry.configure(show="" if self.show_var.get() else "●")

    def _on_test(self):
        from lrm_client import LRMClient, LRMError

        key = self.key_var.get().strip()
        if not key:
            self.status_var.set("Kein Schlüssel eingegeben.")
            return
        self.status_var.set("Teste Verbindung …")
        self.update_idletasks()
        try:
            client = LRMClient(
                api_key=key,
                model=self.model_var.get().strip() or "gpt-4o-mini",
                base_url=self.base_url_var.get().strip() or
                         "https://api.openai.com/v1/chat/completions",
            )
            ok, msg = client.test_connection()
            self.status_var.set(("✓ " if ok else "✗ ") + msg)
        except LRMError as e:
            self.status_var.set(f"✗ {e.what} {e.why}")
        except Exception as e:
            self.status_var.set(f"✗ {type(e).__name__}: {e}")

    def _on_save(self):
        key = self.key_var.get().strip()
        self.config_obj.api_key = key if key else None
        self.config_obj.set("api_key_saved", bool(self.save_var.get()))
        self.config_obj.set("model", self.model_var.get().strip() or "gpt-4o-mini")
        self.config_obj.set(
            "base_url",
            self.base_url_var.get().strip() or
            "https://api.openai.com/v1/chat/completions",
        )
        self.config_obj.save()
        self.result = "saved"
        self.destroy()

    def _on_cancel(self):
        self.result = None
        self.destroy()


# ============================================================================
# FORTSCHRITTS-DIALOG (nicht modal)
# ============================================================================

class ProgressDialog(tk.Toplevel):
    """Nicht-modaler Fortschrittsdialog mit Cancel-Button."""

    def __init__(self, parent, title: str, on_cancel: Callable[[], None]):
        super().__init__(parent)
        self._on_cancel = on_cancel

        self.title(title)
        self.geometry("540x260")
        self.transient(parent)
        self.protocol("WM_DELETE_WINDOW", self._cancel)

        frame = ttk.Frame(self, padding=16)
        frame.pack(fill=tk.BOTH, expand=True)

        self.status_var = tk.StringVar(value="Starte …")
        ttk.Label(frame, textvariable=self.status_var,
                  font=("TkDefaultFont", 10)).pack(anchor=tk.W)

        self.progress = ttk.Progressbar(frame, mode="determinate")
        self.progress.pack(fill=tk.X, pady=(8, 8))

        self.counter_var = tk.StringVar(value="")
        ttk.Label(frame, textvariable=self.counter_var).pack(anchor=tk.W)

        # Log-Bereich
        log_frame = ttk.Frame(frame)
        log_frame.pack(fill=tk.BOTH, expand=True, pady=(8, 8))
        self.log = tk.Text(log_frame, height=6, wrap=tk.WORD,
                           font=("Courier", 9), state=tk.DISABLED)
        self.log.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scroll = ttk.Scrollbar(log_frame, command=self.log.yview)
        scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.log.configure(yscrollcommand=scroll.set)

        btn_frame = ttk.Frame(frame)
        btn_frame.pack(fill=tk.X)
        self.cancel_btn = ttk.Button(btn_frame, text="Abbrechen",
                                     command=self._cancel)
        self.cancel_btn.pack(side=tk.RIGHT)

    def _cancel(self):
        try:
            self._on_cancel()
        except Exception:
            pass
        self.cancel_btn.configure(state=tk.DISABLED, text="Wird abgebrochen…")

    def update_progress(self, current: int, total: int, message: str):
        self.status_var.set(message)
        if total > 0:
            self.progress.configure(maximum=total, value=current)
            self.counter_var.set(f"{current} / {total}")
        self._append_log(message)

    def _append_log(self, message: str):
        self.log.configure(state=tk.NORMAL)
        self.log.insert(tk.END, message + "\n")
        self.log.see(tk.END)
        self.log.configure(state=tk.DISABLED)

    def finish(self):
        try:
            self.destroy()
        except Exception:
            pass


# ============================================================================
# MERGE-VORSCHAU-DIALOG
# ============================================================================

class MergePreviewDialog(tk.Toplevel):
    """Zeigt eine Merge-Vorschau und fragt nach Bestätigung."""

    def __init__(self, parent, preview: Dict):
        super().__init__(parent)
        self.result = False

        self.title("Kategorien zusammenführen")
        self.geometry("640x520")
        self.transient(parent)
        self.grab_set()

        frame = ttk.Frame(self, padding=16)
        frame.pack(fill=tk.BOTH, expand=True)

        source = preview["source"]
        target = preview["target"]

        ttk.Label(
            frame,
            text=f"Kategorie '{source}' soll in '{target}' übergehen.",
            font=("TkDefaultFont", 11, "bold"),
            wraplength=600,
        ).pack(anchor=tk.W)

        ttk.Label(
            frame,
            text=(
                f"Betroffene Stellen: {preview['affected_positions']} "
                f"in {len(preview['affected_transcripts'])} Transkript(en)."
            ),
        ).pack(anchor=tk.W, pady=(8, 12))

        ttk.Label(frame, text="Vorschau der Änderungen:").pack(anchor=tk.W)

        preview_frame = ttk.Frame(frame)
        preview_frame.pack(fill=tk.BOTH, expand=True, pady=(4, 12))
        text = tk.Text(preview_frame, wrap=tk.WORD, font=("Courier", 9))
        text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scroll = ttk.Scrollbar(preview_frame, command=text.yview)
        scroll.pack(side=tk.RIGHT, fill=tk.Y)
        text.configure(yscrollcommand=scroll.set)

        for stem in preview["affected_transcripts"]:
            text.insert(tk.END, f"\n── {stem} ──\n")
            text.insert(tk.END, "  vorher:  ")
            text.insert(tk.END, " → ".join(preview["before_chains"][stem]) + "\n")
            text.insert(tk.END, "  nachher: ")
            text.insert(tk.END, " → ".join(preview["after_chains"][stem]) + "\n")
        text.configure(state=tk.DISABLED)

        ttk.Label(
            frame,
            text="Diese Aktion ändert alle betroffenen Ketten. Sie kann nicht "
                 "rückgängig gemacht werden (außer durch erneutes Umbenennen).",
            foreground="darkorange",
            wraplength=600,
        ).pack(anchor=tk.W, pady=(0, 8))

        btn_frame = ttk.Frame(frame)
        btn_frame.pack(fill=tk.X)
        ttk.Button(btn_frame, text="Abbrechen",
                   command=self._cancel).pack(side=tk.RIGHT)
        ttk.Button(btn_frame, text="Zusammenführen",
                   command=self._confirm).pack(side=tk.RIGHT, padx=(0, 8))

    def _confirm(self):
        self.result = True
        self.destroy()

    def _cancel(self):
        self.result = False
        self.destroy()