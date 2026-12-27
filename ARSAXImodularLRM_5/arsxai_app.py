#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Einstiegspunkt der ARSXAI-Desktop-Anwendung.

Wizard läuft als eigenständiges Tk()-Fenster (nicht Toplevel eines
versteckten Roots), damit er auf Windows zuverlässig sichtbar ist.
"""

import sys
import traceback
from pathlib import Path


def _log_error(exc: Exception) -> None:
    """Schreibt eine Exception in eine Logdatei."""
    log_file = Path(__file__).parent / "arsxai_error.log"
    try:
        with open(log_file, "a", encoding="utf-8") as f:
            f.write("=" * 60 + "\n")
            f.write(f"Fehler: {type(exc).__name__}: {exc}\n")
            f.write(traceback.format_exc())
    except Exception:
        pass


def _first_start_wizard_standalone() -> bool:
    """
    Wizard als eigenständiges Fenster (eigenes tk.Tk(), kein transient).
    Gibt True zurück bei 'Weiter', False bei 'Abbrechen'.
    """
    import tkinter as tk
    from tkinter import ttk

    root = tk.Tk()
    root.title("ARSXAI – Ersteinrichtung")
    root.geometry("620x500")
    root.lift()
    root.focus_force()
    # Sicherstellen, dass das Fenster im Vordergrund bleibt
    root.after(100, lambda: root.attributes("-topmost", False))

    frame = ttk.Frame(root, padding=20)
    frame.pack(fill=tk.BOTH, expand=True)

    ttk.Label(frame, text="Willkommen bei ARSXAI",
              font=("TkDefaultFont", 16, "bold")).pack(anchor=tk.W)
    ttk.Label(
        frame,
        text=(
            "Diese Anwendung unterstützt qualitative Sequenzanalyse mit "
            "Explainable AI und Large Reasoning Models.\n\n"
            "Bevor Sie beginnen, richten wir in zwei Schritten alles ein.\n"
        ),
        wraplength=560,
    ).pack(anchor=tk.W, pady=(8, 16))

    # Schritt 1: Projektordner
    ttk.Label(frame, text="Schritt 1: Projektordner",
              font=("TkDefaultFont", 10, "bold")).pack(anchor=tk.W)
    project_var = tk.StringVar(value=str(Path.home() / "ARSXAI-Projekte"))
    ttk.Entry(frame, textvariable=project_var, width=60).pack(
        fill=tk.X, pady=(4, 12)
    )

    # Schritt 2: API-Key (optional)
    ttk.Label(frame, text="Schritt 2: API-Schlüssel (optional)",
              font=("TkDefaultFont", 10, "bold")).pack(anchor=tk.W)
    ttk.Label(
        frame,
        text=(
            "Ohne Schlüssel können Sie Beispielprojekte öffnen und Modelle "
            "trainieren. Für neue LRM-Analysen brauchen Sie einen Schlüssel "
            "(z.B. von Groq, OpenRouter, OpenAI)."
        ),
        wraplength=560,
    ).pack(anchor=tk.W, pady=(0, 4))
    key_var = tk.StringVar()
    ttk.Entry(frame, textvariable=key_var, show="●", width=60).pack(
        fill=tk.X, pady=(0, 12)
    )

    result = {"continue": False}

    def on_continue():
        from config import Config
        cfg = Config.load()
        if key_var.get().strip():
            cfg.api_key = key_var.get().strip()
            cfg.set("api_key_saved", True)
        cfg.save()

        folder = Path(project_var.get().strip() or
                      str(Path.home() / "ARSXAI-Projekte"))
        folder.mkdir(parents=True, exist_ok=True)
        result["continue"] = True
        root.destroy()

    def on_cancel():
        result["continue"] = False
        root.destroy()

    btn_frame = ttk.Frame(frame)
    btn_frame.pack(fill=tk.X, pady=(20, 0))
    ttk.Button(btn_frame, text="Abbrechen", command=on_cancel).pack(side=tk.RIGHT)
    ttk.Button(btn_frame, text="Weiter", command=on_continue).pack(
        side=tk.RIGHT, padx=(0, 8)
    )

    root.mainloop()
    return result["continue"]


def main():
    try:
        import tkinter as tk
        from config import Config, get_config_path

        cfg = Config.load()
        first_start = not get_config_path().exists() and not cfg.api_key

        # Optionaler Flag: --skip-wizard überspringt den Assistenten
        skip_wizard = "--skip-wizard" in sys.argv

        if first_start and not skip_wizard:
            ok = _first_start_wizard_standalone()
            if not ok:
                return

        root = tk.Tk()
        root.title("ARSXAI – Qualitative Sequenzanalyse")
        root.geometry("1400x900")
        root.minsize(1100, 700)

        from arsxai_gui import ARSXAIMainWindow
        window = ARSXAIMainWindow(root)

        # Sicherstellen, dass das Fenster sichtbar und im Vordergrund ist
        root.lift()
        root.focus_force()
        root.attributes("-topmost", True)
        root.after(500, lambda: root.attributes("-topmost", False))

        # Letztes Projekt laden
        if window.project is None and cfg.get("last_project"):
            try:
                window._open_project_at(Path(cfg.get("last_project")))
            except Exception:
                pass

        # Beim ersten Start Beispielprojekt laden
        if window.project is None and first_start:
            example = Path(__file__).parent / "example_project"
            if example.exists():
                try:
                    window._open_project_at(example)
                except Exception:
                    pass

        root.mainloop()

    except Exception as exc:
        _log_error(exc)
        print(f"FEHLER: {type(exc).__name__}: {exc}", file=sys.stderr)
        traceback.print_exc(file=sys.stderr)
        # Windows: Fehlermeldung als Dialog sichtbar machen
        try:
            import tkinter as tk
            from tkinter import messagebox
            r = tk.Tk()
            r.withdraw()
            messagebox.showerror(
                "ARSXAI – Fehler beim Start",
                f"{type(exc).__name__}: {exc}\n\n"
                f"Details siehe: {Path(__file__).parent / 'arsxai_error.log'}"
            )
            r.destroy()
        except Exception:
            pass
        sys.exit(1)


if __name__ == "__main__":
    main()