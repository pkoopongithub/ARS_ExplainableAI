#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
Konfigurationsverwaltung für die ARSXAI-Desktop-Anwendung.

Speicherort (plattformgerecht):
  Windows: %APPDATA%\ARSXAI\config.json
  macOS:   ~/Library/Application Support/ARSXAI/config.json
  Linux:   ~/.config/arsxai/config.json

Keine Umgebungsvariablen. Keine hartcodierten Pfade. UTF-8.
"""

import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

APP_NAME = "ARSXAI"
SCHEMA_VERSION = 1

DEFAULT_CONFIG: Dict[str, Any] = {
    "schema_version": SCHEMA_VERSION,
    "api_key": None,
    "api_key_saved": False,
    "model": "gpt-4o-mini",
    "base_url": "https://api.openai.com/v1/chat/completions",
    "last_project": None,
    "recent_projects": [],
    "font_size": 11,
    "word_wrap": True,
    "show_tooltips": True,
    "autosave_minutes": 5,
}


def get_config_dir() -> Path:
    """Liefert den plattformgerechten Konfigurationsordner."""
    if sys.platform == "win32":
        base = os.environ.get("APPDATA")
        if not base:
            base = str(Path.home() / "AppData" / "Roaming")
        return Path(base) / APP_NAME
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / APP_NAME
    return Path.home() / ".config" / "arsxai"


def get_config_path() -> Path:
    return get_config_dir() / "config.json"


class Config:
    """
    Konfigurationsobjekt mit Lade-/Speicher-Methoden.

    Verwendung:
        cfg = Config.load()
        cfg.set("model", "gpt-4o")
        cfg.save()
    """

    def __init__(self, data: Optional[Dict[str, Any]] = None):
        self._data: Dict[str, Any] = dict(DEFAULT_CONFIG)
        if data:
            self._data.update({k: v for k, v in data.items() if not k.startswith("_")})

    # ----- Laden / Speichern -----

    @classmethod
    def load(cls) -> "Config":
        path = get_config_path()
        if not path.exists():
            return cls()
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            return cls(raw)
        except (json.JSONDecodeError, OSError):
            # Beschädigte Konfiguration: Defaults verwenden
            return cls()

    def save(self) -> None:
        path = get_config_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(
            json.dumps(self._data, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        tmp.replace(path)

    # ----- Zugriff -----

    def get(self, key: str, default: Any = None) -> Any:
        return self._data.get(key, default)

    def set(self, key: str, value: Any) -> None:
        self._data[key] = value

    def update(self, **kwargs) -> None:
        self._data.update(kwargs)

    # ----- Bequeme Zugriffe -----

    @property
    def api_key(self) -> Optional[str]:
        return self._data.get("api_key")

    @api_key.setter
    def api_key(self, value: Optional[str]) -> None:
        self._data["api_key"] = value

    @property
    def model(self) -> str:
        return self._data.get("model", DEFAULT_CONFIG["model"])

    @property
    def base_url(self) -> str:
        return self._data.get("base_url", DEFAULT_CONFIG["base_url"])

    @property
    def recent_projects(self) -> List[str]:
        return list(self._data.get("recent_projects", []))

    def add_recent_project(self, path: str) -> None:
        recents = list(self._data.get("recent_projects", []))
        if path in recents:
            recents.remove(path)
        recents.insert(0, path)
        self._data["recent_projects"] = recents[:10]

    def remove_recent_project(self, path: str) -> None:
        recents = list(self._data.get("recent_projects", []))
        if path in recents:
            recents.remove(path)
        self._data["recent_projects"] = recents

    @property
    def font_size(self) -> int:
        return int(self._data.get("font_size", 11))

    @font_size.setter
    def font_size(self, value: int) -> None:
        self._data["font_size"] = max(8, min(24, int(value)))

    @property
    def word_wrap(self) -> bool:
        return bool(self._data.get("word_wrap", True))

    @word_wrap.setter
    def word_wrap(self, value: bool) -> None:
        self._data["word_wrap"] = bool(value)

    @property
    def autosave_minutes(self) -> int:
        return int(self._data.get("autosave_minutes", 5))