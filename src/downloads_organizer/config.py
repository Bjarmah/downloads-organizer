"""Typed configuration loader and validation for downloads-organizer."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any


VALID_BACKENDS = {"heuristic", "ollama", "gemini", "openai_compat"}
VALID_ROUTE_MODES = {"weekly_subfolder", "category_root"}
VALID_FOLDER_STRUCTURES = {"weekly", "year_month_week_day"}
VALID_DATE_SOURCES = {"creation", "filename_then_earliest"}


@dataclass
class AIConfig:
    """Configuration for the optional Applied AI renamer & semantic router."""

    enabled: bool = True
    backend: str = "heuristic"
    model: str = "llama3.2"
    base_url: str = "http://localhost:11434"
    timeout_seconds: int = 20
    min_confidence: float = 0.70
    route_mode: str = "weekly_subfolder"
    allowed_categories: list[str] = field(
        default_factory=lambda: [
            "Papers",
            "Receipts",
            "Screenshots",
            "Slides",
            "Reports",
            "Code",
            "Media",
            "Documents",
        ]
    )
    rename_cryptic_only: bool = True
    max_preview_chars: int = 1800
    send_images: bool = False

    def validate(self) -> None:
        if self.backend not in VALID_BACKENDS:
            raise ValueError(
                f"Invalid ai.backend '{self.backend}'. Expected one of {sorted(VALID_BACKENDS)}."
            )
        if self.route_mode not in VALID_ROUTE_MODES:
            raise ValueError(
                f"Invalid ai.route_mode '{self.route_mode}'. Expected one of {sorted(VALID_ROUTE_MODES)}."
            )
        if not 0.0 <= self.min_confidence <= 1.0:
            raise ValueError("ai.min_confidence must be between 0.0 and 1.0.")
        if self.timeout_seconds <= 0:
            raise ValueError("ai.timeout_seconds must be positive.")
        if self.max_preview_chars < 100:
            raise ValueError("ai.max_preview_chars must be at least 100.")


@dataclass
class OrganizerConfig:
    """Top-level configuration for deterministic routing + rolling weekly archive."""

    downloads_dir: Path = field(default_factory=lambda: Path.home() / "Downloads")
    archive_dir_name: str = "_Archive"
    folder_structure: str = "weekly"
    date_source: str = "creation"
    grace_days: int = 7
    installer_grace_days: int = 3
    stale_installer_days: int = 30
    include_directories: bool = False
    route_compressed_separately: bool = True
    detect_duplicates: bool = True
    ignore_extensions: set[str] = field(
        default_factory=lambda: {
            ".crdownload",
            ".part",
            ".tmp",
            ".opdownload",
            ".download",
            ".partial",
        }
    )
    ignore_names: set[str] = field(
        default_factory=lambda: {"desktop.ini", "thumbs.db", ".ds_store"}
    )
    ignore_prefixes: tuple[str, ...] = ("~$", "PIN_", ".")
    installer_extensions: set[str] = field(
        default_factory=lambda: {
            ".exe",
            ".msi",
            ".msix",
            ".msp",
            ".cab",
            ".dmg",
            ".pkg",
            ".appinstaller",
        }
    )
    compressed_extensions: set[str] = field(
        default_factory=lambda: {
            ".zip",
            ".7z",
            ".rar",
            ".tar",
            ".gz",
            ".tgz",
            ".bz2",
            ".xz",
        }
    )
    ai: AIConfig = field(default_factory=AIConfig)

    @property
    def archive_root(self) -> Path:
        return self.downloads_dir / self.archive_dir_name

    @property
    def logs_dir(self) -> Path:
        return self.archive_root / "_logs"

    def validate(self) -> None:
        if self.grace_days < 0:
            raise ValueError("grace_days cannot be negative.")
        if self.installer_grace_days < 0:
            raise ValueError("installer_grace_days cannot be negative.")
        if self.stale_installer_days < 0:
            raise ValueError("stale_installer_days cannot be negative.")
        if not self.archive_dir_name or "/" in self.archive_dir_name or "\\" in self.archive_dir_name:
            raise ValueError("archive_dir_name must be a single folder name.")
        if self.folder_structure not in VALID_FOLDER_STRUCTURES:
            raise ValueError(
                f"Invalid folder_structure '{self.folder_structure}'. "
                f"Expected one of {sorted(VALID_FOLDER_STRUCTURES)}."
            )
        if self.date_source not in VALID_DATE_SOURCES:
            raise ValueError(
                f"Invalid date_source '{self.date_source}'. "
                f"Expected one of {sorted(VALID_DATE_SOURCES)}."
            )
        self.ai.validate()

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> OrganizerConfig:
        ai_raw = data.get("ai", {})
        ai_cfg = AIConfig(
            enabled=bool(ai_raw.get("enabled", True)),
            backend=str(ai_raw.get("backend", "heuristic")),
            model=str(ai_raw.get("model", "llama3.2")),
            base_url=str(ai_raw.get("base_url", "http://localhost:11434")),
            timeout_seconds=int(ai_raw.get("timeout_seconds", 20)),
            min_confidence=float(ai_raw.get("min_confidence", 0.70)),
            route_mode=str(ai_raw.get("route_mode", "weekly_subfolder")),
            allowed_categories=list(
                ai_raw.get(
                    "allowed_categories",
                    [
                        "Papers",
                        "Receipts",
                        "Screenshots",
                        "Slides",
                        "Reports",
                        "Code",
                        "Media",
                        "Documents",
                    ],
                )
            ),
            rename_cryptic_only=bool(ai_raw.get("rename_cryptic_only", True)),
            max_preview_chars=int(ai_raw.get("max_preview_chars", 1800)),
            send_images=bool(ai_raw.get("send_images", False)),
        )

        downloads_dir = Path(str(data.get("downloads_dir", "~/Downloads"))).expanduser()
        cfg = cls(
            downloads_dir=downloads_dir,
            archive_dir_name=str(data.get("archive_dir_name", "_Archive")),
            folder_structure=str(data.get("folder_structure", "weekly")),
            date_source=str(data.get("date_source", "creation")),
            grace_days=int(data.get("grace_days", 7)),
            installer_grace_days=int(data.get("installer_grace_days", 3)),
            stale_installer_days=int(data.get("stale_installer_days", 30)),
            include_directories=bool(data.get("include_directories", False)),
            route_compressed_separately=bool(data.get("route_compressed_separately", True)),
            detect_duplicates=bool(data.get("detect_duplicates", True)),
            ignore_extensions={e.lower() for e in data.get("ignore_extensions", cls().ignore_extensions)},
            ignore_names={n.lower() for n in data.get("ignore_names", cls().ignore_names)},
            ignore_prefixes=tuple(data.get("ignore_prefixes", cls().ignore_prefixes)),
            installer_extensions={
                e.lower() for e in data.get("installer_extensions", cls().installer_extensions)
            },
            compressed_extensions={
                e.lower() for e in data.get("compressed_extensions", cls().compressed_extensions)
            },
            ai=ai_cfg,
        )
        cfg.validate()
        return cfg

    @classmethod
    def load(cls, path: Path | None = None) -> OrganizerConfig:
        if path is None:
            default_cfg = Path(__file__).resolve().parents[2] / "config.json"
            if default_cfg.exists():
                path = default_cfg
            else:
                cfg = cls()
                cfg.validate()
                return cfg
        with path.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
        return cls.from_dict(data)
