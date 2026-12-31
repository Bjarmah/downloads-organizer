"""Planner, safe executor, undo manager, and Recycle Bin cleanup for downloads-organizer."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from datetime import datetime
import json
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any

from downloads_organizer.ai_enricher import AIEnricher, EnrichmentResult
from downloads_organizer.classifier import (
    DuplicateIndex,
    classify_item,
    get_file_created_at,
    get_item_date,
    is_cloud_only_placeholder,
    resolve_archive_date_dir,
    sha256_file,
    sort_candidates_for_dedup,
)
from downloads_organizer.config import OrganizerConfig

INSTALLER_DIR_KEYWORDS = {"setup", "setups", "software", "softwares", "installer", "installers"}


@dataclass(frozen=True)
class PlannedAction:
    """Represents a single planned move or skip for dry-run inspection or execution."""

    source: Path
    destination: Path | None
    action: str  # "move" | "skip_ignored" | "skip_recent" | "skip_directory"
    rule: str
    reason: str
    created_at: datetime
    size_bytes: int
    ai_result: EnrichmentResult | None = None
    duplicate_of: Path | None = None

    @property
    def renamed(self) -> bool:
        return self.destination is not None and self.destination.name != self.source.name


@dataclass
class OrganizationPlan:
    """Complete plan produced by scanning Downloads (side-effect free)."""

    downloads_dir: Path
    generated_at: datetime
    actions: list[PlannedAction] = field(default_factory=list)
    stale_installers: list[tuple[Path, float, int]] = field(default_factory=list)

    @property
    def moves(self) -> list[PlannedAction]:
        return [a for a in self.actions if a.action == "move" and a.destination is not None]

    @property
    def skips(self) -> list[PlannedAction]:
        return [a for a in self.actions if a.action != "move"]


def resolve_collision(target: Path, reserved: set[Path]) -> Path:
    """Avoid overwriting existing files or colliding with earlier moves in the same batch."""
    candidate = target
    counter = 2
    while candidate.exists() or candidate in reserved:
        candidate = target.with_name(f"{target.stem}_{counter}{target.suffix}")
        counter += 1
    reserved.add(candidate)
    return candidate


def find_stale_installers(config: OrganizerConfig, now: datetime) -> list[tuple[Path, float, int]]:
    """Return installers in _Archive/_Installers older than stale_installer_days."""
    installers_dir = config.archive_root / "_Installers"
    if not installers_dir.exists():
        return []

    stale: list[tuple[Path, float, int]] = []
    for item in sorted(installers_dir.iterdir()):
        if not item.is_file() or item.name.lower() in config.ignore_names:
            continue
        try:
            created = get_file_created_at(item)
            age_days = max(0.0, (now - created).total_seconds() / 86400.0)
            if age_days >= config.stale_installer_days:
                stale.append((item, age_days, item.stat().st_size))
        except OSError:
            continue
    return stale


def build_plan(
    config: OrganizerConfig,
    now: datetime | None = None,
    enricher: AIEnricher | None = None,
) -> OrganizationPlan:
    """Scan Downloads and build a complete, deterministic + AI-enriched plan without moving files."""
    current_time = now or datetime.now().astimezone()
    downloads = config.downloads_dir
    if not downloads.exists():
        raise FileNotFoundError(f"Downloads directory does not exist: {downloads}")

    active_enricher = enricher or AIEnricher(config.ai)

    dup_index: DuplicateIndex | None = None
    if config.detect_duplicates:
        dup_index = DuplicateIndex()
        dup_index.register_existing_tree(
            config.archive_root,
            exclude_dir_names={"_logs", "_Duplicates"},
        )

    top_level_items = list(downloads.iterdir())
    # Keep directories separate from files during dedup ordering
    file_items = sort_candidates_for_dedup(
        [p for p in top_level_items if p.is_file()], date_source=config.date_source
    )
    dir_items = sorted([p for p in top_level_items if p.is_dir()], key=lambda p: p.name.lower())
    ordered_items = file_items + dir_items

    reserved_targets: set[Path] = set()
    actions: list[PlannedAction] = []

    for item in ordered_items:
        try:
            size_bytes = item.stat().st_size if item.is_file() else 0
        except OSError:
            size_bytes = 0

        decision = classify_item(item, config, current_time, duplicate_index=dup_index)
        if decision.action != "move" or decision.target_dir is None:
            actions.append(
                PlannedAction(
                    source=item,
                    destination=None,
                    action=decision.action,
                    rule=decision.rule,
                    reason=decision.reason,
                    created_at=decision.created_at,
                    size_bytes=size_bytes,
                )
            )
            continue

        target_dir = decision.target_dir
        target_name = item.name
        rule = decision.rule
        reason = decision.reason
        ai_result: EnrichmentResult | None = None

        if decision.eligible_for_ai and config.ai.enabled and item.is_file():
            ai_result = active_enricher.enrich_file(item)
            if ai_result.accepted:
                if ai_result.suggested_filename:
                    target_name = ai_result.suggested_filename
                if ai_result.category:
                    if config.ai.route_mode == "category_root":
                        target_dir = config.archive_root / "_Smart" / ai_result.category
                    else:
                        target_dir = target_dir / ai_result.category
                rule = f"{decision.rule}+ai"
                reason = (
                    f"AI ({ai_result.backend_used}, conf={ai_result.confidence:.2f}): "
                    f"{ai_result.reason}"
                )

        final_dest = resolve_collision(target_dir / target_name, reserved_targets)
        actions.append(
            PlannedAction(
                source=item,
                destination=final_dest,
                action="move",
                rule=rule,
                reason=reason,
                created_at=decision.created_at,
                size_bytes=size_bytes,
                ai_result=ai_result,
                duplicate_of=decision.duplicate_of,
            )
        )

    stale_installers = find_stale_installers(config, current_time)
    return OrganizationPlan(
        downloads_dir=downloads,
        generated_at=current_time,
        actions=actions,
        stale_installers=stale_installers,
    )


def build_ingest_plan(
    config: OrganizerConfig,
    source_folders: list[Path],
    now: datetime | None = None,
    enricher: AIEnricher | None = None,
) -> OrganizationPlan:
    """Plan migrating legacy date-range folders into _Archive without unpacking nested subdirectories.

    - Top-level loose files inside each source folder are classified with grace_days=0 through
      the full deterministic + duplicate + AI pipeline.
    - Top-level subdirectories inside each source folder are kept intact as whole folder units
      (routing setup/software folders to _Archive/_Installers and others to their ISO week).
    """
    current_time = now or datetime.now().astimezone()
    active_enricher = enricher or AIEnricher(config.ai)

    ingest_cfg = replace(config, grace_days=0, installer_grace_days=0)

    dup_index: DuplicateIndex | None = None
    if ingest_cfg.detect_duplicates:
        dup_index = DuplicateIndex()
        dup_index.register_existing_tree(
            ingest_cfg.archive_root,
            exclude_dir_names={"_logs", "_Duplicates"},
        )
        # Also register current top-level files in Downloads inbox so we don't duplicate them
        if ingest_cfg.downloads_dir.exists():
            for inbox_item in ingest_cfg.downloads_dir.iterdir():
                if inbox_item.is_file():
                    dup_index.check_and_register(inbox_item)

    reserved_targets: set[Path] = set()
    actions: list[PlannedAction] = []

    for folder in source_folders:
        resolved_folder = folder.expanduser()
        if not resolved_folder.exists() or not resolved_folder.is_dir():
            raise FileNotFoundError(f"Ingest source folder not found: {resolved_folder}")
        if resolved_folder.resolve() == ingest_cfg.archive_root.resolve():
            raise ValueError("Cannot ingest _Archive into itself.")

        children = list(resolved_folder.iterdir())
        file_items = sort_candidates_for_dedup(
            [p for p in children if p.is_file()], date_source=ingest_cfg.date_source
        )
        dir_items = sorted([p for p in children if p.is_dir()], key=lambda p: p.name.lower())

        for item in file_items:
            try:
                size_bytes = item.stat().st_size
            except OSError:
                size_bytes = 0

            decision = classify_item(item, ingest_cfg, current_time, duplicate_index=dup_index)
            if decision.action != "move" or decision.target_dir is None:
                actions.append(
                    PlannedAction(
                        source=item,
                        destination=None,
                        action=decision.action,
                        rule=decision.rule,
                        reason=decision.reason,
                        created_at=decision.created_at,
                        size_bytes=size_bytes,
                    )
                )
                continue

            target_dir = decision.target_dir
            target_name = item.name
            rule = decision.rule
            reason = decision.reason
            ai_result: EnrichmentResult | None = None

            if decision.eligible_for_ai and ingest_cfg.ai.enabled:
                ai_result = active_enricher.enrich_file(item)
                if ai_result.accepted:
                    if ai_result.suggested_filename:
                        target_name = ai_result.suggested_filename
                    if ai_result.category:
                        if ingest_cfg.ai.route_mode == "category_root":
                            target_dir = ingest_cfg.archive_root / "_Smart" / ai_result.category
                        else:
                            target_dir = target_dir / ai_result.category
                    rule = f"{decision.rule}+ai"
                    reason = (
                        f"AI ({ai_result.backend_used}, conf={ai_result.confidence:.2f}): "
                        f"{ai_result.reason}"
                    )

            final_dest = resolve_collision(target_dir / target_name, reserved_targets)
            actions.append(
                PlannedAction(
                    source=item,
                    destination=final_dest,
                    action="move",
                    rule=rule,
                    reason=reason,
                    created_at=decision.created_at,
                    size_bytes=size_bytes,
                    ai_result=ai_result,
                    duplicate_of=decision.duplicate_of,
                )
            )

        for subdir in dir_items:
            created_at = get_item_date(subdir, date_source=ingest_cfg.date_source)
            if subdir.name.strip().lower() in INSTALLER_DIR_KEYWORDS:
                target_dir = ingest_cfg.archive_root / "_Installers"
                rule = "intact_installer_folder"
                reason = "Subfolder moved intact to _Installers (not unpacked)"
            else:
                target_dir, date_label = resolve_archive_date_dir(
                    ingest_cfg.archive_root, created_at, ingest_cfg.folder_structure
                )
                rule = "intact_subfolder"
                reason = f"Subfolder moved intact to {date_label} (not unpacked)"

            final_dest = resolve_collision(target_dir / subdir.name, reserved_targets)
            actions.append(
                PlannedAction(
                    source=subdir,
                    destination=final_dest,
                    action="move",
                    rule=rule,
                    reason=reason,
                    created_at=created_at,
                    size_bytes=0,
                )
            )

    stale_installers = find_stale_installers(config, current_time)
    return OrganizationPlan(
        downloads_dir=config.downloads_dir,
        generated_at=current_time,
        actions=actions,
        stale_installers=stale_installers,
    )


def remove_empty_folders(folders: list[Path]) -> list[Path]:
    """Remove source folders only if they are completely empty after ingestion."""
    removed: list[Path] = []
    for folder in folders:
        if folder.exists() and folder.is_dir():
            try:
                if not any(folder.iterdir()):
                    folder.rmdir()
                    removed.append(folder)
            except OSError:
                continue
    return removed


def execute_plan(plan: OrganizationPlan, config: OrganizerConfig) -> tuple[Path | None, list[dict[str, Any]], list[dict[str, Any]]]:
    """Execute planned moves safely and persist a JSON undo manifest."""
    moves = plan.moves
    if not moves:
        return None, [], []

    completed: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    reserved_runtime: set[Path] = set()

    for action in moves:
        assert action.destination is not None
        dest = resolve_collision(action.destination, reserved_runtime)
        try:
            file_hash = (
                sha256_file(action.source)
                if (action.source.is_file() and not is_cloud_only_placeholder(action.source))
                else None
            )
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(action.source), str(dest))
            record: dict[str, Any] = {
                "source": str(action.source),
                "destination": str(dest),
                "rule": action.rule,
                "reason": action.reason,
                "size_bytes": action.size_bytes,
                "sha256": file_hash,
                "created_at": action.created_at.isoformat(),
            }
            if action.ai_result is not None:
                record["ai"] = {
                    "backend": action.ai_result.backend_used,
                    "is_cryptic": action.ai_result.is_cryptic,
                    "accepted": action.ai_result.accepted,
                    "category": action.ai_result.category,
                    "confidence": action.ai_result.confidence,
                    "fallback_note": action.ai_result.fallback_note,
                }
            completed.append(record)
        except OSError as exc:
            errors.append(
                {
                    "source": str(action.source),
                    "destination": str(dest),
                    "error": str(exc),
                }
            )

    if not completed:
        return None, completed, errors

    config.logs_dir.mkdir(parents=True, exist_ok=True)
    stamp = plan.generated_at.strftime("%Y%m%d_%H%M%S_%f")
    manifest_path = config.logs_dir / f"run_{stamp}.json"
    manifest = {
        "schema_version": 1,
        "run_at": plan.generated_at.isoformat(),
        "downloads_dir": str(plan.downloads_dir),
        "undone_at": None,
        "moves": completed,
        "errors": errors,
    }
    with manifest_path.open("w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)

    return manifest_path, completed, errors


def list_manifests(config: OrganizerConfig, include_undone: bool = False) -> list[Path]:
    """Return run manifests newest-first."""
    if not config.logs_dir.exists():
        return []
    candidates = sorted(config.logs_dir.glob("run_*.json"), reverse=True)
    if include_undone:
        return candidates
    active: list[Path] = []
    for path in candidates:
        try:
            with path.open("r", encoding="utf-8") as fh:
                data = json.load(fh)
            if not data.get("undone_at"):
                active.append(path)
        except (OSError, json.JSONDecodeError):
            continue
    return active


def _prune_empty_dirs(start_dir: Path, stop_at: Path) -> None:
    """Remove empty parent directories up to (but never including) stop_at."""
    current = start_dir
    stop_resolved = stop_at.resolve()
    while True:
        try:
            resolved = current.resolve()
        except OSError:
            break
        if resolved == stop_resolved or stop_resolved not in resolved.parents:
            break
        try:
            current.rmdir()
        except OSError:
            break
        current = current.parent


def undo_run(
    config: OrganizerConfig,
    manifest_path: Path | None = None,
    dry_run: bool = False,
) -> tuple[Path, list[dict[str, Any]], list[dict[str, Any]]]:
    """Reverse all moves from a previous run manifest without overwriting existing files."""
    if manifest_path is None:
        manifests = list_manifests(config, include_undone=False)
        if not manifests:
            raise FileNotFoundError("No active run manifests found to undo.")
        manifest_path = manifests[0]

    with manifest_path.open("r", encoding="utf-8") as fh:
        manifest = json.load(fh)

    if manifest.get("undone_at") and not dry_run:
        raise RuntimeError(f"Manifest was already undone at {manifest['undone_at']}: {manifest_path}")

    restored: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []

    for entry in reversed(manifest.get("moves", [])):
        src = Path(entry["source"])
        dst = Path(entry["destination"])
        if not dst.exists():
            skipped.append({"destination": str(dst), "source": str(src), "reason": "Destination file missing"})
            continue
        if src.exists():
            skipped.append(
                {
                    "destination": str(dst),
                    "source": str(src),
                    "reason": "Original path already exists; refused to overwrite",
                }
            )
            continue

        if not dry_run:
            src.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(dst), str(src))
            _prune_empty_dirs(dst.parent, config.archive_root)
        restored.append({"from": str(dst), "to": str(src)})

    if not dry_run:
        manifest["undone_at"] = datetime.now().astimezone().isoformat()
        with manifest_path.open("w", encoding="utf-8") as fh:
            json.dump(manifest, fh, indent=2)

    return manifest_path, restored, skipped


def send_to_recycle_bin(path: Path) -> None:
    """Move a file to the Windows Recycle Bin safely instead of permanently unlinking it."""
    if sys.platform != "win32":
        raise RuntimeError("Recycle Bin cleanup is implemented for Windows hosts only.")
    escaped = str(path.resolve()).replace("'", "''")
    ps_cmd = (
        "Add-Type -AssemblyName Microsoft.VisualBasic; "
        f"[Microsoft.VisualBasic.FileIO.FileSystem]::DeleteFile("
        f"'{escaped}', 'OnlyErrorDialogs', 'SendToRecycleBin')"
    )
    proc = subprocess.run(
        ["powershell", "-NoProfile", "-NonInteractive", "-Command", ps_cmd],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.strip() or f"Failed to recycle {path}")


def cleanup_stale_installers(
    config: OrganizerConfig,
    dry_run: bool = True,
    now: datetime | None = None,
) -> list[tuple[Path, float, int]]:
    """Preview or send stale installers older than stale_installer_days to the Recycle Bin."""
    current_time = now or datetime.now().astimezone()
    stale = find_stale_installers(config, current_time)
    if not dry_run:
        for path, _, _ in stale:
            send_to_recycle_bin(path)
    return stale
