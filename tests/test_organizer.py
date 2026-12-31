"""End-to-end tests for dry-run, apply, collision safety, AI routing, and full undo."""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

from PIL import Image

from downloads_organizer.config import AIConfig, OrganizerConfig
from downloads_organizer.organizer import (
    build_ingest_plan,
    build_plan,
    execute_plan,
    remove_empty_folders,
    undo_run,
)


def test_end_to_end_dry_run_apply_and_undo(tmp_path: Path) -> None:
    downloads = tmp_path / "Downloads"
    downloads.mkdir()

    # 1. Cryptic text invoice -> AI renames & categorizes into Receipts
    invoice = downloads / "document (1).txt"
    invoice.write_text(
        "Cloud Computing Tax Invoice\nOrder #44120\nSubtotal: $50\nAmount Paid: $50\n",
        encoding="utf-8",
    )

    # 2. Descriptive file -> bypasses AI, goes directly into weekly bucket
    thesis = downloads / "MPhil_Thesis_Chapter1.txt"
    thesis.write_text("Chapter 1: Background on representation learning.", encoding="utf-8")

    # 3. Cryptic screenshot PNG -> AI classifies as Screenshots
    shot = downloads / "Screenshot 2026-12-01 120000.png"
    Image.new("RGB", (1920, 1080), color=(30, 40, 50)).save(shot)

    # 4. Installer -> goes to _Archive/_Installers
    setup = downloads / "vscode_setup.exe"
    setup.write_bytes(b"MZ_installer_payload")

    # 5. Exact duplicate of thesis -> goes to _Archive/_Duplicates
    thesis_dup = downloads / "MPhil_Thesis_Chapter1 (1).txt"
    thesis_dup.write_text("Chapter 1: Background on representation learning.", encoding="utf-8")

    # 6. Active browser download -> stays untouched
    active = downloads / "weights.pt.crdownload"
    active.write_bytes(b"downloading...")

    cfg = OrganizerConfig(
        downloads_dir=downloads,
        grace_days=7,
        installer_grace_days=3,
        ai=AIConfig(enabled=True, backend="heuristic", route_mode="weekly_subfolder"),
    )

    future_now = datetime.now().astimezone() + timedelta(days=10)

    # Dry-run must NOT modify the filesystem
    plan = build_plan(cfg, now=future_now)
    assert len(plan.moves) == 5
    assert not cfg.archive_root.exists()
    assert invoice.exists() and thesis.exists() and shot.exists() and setup.exists() and thesis_dup.exists()

    # Apply moves
    manifest_path, completed, errors = execute_plan(plan, cfg)
    assert errors == []
    assert len(completed) == 5
    assert manifest_path is not None and manifest_path.exists()

    # Active download stays in root; archived items moved out
    assert active.exists()
    assert not invoice.exists()
    assert not thesis.exists()
    assert not setup.exists()
    assert not thesis_dup.exists()

    # Check destinations
    assert (cfg.archive_root / "_Installers" / "vscode_setup.exe").exists()
    assert (cfg.archive_root / "_Duplicates" / "MPhil_Thesis_Chapter1 (1).txt").exists()

    # Check AI-renamed invoice landed in Receipts subfolder under weekly folder
    receipt_files = list(cfg.archive_root.rglob("Receipts/*.txt"))
    assert len(receipt_files) == 1
    assert receipt_files[0].name.startswith("Receipt_")

    # Check screenshot landed in Screenshots subfolder under weekly folder
    screenshot_files = list(cfg.archive_root.rglob("Screenshots/*.png"))
    assert len(screenshot_files) == 1

    # Undo restores EVERY single file back to exact original name and path
    used_manifest, restored, skipped = undo_run(cfg)
    assert used_manifest == manifest_path
    assert skipped == []
    assert len(restored) == 5

    assert invoice.exists()
    assert thesis.exists()
    assert shot.exists()
    assert setup.exists()
    assert thesis_dup.exists()
    assert active.exists()


def test_collision_avoidance_never_overwrites_existing_archive_file(tmp_path: Path) -> None:
    downloads = tmp_path / "Downloads"
    downloads.mkdir()

    cfg = OrganizerConfig(
        downloads_dir=downloads,
        grace_days=0,
        detect_duplicates=False,
        ai=AIConfig(enabled=False),
    )

    installers_dir = cfg.archive_root / "_Installers"
    installers_dir.mkdir(parents=True)
    existing = installers_dir / "tool.exe"
    existing.write_bytes(b"old version")

    incoming = downloads / "tool.exe"
    incoming.write_bytes(b"new version")

    future_now = datetime.now().astimezone() + timedelta(days=5)
    plan = build_plan(cfg, now=future_now)
    _, completed, errors = execute_plan(plan, cfg)

    assert errors == []
    assert len(completed) == 1
    assert existing.read_bytes() == b"old version"
    assert (installers_dir / "tool_2.exe").read_bytes() == b"new version"


def test_ingest_legacy_folder_preserves_subfolders_and_supports_full_undo(tmp_path: Path) -> None:
    downloads = tmp_path / "Downloads"
    downloads.mkdir()

    legacy = downloads / "01.10.2026 - 24.10.2026"
    legacy.mkdir()

    loose_doc = legacy / "Lecture_Notes_Week3.txt"
    loose_doc.write_text("Notes on transformers.", encoding="utf-8")

    loose_installer = legacy / "tool_setup.exe"
    loose_installer.write_bytes(b"MZ...")

    nested_software = legacy / "softwares"
    nested_software.mkdir()
    nested_inner = nested_software / "app_v1" / "readme.txt"
    nested_inner.parent.mkdir(parents=True)
    nested_inner.write_text("keep folder hierarchy intact", encoding="utf-8")

    nested_project = legacy / "STA"
    nested_project.mkdir()
    (nested_project / "data.csv").write_text("a,b\n1,2\n", encoding="utf-8")

    cfg = OrganizerConfig(
        downloads_dir=downloads,
        grace_days=7,
        ai=AIConfig(enabled=True, backend="heuristic"),
    )

    plan = build_ingest_plan(cfg, [legacy])
    assert len(plan.moves) == 4

    manifest_path, completed, errors = execute_plan(plan, cfg)
    assert errors == []
    assert len(completed) == 4
    assert manifest_path is not None

    removed = remove_empty_folders([legacy])
    assert removed == [legacy]
    assert not legacy.exists()

    # Subfolders must remain completely intact (not flattened)
    assert (cfg.archive_root / "_Installers" / "softwares" / "app_v1" / "readme.txt").exists()
    assert (cfg.archive_root / "_Installers" / "tool_setup.exe").exists()
    sta_matches = list(cfg.archive_root.rglob("STA/data.csv"))
    assert len(sta_matches) == 1

    # Undo restores loose files AND intact subfolders back inside recreated legacy folder
    _, restored, skipped = undo_run(cfg, manifest_path=manifest_path)
    assert skipped == []
    assert len(restored) == 4
    assert loose_doc.exists()
    assert loose_installer.exists()
    assert nested_inner.exists()
    assert (nested_project / "data.csv").exists()


def test_screenshots_year_month_week_day_organize_and_merge_ingest(tmp_path: Path) -> None:
    active_dir = tmp_path / "Screenshots 1"
    legacy_dir = tmp_path / "Screenshots"
    active_dir.mkdir()
    legacy_dir.mkdir()

    # Recent screenshot (within 3-day grace period) stays in root inbox
    recent = active_dir / "Screenshot 2026-12-24 221633.png"
    recent.write_bytes(b"recent_png")

    # Older screenshot in active folder -> archived to 2026 / 12 - December / Week 2 / 2026-12-10
    older = active_dir / "Screenshot 2026-12-10 150000.png"
    older.write_bytes(b"older_png")

    # Legacy screenshot + subfolder -> merged into active_dir/_Archive
    legacy_shot = legacy_dir / "Screenshot 2023-04-05 090000.png"
    legacy_shot.write_bytes(b"legacy_2023_png")
    legacy_dup = legacy_dir / "Screenshot 2026-12-10 150000 (1).png"
    legacy_dup.write_bytes(b"older_png")
    legacy_sub = legacy_dir / "programming lesson 1"
    legacy_sub.mkdir()
    (legacy_sub / "slide1.png").write_bytes(b"slide")

    cfg = OrganizerConfig(
        downloads_dir=active_dir,
        folder_structure="year_month_week_day",
        date_source="filename_then_earliest",
        grace_days=3,
        route_compressed_separately=False,
        ai=AIConfig(enabled=False),
    )

    now = datetime(2026, 12, 25, 18, 0).astimezone()
    plan1 = build_plan(cfg, now=now)
    _, completed1, errors1 = execute_plan(plan1, cfg)
    assert errors1 == []
    assert len(completed1) == 1
    assert recent.exists()
    assert (
        cfg.archive_root
        / "2026"
        / "12 - December"
        / "Week 2 (Dec 07-13)"
        / "2026-12-10 (Thu)"
        / "Screenshot 2026-12-10 150000.png"
    ).exists()

    # Merge legacy folder into active_dir/_Archive
    plan2 = build_ingest_plan(cfg, [legacy_dir], now=now)
    _, completed2, errors2 = execute_plan(plan2, cfg)
    assert errors2 == []
    assert len(completed2) == 3
    assert remove_empty_folders([legacy_dir]) == [legacy_dir]

    assert (
        cfg.archive_root
        / "2023"
        / "04 - April"
        / "Week 2 (Apr 03-09)"
        / "2023-04-05 (Wed)"
        / "Screenshot 2023-04-05 090000.png"
    ).exists()
    assert (cfg.archive_root / "_Duplicates" / "Screenshot 2026-12-10 150000 (1).png").exists()
    assert list(cfg.archive_root.rglob("programming lesson 1/slide1.png"))


