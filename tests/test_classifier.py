"""Unit tests for deterministic routing, ISO weekly bucketing, and duplicate quarantine."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

from downloads_organizer.classifier import (
    DuplicateIndex,
    classify_item,
    get_item_date,
    iso_week_bucket,
    parse_date_from_filename,
    sort_candidates_for_dedup,
    year_month_week_day_bucket,
)
from downloads_organizer.config import OrganizerConfig


def test_iso_week_bucket_same_month_and_cross_year() -> None:
    dt_mid = datetime(2026, 12, 25, 10, 0, tzinfo=timezone.utc)
    year, label = iso_week_bucket(dt_mid)
    assert year == "2026"
    assert label == "2026-W52 (Dec 21-27)"

    # Dec 30, 2026 is ISO week 53 spanning Dec 28 -> Jan 03
    dt_cross = datetime(2026, 12, 30, 10, 0, tzinfo=timezone.utc)
    year2, label2 = iso_week_bucket(dt_cross)
    assert year2 == "2026"
    assert label2 == "2026-W53 (Dec 28-Jan 03)"

    # Chronological sorting order is preserved lexicographically
    assert label < label2


def test_skip_active_temp_and_pinned_files(tmp_path: Path) -> None:
    cfg = OrganizerConfig(downloads_dir=tmp_path, grace_days=0)
    now = datetime.now().astimezone()

    crdownload = tmp_path / "model.bin.crdownload"
    crdownload.write_bytes(b"partial")
    pinned = tmp_path / "PIN_important_notes.pdf"
    pinned.write_bytes(b"keep me")
    office_lock = tmp_path / "~$draft.docx"
    office_lock.write_bytes(b"lock")

    assert classify_item(crdownload, cfg, now).action == "skip_ignored"
    assert classify_item(pinned, cfg, now).action == "skip_ignored"
    assert classify_item(office_lock, cfg, now).action == "skip_ignored"


def test_inbox_grace_period_and_installer_routing(tmp_path: Path) -> None:
    cfg = OrganizerConfig(downloads_dir=tmp_path, grace_days=7, installer_grace_days=3)

    pdf = tmp_path / "paper.pdf"
    pdf.write_bytes(b"pdf content")
    installer = tmp_path / "setup.exe"
    installer.write_bytes(b"MZ...")

    now = datetime.now().astimezone()
    # Immediately after creation: both stay in inbox
    assert classify_item(pdf, cfg, now).action == "skip_recent"
    assert classify_item(installer, cfg, now).action == "skip_recent"

    # 4 days later: installer moves to _Installers, PDF still stays in 7-day inbox
    four_days_later = now + timedelta(days=4)
    inst_decision = classify_item(installer, cfg, four_days_later)
    assert inst_decision.action == "move"
    assert inst_decision.rule == "disposable_installer"
    assert inst_decision.target_dir == tmp_path / "_Archive" / "_Installers"
    assert classify_item(pdf, cfg, four_days_later).action == "skip_recent"

    # 8 days later: PDF moves into weekly archive
    eight_days_later = now + timedelta(days=8)
    pdf_decision = classify_item(pdf, cfg, eight_days_later)
    assert pdf_decision.action == "move"
    assert pdf_decision.rule == "weekly_archive"
    assert pdf_decision.eligible_for_ai is True


def test_exact_duplicate_quarantine_prefers_original_name(tmp_path: Path) -> None:
    cfg = OrganizerConfig(downloads_dir=tmp_path, grace_days=0)
    payload = b"identical binary payload " * 100

    original = tmp_path / "notes.pdf"
    copy_file = tmp_path / "notes (1).pdf"
    original.write_bytes(payload)
    copy_file.write_bytes(payload)

    ordered = sort_candidates_for_dedup([copy_file, original])
    assert ordered[0] == original
    assert ordered[1] == copy_file

    dup_idx = DuplicateIndex()
    now = datetime.now().astimezone() + timedelta(days=1)

    d1 = classify_item(ordered[0], cfg, now, duplicate_index=dup_idx)
    d2 = classify_item(ordered[1], cfg, now, duplicate_index=dup_idx)

    assert d1.rule == "weekly_archive"
    assert d2.rule == "exact_duplicate"
    assert d2.target_dir == tmp_path / "_Archive" / "_Duplicates"
    assert d2.duplicate_of == original


def test_compressed_archives_and_directories(tmp_path: Path) -> None:
    cfg = OrganizerConfig(downloads_dir=tmp_path, grace_days=0, route_compressed_separately=True)
    archive = tmp_path / "dataset.zip"
    archive.write_bytes(b"PK\x03\x04")
    folder = tmp_path / "project_folder"
    folder.mkdir()

    now = datetime.now().astimezone() + timedelta(days=1)
    d_zip = classify_item(archive, cfg, now)
    d_dir = classify_item(folder, cfg, now)

    assert d_zip.action == "move"
    assert d_zip.target_dir == tmp_path / "_Archive" / "_Compressed"
    assert d_dir.action == "skip_directory"


def test_year_month_week_day_bucket_and_filename_date_parsing(tmp_path: Path) -> None:
    # Dec 2026 starts on Tuesday Dec 1
    assert year_month_week_day_bucket(datetime(2026, 12, 1, 10, 0, tzinfo=timezone.utc)) == (
        "2026",
        "12 - December",
        "Week 1 (Dec 01-06)",
        "2026-12-01 (Tue)",
    )
    assert year_month_week_day_bucket(datetime(2026, 12, 24, 22, 16, tzinfo=timezone.utc)) == (
        "2026",
        "12 - December",
        "Week 4 (Dec 21-27)",
        "2026-12-24 (Thu)",
    )
    assert year_month_week_day_bucket(datetime(2026, 12, 31, 9, 0, tzinfo=timezone.utc)) == (
        "2026",
        "12 - December",
        "Week 5 (Dec 28-31)",
        "2026-12-31 (Thu)",
    )

    parsed = parse_date_from_filename("Screenshot 2026-06-23 230020.png")
    assert parsed is not None
    assert (parsed.year, parsed.month, parsed.day) == (2026, 6, 23)

    parsed_compact = parse_date_from_filename("IMG_20220219_091754.png")
    assert parsed_compact is not None
    assert (parsed_compact.year, parsed_compact.month, parsed_compact.day) == (2022, 2, 19)

    assert parse_date_from_filename("8 kills.png") is None

    # Verify filename_then_earliest prefers filename date over newer CreationTime
    f = tmp_path / "Screenshot 2023-05-14 101112.png"
    f.write_bytes(b"png")
    dt = get_item_date(f, date_source="filename_then_earliest")
    assert (dt.year, dt.month, dt.day) == (2023, 5, 14)

    # Verify fallback to earlier LastWriteTime when OneDrive sync bumped CreationTime
    import os

    f2 = tmp_path / "achievements.png"
    f2.write_bytes(b"png2")
    old_ts = datetime(2022, 2, 20, 12, 0, tzinfo=timezone.utc).timestamp()
    os.utime(f2, (old_ts, old_ts))
    dt2 = get_item_date(f2, date_source="filename_then_earliest")
    assert (dt2.year, dt2.month, dt2.day) == (2022, 2, 20)

