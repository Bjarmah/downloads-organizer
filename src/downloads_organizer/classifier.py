"""Deterministic classification, ISO weekly bucketing, and size-bucketed deduplication."""

from __future__ import annotations

from collections import defaultdict
import calendar
from dataclasses import dataclass
from datetime import date, datetime, timedelta
import hashlib
from pathlib import Path
import re

from downloads_organizer.config import OrganizerConfig

BROWSER_COPY_SUFFIX_RE = re.compile(r"(?:\s*\(\d+\)|\s*-\s*Copy(?:\s*\(\d+\))?)$", re.IGNORECASE)
# Matches YYYY-MM-DD, YYYY_MM_DD, or YYYYMMDD preceded/followed by non-digits (e.g. Screenshot 2026-12-24, IMG_20260722_...)
FILENAME_DATE_RE = re.compile(
    r"(?<!\d)(20\d{2})[-_]?([01]\d)[-_]?([0-3]\d)(?!\d)"
)
# Windows Files On-Demand / OneDrive placeholder attributes:
# OFFLINE (0x1000) | RECALL_ON_OPEN (0x40000) | RECALL_ON_DATA_ACCESS (0x400000)
CLOUD_PLACEHOLDER_MASK = 0x00001000 | 0x00040000 | 0x00400000


@dataclass(frozen=True)
class DeterministicDecision:
    """Result of the deterministic routing pipeline for one item."""

    action: str  # "move" | "skip_ignored" | "skip_recent" | "skip_directory"
    rule: str    # e.g. "weekly_archive", "installer", "compressed", "duplicate", "temp_download"
    target_dir: Path | None
    reason: str
    created_at: datetime
    duplicate_of: Path | None = None
    eligible_for_ai: bool = False


def is_cloud_only_placeholder(path: Path) -> bool:
    """True if a Windows OneDrive file is cloud-only (reading it would force a download)."""
    try:
        attrs = getattr(path.stat(), "st_file_attributes", 0)
    except OSError:
        return False
    return bool(attrs & CLOUD_PLACEHOLDER_MASK)


def get_file_created_at(path: Path) -> datetime:
    """Return local timezone-aware creation timestamp (Windows CreationTime)."""
    st = path.stat()
    ts = getattr(st, "st_birthtime", None)
    if ts is None:
        ts = st.st_ctime
    return datetime.fromtimestamp(ts).astimezone()


def parse_date_from_filename(filename: str, max_year: int | None = None) -> datetime | None:
    """Extract a valid calendar date from filenames like 'Screenshot 2026-12-24 221633.png'."""
    upper_year = max_year or (datetime.now().year + 1)
    for match in FILENAME_DATE_RE.finditer(filename):
        year, month, day = int(match.group(1)), int(match.group(2)), int(match.group(3))
        if not (2000 <= year <= upper_year):
            continue
        try:
            dt = datetime(year, month, day, 12, 0, 0).astimezone()
            return dt
        except ValueError:
            continue
    return None


def get_item_date(path: Path, date_source: str = "creation") -> datetime:
    """Return the effective local timestamp for bucketing and age checks.

    - 'creation': Windows CreationTime (ideal for Downloads).
    - 'filename_then_earliest': Filename date if present, otherwise min(CreationTime, LastWriteTime)
      so OneDrive sync resets of CreationTime preserve true historical capture dates.
    """
    st = path.stat()
    birth_ts = getattr(st, "st_birthtime", None)
    if birth_ts is None:
        birth_ts = st.st_ctime
    created_dt = datetime.fromtimestamp(birth_ts).astimezone()

    if date_source != "filename_then_earliest":
        return created_dt

    parsed = parse_date_from_filename(path.name)
    if parsed is not None:
        return parsed

    modified_dt = datetime.fromtimestamp(st.st_mtime).astimezone()
    return min(created_dt, modified_dt)


def iso_week_bucket(dt: datetime) -> tuple[str, str]:
    """Return (iso_year_folder, sortable_week_folder) for a datetime.

    Examples:
        2026-12-25 -> ("2026", "2026-W52 (Dec 21-27)")
        2026-12-30 -> ("2026", "2026-W53 (Dec 28-Jan 03)")
    """
    iso_year, iso_week, iso_weekday = dt.isocalendar()
    week_start = (dt - timedelta(days=iso_weekday - 1)).date()
    week_end = week_start + timedelta(days=6)

    start_label = week_start.strftime("%b %d")
    if week_start.month == week_end.month:
        end_label = week_end.strftime("%d")
    else:
        end_label = week_end.strftime("%b %d")

    return str(iso_year), f"{iso_year}-W{iso_week:02d} ({start_label}-{end_label})"


def year_month_week_day_bucket(dt: datetime) -> tuple[str, str, str, str]:
    """Return sortable (year, month, week-of-month, day) folder segments clipped to the month.

    Calendar weeks run Monday-Sunday clipped to month boundaries so every date stays strictly
    inside its calendar month folder.

    Example:
        2026-12-24 -> ("2026", "12 - December", "Week 4 (Dec 21-27)", "2026-12-24 (Thu)")
    """
    d = dt.date()
    year_folder = f"{d.year}"
    month_folder = f"{d.month:02d} - {d.strftime('%B')}"

    first_of_month = date(d.year, d.month, 1)
    last_day = calendar.monthrange(d.year, d.month)[1]
    last_of_month = date(d.year, d.month, last_day)

    # Offset of the 1st of the month from Monday (0=Mon .. 6=Sun)
    week_of_month = (d.day + first_of_month.weekday() - 1) // 7 + 1

    monday = d - timedelta(days=d.weekday())
    sunday = monday + timedelta(days=6)
    clipped_start = max(first_of_month, monday)
    clipped_end = min(last_of_month, sunday)

    month_abbr = d.strftime("%b")
    if clipped_start == clipped_end:
        range_label = f"{month_abbr} {clipped_start.day:02d}"
    else:
        range_label = f"{month_abbr} {clipped_start.day:02d}-{clipped_end.day:02d}"

    week_folder = f"Week {week_of_month} ({range_label})"
    day_folder = f"{d.isoformat()} ({d.strftime('%a')})"
    return year_folder, month_folder, week_folder, day_folder


def resolve_archive_date_dir(archive_root: Path, dt: datetime, folder_structure: str) -> tuple[Path, str]:
    """Build target archive directory and human-readable label for the configured hierarchy."""
    if folder_structure == "year_month_week_day":
        year_f, month_f, week_f, day_f = year_month_week_day_bucket(dt)
        return archive_root / year_f / month_f / week_f / day_f, f"{year_f}/{month_f}/{week_f}/{day_f}"
    iso_year, week_label = iso_week_bucket(dt)
    return archive_root / iso_year / week_label, week_label


def has_browser_copy_suffix(path: Path) -> bool:
    """True for browser-generated duplicate names like 'report (1).pdf' or 'notes - Copy.txt'."""
    return bool(BROWSER_COPY_SUFFIX_RE.search(path.stem))


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Stream-hash a file with SHA-256 so large files never blow up RAM."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


class DuplicateIndex:
    """Fast two-stage duplicate detector (byte-size prefilter -> lazy SHA-256).

    Scanning Downloads + _Archive only computes SHA-256 hashes when two files share the exact
    same non-zero byte size, keeping dry-runs and daily tasks nearly instantaneous.
    """

    def __init__(self) -> None:
        self._by_size: dict[int, list[Path]] = defaultdict(list)
        self._hash_cache: dict[Path, str] = {}

    def register_existing_tree(self, root: Path, exclude_dir_names: set[str] | None = None) -> None:
        if not root.exists():
            return
        excluded = {name.lower() for name in (exclude_dir_names or set())}
        for item in root.rglob("*"):
            if not item.is_file():
                continue
            rel_parts = {part.lower() for part in item.relative_to(root).parts[:-1]}
            if rel_parts & excluded:
                continue
            self._add_path(item)

    def _add_path(self, path: Path) -> None:
        try:
            size = path.stat().st_size
        except OSError:
            return
        if size <= 0:
            return
        self._by_size[size].append(path)

    def _get_hash(self, path: Path) -> str | None:
        if path in self._hash_cache:
            return self._hash_cache[path]
        if is_cloud_only_placeholder(path):
            return None
        try:
            digest = sha256_file(path)
        except OSError:
            return None
        self._hash_cache[path] = digest
        return digest

    def check_and_register(self, candidate: Path) -> Path | None:
        """Return an existing identical file if candidate is a duplicate; else register it."""
        try:
            size = candidate.stat().st_size
        except OSError:
            return None
        if size <= 0:
            return None

        same_size = self._by_size.get(size, [])
        if same_size:
            cand_hash = self._get_hash(candidate)
            if cand_hash is not None:
                for existing in same_size:
                    if existing == candidate:
                        continue
                    if self._get_hash(existing) == cand_hash:
                        return existing

        self._by_size[size].append(candidate)
        return None


def _is_ignored_file(path: Path, config: OrganizerConfig) -> str | None:
    name_lower = path.name.lower()
    if name_lower == config.archive_dir_name.lower():
        return "archive_root"
    if name_lower in config.ignore_names:
        return "system_file"
    if any(path.name.startswith(prefix) for prefix in config.ignore_prefixes):
        return "ignored_prefix"
    if path.suffix.lower() in config.ignore_extensions:
        return "active_or_temp_download"
    return None


def classify_item(
    path: Path,
    config: OrganizerConfig,
    now: datetime,
    duplicate_index: DuplicateIndex | None = None,
) -> DeterministicDecision:
    """Apply deterministic routing rules to a single top-level item."""
    created_at = get_item_date(path, date_source=config.date_source)
    age_days = max(0.0, (now - created_at).total_seconds() / 86400.0)

    ignored_reason = _is_ignored_file(path, config)
    if ignored_reason is not None:
        return DeterministicDecision(
            action="skip_ignored",
            rule=ignored_reason,
            target_dir=None,
            reason=f"Ignored ({ignored_reason})",
            created_at=created_at,
        )

    if path.is_dir():
        if not config.include_directories:
            return DeterministicDecision(
                action="skip_directory",
                rule="directory_preserved",
                target_dir=None,
                reason="Directories are kept in root folder by default",
                created_at=created_at,
            )
        if age_days < config.grace_days:
            return DeterministicDecision(
                action="skip_recent",
                rule="inbox_grace_period",
                target_dir=None,
                reason=f"Within {config.grace_days}-day inbox grace period ({age_days:.1f}d old)",
                created_at=created_at,
            )
        target_dir, label = resolve_archive_date_dir(
            config.archive_root, created_at, config.folder_structure
        )
        return DeterministicDecision(
            action="move",
            rule="date_archive_dir" if config.folder_structure != "weekly" else "weekly_archive_dir",
            target_dir=target_dir,
            reason=f"Directory archived to {label}",
            created_at=created_at,
        )

    suffix = path.suffix.lower()

    # 1. Disposable installers get their own bucket and shorter configurable grace period.
    if suffix in config.installer_extensions:
        if age_days < config.installer_grace_days:
            return DeterministicDecision(
                action="skip_recent",
                rule="installer_grace_period",
                target_dir=None,
                reason=(
                    f"Installer within {config.installer_grace_days}-day grace period "
                    f"({age_days:.1f}d old)"
                ),
                created_at=created_at,
            )
        return DeterministicDecision(
            action="move",
            rule="disposable_installer",
            target_dir=config.archive_root / "_Installers",
            reason="Installer quarantined to _Installers for easy cleanup",
            created_at=created_at,
        )

    # 2. Inbox rolling grace period for all non-installer files.
    if age_days < config.grace_days:
        return DeterministicDecision(
            action="skip_recent",
            rule="inbox_grace_period",
            target_dir=None,
            reason=f"Within {config.grace_days}-day inbox grace period ({age_days:.1f}d old)",
            created_at=created_at,
        )

    # 3. Exact duplicate quarantine (lossless: moves duplicate copy to _Duplicates).
    if config.detect_duplicates and duplicate_index is not None:
        dup_of = duplicate_index.check_and_register(path)
        if dup_of is not None:
            return DeterministicDecision(
                action="move",
                rule="exact_duplicate",
                target_dir=config.archive_root / "_Duplicates",
                reason=f"Exact SHA-256 duplicate of {dup_of.name}",
                created_at=created_at,
                duplicate_of=dup_of,
            )

    # 4. Compressed archives separated from daily documents (configurable).
    if config.route_compressed_separately and suffix in config.compressed_extensions:
        return DeterministicDecision(
            action="move",
            rule="compressed_archive",
            target_dir=config.archive_root / "_Compressed",
            reason="Compressed archive routed to _Compressed",
            created_at=created_at,
        )

    # 5. Default: chronological bucket (weekly OR year/month/week/day), eligible for optional AI enrichment.
    target_dir, label = resolve_archive_date_dir(
        config.archive_root, created_at, config.folder_structure
    )
    return DeterministicDecision(
        action="move",
        rule="weekly_archive" if config.folder_structure == "weekly" else "date_archive",
        target_dir=target_dir,
        reason=f"Archived into {label}",
        created_at=created_at,
        eligible_for_ai=True,
    )


def sort_candidates_for_dedup(paths: list[Path], date_source: str = "creation") -> list[Path]:
    """Order candidates so clean/older originals are registered before '(1)' copies."""
    return sorted(
        paths,
        key=lambda p: (
            has_browser_copy_suffix(p),
            get_item_date(p, date_source=date_source).timestamp(),
            p.name.lower(),
        ),
    )
