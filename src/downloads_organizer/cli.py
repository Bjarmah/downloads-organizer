"""Command-line interface for downloads-organizer."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
import json
from pathlib import Path
import sys
from typing import Sequence

from downloads_organizer.config import OrganizerConfig
from downloads_organizer.evaluator import evaluate_dataset
from downloads_organizer.organizer import (
    OrganizationPlan,
    build_ingest_plan,
    build_plan,
    cleanup_stale_installers,
    execute_plan,
    list_manifests,
    remove_empty_folders,
    undo_run,
)


def _format_bytes(num_bytes: int) -> str:
    size = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if size < 1024.0 or unit == "TB":
            return f"{size:.1f} {unit}" if unit != "B" else f"{int(size)} B"
        size /= 1024.0
    return f"{num_bytes} B"


def _apply_overrides(cfg: OrganizerConfig, args: argparse.Namespace) -> OrganizerConfig:
    if getattr(args, "downloads_dir", None):
        cfg.downloads_dir = Path(args.downloads_dir).expanduser()
    if getattr(args, "grace_days", None) is not None:
        cfg.grace_days = args.grace_days
    if getattr(args, "no_ai", False):
        cfg.ai.enabled = False
    if getattr(args, "ai_backend", None):
        cfg.ai.backend = args.ai_backend
    if getattr(args, "ai_model", None):
        cfg.ai.model = args.ai_model
    if getattr(args, "route_mode", None):
        cfg.ai.route_mode = args.route_mode
    cfg.validate()
    return cfg


def _print_plan(plan: OrganizationPlan, config: OrganizerConfig, apply_mode: bool) -> None:
    mode_label = "APPLY" if apply_mode else "DRY-RUN (no files modified)"
    print(f"=== Downloads Organizer [{mode_label}] ===")
    print(f"Downloads folder : {plan.downloads_dir}")
    print(f"Archive root     : {config.archive_root}")
    print(
        f"Rules            : inbox_grace={config.grace_days}d | "
        f"installer_grace={config.installer_grace_days}d | "
        f"ai={config.ai.backend if config.ai.enabled else 'off'} ({config.ai.route_mode})"
    )
    print()

    moves = plan.moves
    skips = plan.skips
    rule_counts = Counter(a.rule for a in moves)
    skip_counts = Counter(a.rule for a in skips)

    if moves:
        print(f"Planned moves ({len(moves)}):")
        for item in moves:
            assert item.destination is not None
            rel_dest = item.destination.relative_to(plan.downloads_dir)
            rename_tag = " [RENAMED]" if item.renamed else ""
            print(f"  - {item.source.name}  ->  {rel_dest}{rename_tag}")
            print(f"      rule={item.rule} | {item.reason}")
    else:
        print("Planned moves (0): Downloads inbox is already clean.")

    if skips:
        summary = ", ".join(f"{k}={v}" for k, v in sorted(skip_counts.items()))
        print(f"\nKept in inbox / skipped ({len(skips)}): {summary}")

    if rule_counts:
        summary = ", ".join(f"{k}={v}" for k, v in sorted(rule_counts.items()))
        print(f"Move breakdown: {summary}")

    if plan.stale_installers:
        total_bytes = sum(size for _, _, size in plan.stale_installers)
        print(
            f"\nTip: {len(plan.stale_installers)} stale installer(s) in _Archive\\_Installers "
            f"older than {config.stale_installer_days}d ({_format_bytes(total_bytes)}). "
            "Run 'downloads-organizer cleanup-installers --apply' to send them to Recycle Bin."
        )


def _cmd_organize(args: argparse.Namespace) -> int:
    cfg = _apply_overrides(OrganizerConfig.load(args.config), args)
    plan = build_plan(cfg)

    if args.json:
        payload = {
            "mode": "apply" if args.apply else "dry_run",
            "downloads_dir": str(plan.downloads_dir),
            "moves": [
                {
                    "source": str(a.source),
                    "destination": str(a.destination),
                    "rule": a.rule,
                    "reason": a.reason,
                    "renamed": a.renamed,
                }
                for a in plan.moves
            ],
            "skipped_count": len(plan.skips),
            "stale_installers_count": len(plan.stale_installers),
        }
        if args.apply:
            manifest_path, completed, errors = execute_plan(plan, cfg)
            payload["manifest"] = str(manifest_path) if manifest_path else None
            payload["moved_count"] = len(completed)
            payload["errors"] = errors
        print(json.dumps(payload, indent=2))
        return 0

    _print_plan(plan, cfg, apply_mode=args.apply)

    if args.apply:
        manifest_path, completed, errors = execute_plan(plan, cfg)
        print()
        if completed:
            print(f"Moved {len(completed)} item(s). Undo manifest saved to: {manifest_path}")
        if errors:
            print(f"Encountered {len(errors)} error(s):")
            for err in errors:
                print(f"  ! {err['source']}: {err['error']}")
            return 1
    else:
        if plan.moves:
            print("\nRun with --apply to execute these moves.")
    return 0


def _cmd_ingest(args: argparse.Namespace) -> int:
    cfg = _apply_overrides(OrganizerConfig.load(args.config), args)
    source_paths: list[Path] = []
    for raw in args.folders:
        candidate = Path(raw).expanduser()
        if not candidate.is_absolute() and not candidate.exists():
            candidate = cfg.downloads_dir / raw
        source_paths.append(candidate)

    plan = build_ingest_plan(cfg, source_paths)

    if args.json:
        payload = {
            "mode": "apply" if args.apply else "dry_run",
            "sources": [str(p) for p in source_paths],
            "moves": [
                {
                    "source": str(a.source),
                    "destination": str(a.destination),
                    "rule": a.rule,
                    "reason": a.reason,
                    "renamed": a.renamed,
                }
                for a in plan.moves
            ],
            "skipped_count": len(plan.skips),
        }
        if args.apply:
            manifest_path, completed, errors = execute_plan(plan, cfg)
            removed = remove_empty_folders(source_paths) if not args.keep_empty else []
            payload["manifest"] = str(manifest_path) if manifest_path else None
            payload["moved_count"] = len(completed)
            payload["removed_empty_folders"] = [str(p) for p in removed]
            payload["errors"] = errors
        print(json.dumps(payload, indent=2))
        return 0

    _print_plan(plan, cfg, apply_mode=args.apply)

    if args.apply:
        manifest_path, completed, errors = execute_plan(plan, cfg)
        print()
        if completed:
            print(f"Ingested {len(completed)} item(s). Undo manifest saved to: {manifest_path}")
        if not args.keep_empty:
            removed = remove_empty_folders(source_paths)
            for folder in removed:
                print(f"Removed empty source folder: {folder.name}")
        if errors:
            print(f"Encountered {len(errors)} error(s):")
            for err in errors:
                print(f"  ! {err['source']}: {err['error']}")
            return 1
    else:
        if plan.moves:
            print("\nRun with --apply to execute this ingest.")
    return 0


def _cmd_undo(args: argparse.Namespace) -> int:
    cfg = _apply_overrides(OrganizerConfig.load(args.config), args)
    manifest = Path(args.manifest) if args.manifest else None
    used_manifest, restored, skipped = undo_run(cfg, manifest_path=manifest, dry_run=args.dry_run)
    prefix = "[DRY-RUN] Would restore" if args.dry_run else "Restored"
    print(f"Manifest: {used_manifest}")
    print(f"{prefix} {len(restored)} item(s).")
    for item in restored:
        print(f"  <- {item['to']}")
    if skipped:
        print(f"Skipped {len(skipped)} item(s):")
        for item in skipped:
            print(f"  ! {item['destination']} ({item['reason']})")
    return 0


def _cmd_cleanup_installers(args: argparse.Namespace) -> int:
    cfg = _apply_overrides(OrganizerConfig.load(args.config), args)
    stale = cleanup_stale_installers(cfg, dry_run=not args.apply)
    if not stale:
        print(f"No stale installers older than {cfg.stale_installer_days} days found.")
        return 0

    total = sum(size for _, _, size in stale)
    action_word = "Sent to Recycle Bin" if args.apply else "[DRY-RUN] Would send to Recycle Bin"
    print(f"{action_word}: {len(stale)} installer(s) ({_format_bytes(total)})")
    for path, age, size in stale:
        print(f"  - {path.name} ({age:.0f}d old, {_format_bytes(size)})")
    if not args.apply:
        print("\nRun with --apply to move these installers to the Windows Recycle Bin.")
    return 0


def _cmd_status(args: argparse.Namespace) -> int:
    cfg = _apply_overrides(OrganizerConfig.load(args.config), args)
    if not cfg.downloads_dir.exists():
        print(f"Downloads folder not found: {cfg.downloads_dir}")
        return 1

    inbox_files = [p for p in cfg.downloads_dir.iterdir() if p.is_file()]
    inbox_dirs = [
        p for p in cfg.downloads_dir.iterdir() if p.is_dir() and p.name.lower() != cfg.archive_dir_name.lower()
    ]
    print(f"Downloads folder : {cfg.downloads_dir}")
    print(f"Inbox items      : {len(inbox_files)} file(s), {len(inbox_dirs)} folder(s)")

    if cfg.archive_root.exists():
        archived_files = [
            p
            for p in cfg.archive_root.rglob("*")
            if p.is_file() and "_logs" not in p.parts and p.name.lower() not in cfg.ignore_names
        ]
        archived_bytes = sum(p.stat().st_size for p in archived_files)
        print(f"Archived files   : {len(archived_files)} file(s) ({_format_bytes(archived_bytes)})")
    else:
        print("Archived files   : 0 (_Archive not created yet)")

    manifests = list_manifests(cfg, include_undone=False)
    print(f"Active undo logs : {len(manifests)}")
    if manifests:
        print(f"Latest run log   : {manifests[0].name}")
    return 0


def _cmd_eval(args: argparse.Namespace) -> int:
    cfg = _apply_overrides(OrganizerConfig.load(args.config), args)
    dataset = Path(args.dataset) if args.dataset else Path(__file__).resolve().parents[2] / "tests" / "eval_dataset.json"
    report = evaluate_dataset(dataset, cfg.ai)
    if args.json:
        print(json.dumps(asdict(report), indent=2))
    else:
        print(report.format_summary())
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="downloads-organizer",
        description="Hybrid deterministic + Applied AI rolling weekly archive for Windows Downloads.",
    )
    subparsers = parser.add_subparsers(dest="command")

    # organize
    p_org = subparsers.add_parser("organize", help="Preview (default) or apply Downloads organization.")
    p_org.add_argument("--apply", action="store_true", help="Apply moves (default is safe dry-run).")
    p_org.add_argument("--config", type=Path, default=None, help="Path to config.json.")
    p_org.add_argument("--downloads-dir", type=str, default=None, help="Override downloads_dir.")
    p_org.add_argument("--grace-days", type=int, default=None, help="Override inbox grace period in days.")
    p_org.add_argument("--no-ai", action="store_true", help="Disable AI enrichment for this run.")
    p_org.add_argument(
        "--ai-backend",
        choices=["heuristic", "ollama", "gemini", "openai_compat"],
        default=None,
        help="Override AI backend.",
    )
    p_org.add_argument("--ai-model", type=str, default=None, help="Override AI model name.")
    p_org.add_argument(
        "--route-mode",
        choices=["weekly_subfolder", "category_root"],
        default=None,
        help="Place AI-categorized files inside each weekly folder or in _Archive/_Smart/<Category>.",
    )
    p_org.add_argument("--json", action="store_true", help="Emit JSON output.")
    p_org.set_defaults(func=_cmd_organize)

    # ingest
    p_ingest = subparsers.add_parser(
        "ingest",
        help="Migrate legacy date-range folders into _Archive (keeps nested subfolders intact).",
    )
    p_ingest.add_argument(
        "folders",
        nargs="+",
        help="Folder name(s) inside Downloads or full path(s) to ingest.",
    )
    p_ingest.add_argument("--apply", action="store_true", help="Apply moves (default is safe dry-run).")
    p_ingest.add_argument(
        "--keep-empty",
        action="store_true",
        help="Do not delete source folder(s) after they become empty.",
    )
    p_ingest.add_argument("--config", type=Path, default=None, help="Path to config.json.")
    p_ingest.add_argument("--downloads-dir", type=str, default=None, help="Override downloads_dir.")
    p_ingest.add_argument("--no-ai", action="store_true", help="Disable AI enrichment for this run.")
    p_ingest.add_argument(
        "--ai-backend",
        choices=["heuristic", "ollama", "gemini", "openai_compat"],
        default=None,
        help="Override AI backend.",
    )
    p_ingest.add_argument("--ai-model", type=str, default=None, help="Override AI model name.")
    p_ingest.add_argument(
        "--route-mode",
        choices=["weekly_subfolder", "category_root"],
        default=None,
        help="Place AI-categorized files inside each weekly folder or in _Archive/_Smart/<Category>.",
    )
    p_ingest.add_argument("--json", action="store_true", help="Emit JSON output.")
    p_ingest.set_defaults(func=_cmd_ingest)

    # undo
    p_undo = subparsers.add_parser("undo", help="Undo the latest (or specified) organize run.")
    p_undo.add_argument("--manifest", type=str, default=None, help="Specific manifest JSON path.")
    p_undo.add_argument("--dry-run", action="store_true", help="Preview undo without moving files.")
    p_undo.add_argument("--config", type=Path, default=None, help="Path to config.json.")
    p_undo.add_argument("--downloads-dir", type=str, default=None, help="Override downloads_dir.")
    p_undo.set_defaults(func=_cmd_undo)

    # cleanup-installers
    p_clean = subparsers.add_parser(
        "cleanup-installers", help="Send stale installers older than stale_installer_days to Recycle Bin."
    )
    p_clean.add_argument("--apply", action="store_true", help="Actually move stale installers to Recycle Bin.")
    p_clean.add_argument("--config", type=Path, default=None, help="Path to config.json.")
    p_clean.add_argument("--downloads-dir", type=str, default=None, help="Override downloads_dir.")
    p_clean.set_defaults(func=_cmd_cleanup_installers)

    # status
    p_status = subparsers.add_parser("status", help="Show Downloads inbox and archive summary.")
    p_status.add_argument("--config", type=Path, default=None, help="Path to config.json.")
    p_status.add_argument("--downloads-dir", type=str, default=None, help="Override downloads_dir.")
    p_status.set_defaults(func=_cmd_status)

    # eval
    p_eval = subparsers.add_parser("eval", help="Run quantitative benchmark on cryptic detection & AI routing.")
    p_eval.add_argument("--dataset", type=str, default=None, help="Path to labeled eval JSON dataset.")
    p_eval.add_argument("--config", type=Path, default=None, help="Path to config.json.")
    p_eval.add_argument(
        "--ai-backend",
        choices=["heuristic", "ollama", "gemini", "openai_compat"],
        default=None,
        help="Override AI backend for benchmarking.",
    )
    p_eval.add_argument("--ai-model", type=str, default=None, help="Override AI model name.")
    p_eval.add_argument("--json", action="store_true", help="Emit JSON output.")
    p_eval.set_defaults(func=_cmd_eval)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    # Default to `organize` dry-run when invoked with no subcommand (e.g., `downloads-organizer --apply`)
    known_cmds = {"organize", "ingest", "undo", "cleanup-installers", "status", "eval", "-h", "--help"}
    if not raw_argv or raw_argv[0] not in known_cmds:
        raw_argv = ["organize", *raw_argv]
    args = parser.parse_args(raw_argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
