# Downloads Organizer

A hybrid **deterministic + Applied AI** organizer for Windows `Downloads` built in Python.

## Strategies Combined

1. **Inbox + Rolling Weekly Archive**
   - Keeps fresh downloads untouched in the root `Downloads` folder for a configurable grace period (`grace_days = 7` by default) so active files never disappear right after you download them.
   - Moves older files into chronologically sortable ISO weekly folders nested inside a single `_Archive` folder:
     - `Downloads\_Archive\2026\2026-W52 (Dec 21-27)\`
     - `Downloads\_Archive\2026\2026-W53 (Dec 28-Jan 03)\`
   - Uses Windows `CreationTime` (not `LastWriteTime`) so newly downloaded files with old internal timestamps still land in the week you downloaded them.
   - Automatically skips active/incomplete browser downloads (`.crdownload`, `.part`, `.tmp`), Office lock files (`~$*`), system files, and any file prefixed with `PIN_`.

2. **Disposable Junk & Lossless Duplicate Quarantine**
   - **Installers** (`.exe`, `.msi`, `.msix`, etc.) move after `installer_grace_days` (default `3`) into `_Archive\_Installers\`. Stale installers older than 30 days are flagged in the report and can be moved safely to the **Windows Recycle Bin** with `cleanup-installers --apply`.
   - **Compressed archives** (`.zip`, `.7z`, `.rar`, etc.) route to `_Archive\_Compressed\` (toggleable in `config.json`).
   - **Exact duplicates** (including browser `file (1).pdf` copies) are detected using fast two-stage **byte-size prefiltering -> lazy SHA-256 hashing** and quarantined into `_Archive\_Duplicates\` (zero data loss).

3. **Applied AI Smart Renamer & Semantic Router (Cryptic Filenames Only)**
   - Clean human-authored filenames (e.g., `MPhil_Thesis_Draft.pdf`) bypass the AI layer completely.
   - Cryptic filenames (`2403.12345.pdf`, `document (2).pdf`, `Screenshot 2026-12-01.png`, UUIDs, numeric hashes) have bounded previews extracted (`pypdf` for PDFs, text excerpts, `Pillow` dimensions for images) and are routed via a pluggable backend:
     - `heuristic` *(default, 100% offline, instant)*
     - `ollama` *(local private LLM via `http://localhost:11434`)*
     - `gemini` *(Gemini API via `GEMINI_API_KEY`)*
     - `openai_compat` *(any OpenAI-compatible local or cloud endpoint)*
   - Includes strict JSON validation, filename sanitization, confidence gating (`min_confidence = 0.70`), and automatic fallback to `heuristic` if an LLM backend is offline.

4. **Dry-Run by Default + Full Undo**
   - Running `organize` without `--apply` previews every move and rename without touching a single file.
   - Every `--apply` run saves a timestamped JSON manifest to `Downloads\_Archive\_logs\run_*.json` so `undo` can reverse the run cleanly.

---

## Quickstart (PowerShell)

Activate the virtual environment or invoke directly via `.venv\Scripts\downloads-organizer.exe`:

```powershell
cd downloads-organizer

# 1. Safe dry-run preview on your real Downloads folder (modifies NOTHING)
.\.venv\Scripts\downloads-organizer.exe organize

# 2. Apply moves when you're happy with the preview
.\.venv\Scripts\downloads-organizer.exe organize --apply

# 3. Ingest legacy date-range folders into _Archive (keeps nested subfolders intact)
.\.venv\Scripts\downloads-organizer.exe ingest "01.10.2026 - 24.10.2026" --apply

# 4. Undo the most recent run if needed
.\.venv\Scripts\downloads-organizer.exe undo

# 5. Check status or clean stale installers (>30d) to Recycle Bin
.\.venv\Scripts\downloads-organizer.exe status
.\.venv\Scripts\downloads-organizer.exe cleanup-installers
.\.venv\Scripts\downloads-organizer.exe cleanup-installers --apply
```

## Switching AI Backends & Running the Benchmark

```powershell
# Run quantitative evaluation on the labeled benchmark dataset (heuristic baseline)
.\.venv\Scripts\downloads-organizer.exe eval

# Compare with a local Ollama model
.\.venv\Scripts\downloads-organizer.exe eval --ai-backend ollama --ai-model llama3.2

# Or dry-run Downloads using Gemini (requires $env:GEMINI_API_KEY)
.\.venv\Scripts\downloads-organizer.exe organize --ai-backend gemini --ai-model gemini-2.5-flash
```

To make a backend permanent, edit `ai.backend` and `ai.model` in `config.json`.
You can also switch `ai.route_mode` between:
- `"weekly_subfolder"` *(default)*: `_Archive\2026\2026-W52 (Dec 21-27)\Papers\Paper_...pdf`
- `"category_root"`: `_Archive\_Smart\Papers\Paper_...pdf`

## Automate with Windows Task Scheduler

Daily execution is recommended for the 7-day rolling inbox (it runs silently via `pythonw.exe` and catches up if your PC was asleep):

```powershell
# Register daily silent run at 20:00
.\scripts\register_task.ps1

# Or weekly on Sunday at 21:00
.\scripts\register_task.ps1 -Schedule Weekly -DayOfWeek Sunday -Time "21:00"

# Remove the scheduled task anytime
.\scripts\register_task.ps1 -Uninstall
```

## Running Tests

```powershell
.\.venv\Scripts\pytest.exe -v
```
