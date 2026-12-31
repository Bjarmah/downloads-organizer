"""Applied AI enrichment stage: cryptic-filename detection, preview extraction, and LLM/heuristic routing."""

from __future__ import annotations

import base64
from dataclasses import dataclass
import io
import json
import os
from pathlib import Path
import re
from typing import Any, Callable
import urllib.error
import urllib.request

from downloads_organizer.config import AIConfig

# Patterns identifying filenames that carry little or no human semantic context.
ARXIV_RE = re.compile(r"^\d{4}\.\d{4,5}(?:v\d+)?$", re.IGNORECASE)
UUID_RE = re.compile(
    r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$", re.IGNORECASE
)
HEX_HASH_RE = re.compile(r"^[0-9a-f]{12,}$", re.IGNORECASE)
PURE_NUMERIC_RE = re.compile(r"^[\d_\-\s\(\)]+$")
CAMERA_OR_SCREENSHOT_RE = re.compile(
    r"^(?:img|pxl|dsc|vid|mov|wa|mvimg|screenshot|screen[\s_-]?shot|capture|snip|"
    r"whatsapp[\s_-]+(?:image|video|audio)|photo|pic|image|scan)[\s_\-\d\(\)\.\w]*$",
    re.IGNORECASE,
)
GENERIC_STEMS = {
    "document",
    "doc",
    "download",
    "downloads",
    "file",
    "untitled",
    "new",
    "new_document",
    "attachment",
    "output",
    "export",
    "report",
    "data",
    "temp",
    "tmp",
    "copy",
    "scan",
    "paper",
    "pdf",
    "image",
    "img",
    "photo",
    "video",
    "audio",
    "clip",
    "screenshot",
    "capture",
}
TRAILING_COPY_RE = re.compile(r"(?:\s*\(\d+\)|\s*-\s*copy(?:\s*\(\d+\))?|[_\-\s]\d+)$", re.IGNORECASE)
ILLEGAL_WIN_CHARS_RE = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
WINDOWS_RESERVED_NAMES = {
    "CON",
    "PRN",
    "AUX",
    "NUL",
    *(f"COM{i}" for i in range(1, 10)),
    *(f"LPT{i}" for i in range(1, 10)),
}

TEXT_PREVIEW_EXTENSIONS = {
    ".txt",
    ".md",
    ".csv",
    ".json",
    ".yaml",
    ".yml",
    ".log",
    ".py",
    ".js",
    ".ts",
    ".html",
    ".xml",
    ".sql",
    ".tex",
}
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif"}
CODE_EXTENSIONS = {".py", ".js", ".ts", ".tsx", ".jsx", ".ipynb", ".cpp", ".c", ".java", ".rs", ".go", ".sql", ".sh", ".ps1"}
SLIDE_EXTENSIONS = {".ppt", ".pptx", ".key", ".odp"}
MEDIA_EXTENSIONS = {".mp4", ".mov", ".mkv", ".avi", ".mp3", ".wav", ".flac", ".m4a", ".webm"}


@dataclass(frozen=True)
class ContentPreview:
    """Bounded, safe representation of a file's content for classification/renaming."""

    filename: str
    suffix: str
    size_bytes: int
    title_metadata: str = ""
    text_excerpt: str = ""
    image_dimensions: tuple[int, int] | None = None
    image_b64_jpeg: str | None = None


@dataclass(frozen=True)
class EnrichmentResult:
    """Validated output from the AI or heuristic enricher."""

    is_cryptic: bool
    cryptic_reason: str
    backend_used: str
    accepted: bool
    suggested_filename: str | None
    category: str | None
    confidence: float
    reason: str
    fallback_note: str | None = None


def is_cryptic_filename(filename: str) -> tuple[bool, str]:
    """Classify whether a filename lacks meaningful human context."""
    stem = Path(filename).stem.strip()
    if not stem:
        return True, "empty_stem"

    if ARXIV_RE.match(stem):
        return True, "arxiv_id"
    if UUID_RE.match(stem):
        return True, "uuid"
    if HEX_HASH_RE.match(stem):
        return True, "hex_hash"
    if PURE_NUMERIC_RE.match(stem):
        return True, "numeric_only"

    normalized = TRAILING_COPY_RE.sub("", stem).strip().lower()
    normalized = re.sub(r"[\s\-]+", "_", normalized)
    if normalized in GENERIC_STEMS:
        return True, "generic_name"

    if CAMERA_OR_SCREENSHOT_RE.match(stem):
        # Avoid false-positives on descriptive titles that start with 'image_' or 'photo_' followed by real words
        words = [w for w in re.split(r"[\s_\-\.]+", stem) if w and not w.isdigit()]
        non_generic_words = [
            w
            for w in words
            if w.lower()
            not in {
                "img",
                "pxl",
                "dsc",
                "vid",
                "mov",
                "wa",
                "mvimg",
                "screenshot",
                "screen",
                "shot",
                "capture",
                "snip",
                "whatsapp",
                "image",
                "video",
                "audio",
                "photo",
                "pic",
                "scan",
                "at",
                "am",
                "pm",
                "copy",
            }
        ]
        if len(non_generic_words) <= 1:
            return True, "camera_or_screenshot_autoname"

    # High digit-to-letter ratio (e.g., "doc_20261201_994812_v1")
    letters = sum(c.isalpha() for c in stem)
    digits = sum(c.isdigit() for c in stem)
    if letters <= 3 and digits >= 4:
        return True, "mostly_numeric_code"

    return False, "descriptive"


def sanitize_filename(suggested_stem: str | None, original_suffix: str, max_length: int = 85) -> str | None:
    """Clean a proposed stem into a safe Windows filename while preserving original extension."""
    if not suggested_stem:
        return None

    stem = str(suggested_stem).strip()
    # If the model accidentally included the extension, strip it once.
    if original_suffix and stem.lower().endswith(original_suffix.lower()):
        stem = stem[: -len(original_suffix)]

    stem = stem.replace("..", " ")
    stem = ILLEGAL_WIN_CHARS_RE.sub(" ", stem)
    stem = re.sub(r"[\s]+", "_", stem).strip(" ._")
    stem = re.sub(r"_+", "_", stem)

    if not stem or stem.upper() in WINDOWS_RESERVED_NAMES:
        return None

    if len(stem) > max_length:
        stem = stem[:max_length].rstrip(" ._")

    if not stem:
        return None
    return f"{stem}{original_suffix}"


def extract_content_preview(
    path: Path,
    max_chars: int = 1800,
    include_image_bytes: bool = False,
) -> ContentPreview:
    """Extract bounded text/metadata preview from PDF, text, or image files."""
    suffix = path.suffix.lower()
    try:
        size_bytes = path.stat().st_size
    except OSError:
        size_bytes = 0

    title_metadata = ""
    text_excerpt = ""
    image_dimensions: tuple[int, int] | None = None
    image_b64: str | None = None

    if suffix == ".pdf":
        try:
            from pypdf import PdfReader

            reader = PdfReader(str(path))
            if reader.metadata and reader.metadata.title:
                title_metadata = str(reader.metadata.title).strip()
            chunks: list[str] = []
            for page in reader.pages[:2]:
                extracted = page.extract_text() or ""
                if extracted:
                    chunks.append(extracted)
                if sum(len(c) for c in chunks) >= max_chars:
                    break
            text_excerpt = "\n".join(chunks)[:max_chars].strip()
        except Exception:
            pass
    elif suffix in TEXT_PREVIEW_EXTENSIONS:
        try:
            with path.open("r", encoding="utf-8", errors="ignore") as fh:
                text_excerpt = fh.read(max_chars).strip()
        except OSError:
            pass
    elif suffix in IMAGE_EXTENSIONS:
        try:
            from PIL import Image

            with Image.open(path) as img:
                image_dimensions = img.size
                if include_image_bytes:
                    rgb = img.convert("RGB")
                    rgb.thumbnail((512, 512))
                    buf = io.BytesIO()
                    rgb.save(buf, format="JPEG", quality=75)
                    image_b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        except Exception:
            pass

    return ContentPreview(
        filename=path.name,
        suffix=suffix,
        size_bytes=size_bytes,
        title_metadata=title_metadata,
        text_excerpt=text_excerpt,
        image_dimensions=image_dimensions,
        image_b64_jpeg=image_b64,
    )


def _extract_heading_from_text(text: str) -> str | None:
    """Pull a plausible human title from the top lines of a document excerpt."""
    for raw_line in text.splitlines()[:12]:
        line = re.sub(r"\s+", " ", raw_line).strip(" #*-:|")
        if len(line) < 6 or len(line) > 100:
            continue
        lower = line.lower()
        if any(
            skip in lower
            for skip in (
                "arxiv:",
                "page 1",
                "http://",
                "https://",
                "copyright",
                "all rights reserved",
            )
        ):
            continue
        alpha_chars = sum(c.isalpha() for c in line)
        if alpha_chars >= 6 and alpha_chars / max(1, len(line)) > 0.55:
            return line
    return None


def classify_with_heuristics(preview: ContentPreview, allowed_categories: list[str]) -> dict[str, Any]:
    """Deterministic zero-cost baseline classifier + title extractor."""
    allowed_map = {c.lower(): c for c in allowed_categories}

    def pick(cat: str) -> str | None:
        return allowed_map.get(cat.lower())

    fname_lower = preview.filename.lower()
    text_lower = f"{preview.title_metadata}\n{preview.text_excerpt}".lower()

    category: str | None = None
    confidence = 0.55
    reason = "General fallback"
    suggested_stem: str | None = None

    # 1. Code files
    if preview.suffix in CODE_EXTENSIONS:
        category = pick("Code")
        confidence = 0.90
        reason = f"Source code extension ({preview.suffix})"

    # 2. Slides
    elif preview.suffix in SLIDE_EXTENSIONS or any(
        kw in text_lower for kw in ("lecture ", "slide ", "course syllabus", "week ", "agenda")
    ):
        if preview.suffix in SLIDE_EXTENSIONS:
            category = pick("Slides")
            confidence = 0.90
            reason = f"Presentation extension ({preview.suffix})"
        elif "lecture" in text_lower or "slide" in text_lower:
            category = pick("Slides")
            confidence = 0.78
            reason = "Detected lecture/slide keywords in text"

    # 3. Receipts / Invoices
    if category is None and any(
        kw in text_lower
        for kw in (
            "invoice",
            "receipt",
            "subtotal",
            "amount paid",
            "total due",
            "order number",
            "order #",
            "billing address",
            "payment confirmation",
            "tax invoice",
        )
    ):
        category = pick("Receipts")
        confidence = 0.88
        reason = "Detected billing/receipt keywords in content"

    # 4. Research Papers
    if category is None and (
        ARXIV_RE.match(Path(preview.filename).stem)
        or (
            sum(
                1
                for kw in ("abstract", "introduction", "references", "arxiv", "doi:", "et al.", "methodology")
                if kw in text_lower
            )
            >= 2
        )
    ):
        category = pick("Papers")
        confidence = 0.90
        reason = "Detected academic paper structure/arXiv identifier"

    # 5. Screenshots vs general Images/Media
    if category is None and preview.suffix in IMAGE_EXTENSIONS:
        if any(tok in fname_lower for tok in ("screenshot", "screen shot", "screen_shot", "snip", "capture")):
            category = pick("Screenshots")
            confidence = 0.92
            reason = "Screenshot naming pattern"
        elif preview.suffix == ".png" and preview.image_dimensions is not None:
            w, h = preview.image_dimensions
            if (w >= 1000 and h >= 600) or (w in {1280, 1366, 1440, 1920, 2560, 3840}):
                category = pick("Screenshots")
                confidence = 0.76
                reason = f"Desktop-resolution PNG ({w}x{h})"
            else:
                category = pick("Media")
                confidence = 0.74
                reason = f"Image file ({w}x{h})"
        else:
            category = pick("Media")
            confidence = 0.80
            reason = "Image/photo file"

    if category is None and preview.suffix in MEDIA_EXTENSIONS:
        category = pick("Media")
        confidence = 0.92
        reason = f"Audio/video extension ({preview.suffix})"

    # 6. Reports
    if category is None and any(
        kw in text_lower
        for kw in ("quarterly report", "annual report", "executive summary", "financial summary", "benchmark report")
    ):
        category = pick("Reports")
        confidence = 0.82
        reason = "Detected report keywords in content"

    # 7. Generic document fallback
    if category is None and preview.suffix in {".pdf", ".docx", ".doc", ".txt", ".md", ".rtf", ".xlsx", ".csv"}:
        category = pick("Documents")
        confidence = 0.65 if not text_lower.strip() else 0.72
        reason = "Document extension fallback"

    # Suggest a cleaner filename if we extracted a real title or heading.
    candidate_title = preview.title_metadata or _extract_heading_from_text(preview.text_excerpt)
    if candidate_title:
        if category == "Receipts":
            suggested_stem = f"Receipt_{candidate_title}"
        elif category == "Papers":
            suggested_stem = f"Paper_{candidate_title}"
        else:
            suggested_stem = candidate_title
    elif category == "Screenshots" and preview.image_dimensions:
        # Preserve original name if it already contains a screenshot timestamp; only rename generic names like image (4).png
        if not re.search(r"20\d{2}[-_]?\d{2}[-_]?\d{2}", preview.filename):
            w, h = preview.image_dimensions
            suggested_stem = f"Screenshot_{w}x{h}"

    return {
        "suggested_stem": suggested_stem,
        "category": category,
        "confidence": confidence,
        "reason": reason,
    }


def _build_llm_prompt(preview: ContentPreview, allowed_categories: list[str]) -> str:
    dims = f"{preview.image_dimensions[0]}x{preview.image_dimensions[1]}" if preview.image_dimensions else "N/A"
    return (
        "You organize a user's Downloads folder. Given file metadata and a short text excerpt, "
        "return ONLY a valid JSON object with keys:\n"
        '  "suggested_stem": concise descriptive filename stem in Snake_Case without extension (or null if unsure),\n'
        f'  "category": one of {json.dumps(allowed_categories)} (or null if unsure),\n'
        '  "confidence": float from 0.0 to 1.0,\n'
        '  "reason": short explanation (under 15 words).\n\n'
        "Rules:\n"
        "- Never invent facts not supported by the metadata/excerpt; if unsure, set confidence below 0.5.\n"
        "- Keep suggested_stem under 60 characters and safe for Windows filenames.\n\n"
        f"Filename: {preview.filename}\n"
        f"Extension: {preview.suffix}\n"
        f"Size bytes: {preview.size_bytes}\n"
        f"Image dimensions: {dims}\n"
        f"PDF Title Metadata: {preview.title_metadata or 'None'}\n"
        f"Text Excerpt:\n{preview.text_excerpt or '(no text extracted)'}\n"
    )


def _http_post_json(url: str, payload: dict[str, Any], headers: dict[str, str], timeout: int) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = resp.read().decode("utf-8")
    return json.loads(body)


def _extract_json_object(raw_text: str) -> dict[str, Any]:
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end == -1 or end < start:
        raise ValueError("Model response did not contain a JSON object.")
    return json.loads(cleaned[start : end + 1])


def call_ollama_backend(preview: ContentPreview, cfg: AIConfig) -> dict[str, Any]:
    prompt = _build_llm_prompt(preview, cfg.allowed_categories)
    payload: dict[str, Any] = {
        "model": cfg.model,
        "prompt": prompt,
        "format": "json",
        "stream": False,
        "options": {"temperature": 0.1},
    }
    if cfg.send_images and preview.image_b64_jpeg:
        payload["images"] = [preview.image_b64_jpeg]

    url = f"{cfg.base_url.rstrip('/')}/api/generate"
    response = _http_post_json(
        url,
        payload,
        headers={"Content-Type": "application/json"},
        timeout=cfg.timeout_seconds,
    )
    return _extract_json_object(str(response.get("response", "")))


def call_gemini_backend(preview: ContentPreview, cfg: AIConfig) -> dict[str, Any]:
    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY environment variable is not set.")

    prompt = _build_llm_prompt(preview, cfg.allowed_categories)
    parts: list[dict[str, Any]] = [{"text": prompt}]
    if cfg.send_images and preview.image_b64_jpeg:
        parts.append({"inline_data": {"mime_type": "image/jpeg", "data": preview.image_b64_jpeg}})

    payload = {
        "contents": [{"parts": parts}],
        "generationConfig": {
            "temperature": 0.1,
            "responseMimeType": "application/json",
        },
    }
    url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{cfg.model}:generateContent?key={api_key}"
    )
    response = _http_post_json(
        url,
        payload,
        headers={"Content-Type": "application/json"},
        timeout=cfg.timeout_seconds,
    )
    candidates = response.get("candidates", [])
    if not candidates:
        raise ValueError("Gemini returned no candidates.")
    text = candidates[0]["content"]["parts"][0]["text"]
    return _extract_json_object(text)


def call_openai_compat_backend(preview: ContentPreview, cfg: AIConfig) -> dict[str, Any]:
    api_key = os.environ.get("OPENAI_API_KEY", "")
    prompt = _build_llm_prompt(preview, cfg.allowed_categories)
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    payload = {
        "model": cfg.model,
        "temperature": 0.1,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": "Return strict JSON only."},
            {"role": "user", "content": prompt},
        ],
    }
    url = f"{cfg.base_url.rstrip('/')}/v1/chat/completions"
    response = _http_post_json(url, payload, headers=headers, timeout=cfg.timeout_seconds)
    text = response["choices"][0]["message"]["content"]
    return _extract_json_object(text)


def validate_enrichment_payload(
    raw: dict[str, Any],
    original_suffix: str,
    cfg: AIConfig,
    is_cryptic: bool,
    cryptic_reason: str,
    backend_used: str,
    fallback_note: str | None = None,
) -> EnrichmentResult:
    """Enforce schema validity, category allow-list, filename safety, and confidence gating."""
    allowed_map = {c.lower(): c for c in cfg.allowed_categories}

    raw_category = raw.get("category")
    category: str | None = None
    if isinstance(raw_category, str) and raw_category.strip().lower() in allowed_map:
        category = allowed_map[raw_category.strip().lower()]

    try:
        confidence = float(raw.get("confidence", 0.0))
    except (TypeError, ValueError):
        confidence = 0.0
    confidence = max(0.0, min(1.0, confidence))

    reason = str(raw.get("reason") or "No reason provided").strip()[:160]
    suggested_filename = sanitize_filename(raw.get("suggested_stem"), original_suffix)

    if confidence < cfg.min_confidence:
        return EnrichmentResult(
            is_cryptic=is_cryptic,
            cryptic_reason=cryptic_reason,
            backend_used=backend_used,
            accepted=False,
            suggested_filename=None,
            category=None,
            confidence=confidence,
            reason=f"Below confidence threshold ({confidence:.2f} < {cfg.min_confidence:.2f}); keeping original",
            fallback_note=fallback_note,
        )

    return EnrichmentResult(
        is_cryptic=is_cryptic,
        cryptic_reason=cryptic_reason,
        backend_used=backend_used,
        accepted=bool(suggested_filename or category),
        suggested_filename=suggested_filename,
        category=category,
        confidence=confidence,
        reason=reason,
        fallback_note=fallback_note,
    )


class AIEnricher:
    """Orchestrates cryptic-filename gating, preview extraction, backend invocation, and fallback."""

    def __init__(
        self,
        cfg: AIConfig,
        backend_fn: Callable[[ContentPreview, AIConfig], dict[str, Any]] | None = None,
    ) -> None:
        self.cfg = cfg
        self._custom_backend_fn = backend_fn

    def _invoke_backend(self, preview: ContentPreview) -> tuple[dict[str, Any], str, str | None]:
        if self._custom_backend_fn is not None:
            return self._custom_backend_fn(preview, self.cfg), f"custom({self.cfg.backend})", None

        backend = self.cfg.backend
        if backend == "heuristic":
            return classify_with_heuristics(preview, self.cfg.allowed_categories), "heuristic", None

        try:
            if backend == "ollama":
                return call_ollama_backend(preview, self.cfg), f"ollama:{self.cfg.model}", None
            if backend == "gemini":
                return call_gemini_backend(preview, self.cfg), f"gemini:{self.cfg.model}", None
            if backend == "openai_compat":
                return call_openai_compat_backend(preview, self.cfg), f"openai_compat:{self.cfg.model}", None
        except (urllib.error.URLError, TimeoutError, RuntimeError, ValueError, KeyError, json.JSONDecodeError) as exc:
            # Graceful degradation: never crash a scheduled archive run when an AI backend is offline.
            fallback = classify_with_heuristics(preview, self.cfg.allowed_categories)
            return fallback, "heuristic(fallback)", f"{backend} unavailable ({exc}); fell back to heuristic"

        return classify_with_heuristics(preview, self.cfg.allowed_categories), "heuristic", None

    def enrich_preview(self, preview: ContentPreview) -> EnrichmentResult:
        """Run cryptic check + classification/renaming on an already-extracted preview."""
        cryptic, cryptic_reason = is_cryptic_filename(preview.filename)
        if not self.cfg.enabled:
            return EnrichmentResult(
                is_cryptic=cryptic,
                cryptic_reason=cryptic_reason,
                backend_used="disabled",
                accepted=False,
                suggested_filename=None,
                category=None,
                confidence=0.0,
                reason="AI enrichment disabled in config",
            )

        if self.cfg.rename_cryptic_only and not cryptic:
            return EnrichmentResult(
                is_cryptic=False,
                cryptic_reason=cryptic_reason,
                backend_used="skipped_descriptive",
                accepted=False,
                suggested_filename=None,
                category=None,
                confidence=1.0,
                reason="Filename is already descriptive; skipped AI call",
            )

        raw, backend_used, fallback_note = self._invoke_backend(preview)
        return validate_enrichment_payload(
            raw=raw,
            original_suffix=preview.suffix,
            cfg=self.cfg,
            is_cryptic=cryptic,
            cryptic_reason=cryptic_reason,
            backend_used=backend_used,
            fallback_note=fallback_note,
        )

    def enrich_file(self, path: Path) -> EnrichmentResult:
        """Inspect a file on disk and return a validated enrichment decision."""
        cryptic, cryptic_reason = is_cryptic_filename(path.name)
        if not self.cfg.enabled:
            return EnrichmentResult(
                is_cryptic=cryptic,
                cryptic_reason=cryptic_reason,
                backend_used="disabled",
                accepted=False,
                suggested_filename=None,
                category=None,
                confidence=0.0,
                reason="AI enrichment disabled in config",
            )
        if self.cfg.rename_cryptic_only and not cryptic:
            return EnrichmentResult(
                is_cryptic=False,
                cryptic_reason=cryptic_reason,
                backend_used="skipped_descriptive",
                accepted=False,
                suggested_filename=None,
                category=None,
                confidence=1.0,
                reason="Filename is already descriptive; skipped AI call",
            )

        preview = extract_content_preview(
            path,
            max_chars=self.cfg.max_preview_chars,
            include_image_bytes=self.cfg.send_images,
        )
        return self.enrich_preview(preview)
