"""Unit tests for cryptic-filename detection, filename sanitization, guardrails, and benchmark."""

from __future__ import annotations

from pathlib import Path

from downloads_organizer.ai_enricher import (
    AIEnricher,
    ContentPreview,
    is_cryptic_filename,
    sanitize_filename,
)
from downloads_organizer.config import AIConfig
from downloads_organizer.evaluator import evaluate_dataset


def test_cryptic_filename_detection() -> None:
    assert is_cryptic_filename("2403.12345.pdf")[0] is True
    assert is_cryptic_filename("document (2).pdf")[0] is True
    assert is_cryptic_filename("Screenshot 2026-12-01 143022.png")[0] is True
    assert is_cryptic_filename("8f4b2c9a-1d3e-4f5a-9b2c-1234567890ab.pdf")[0] is True

    assert is_cryptic_filename("MPhil_Thesis_Proposal_v2.pdf")[0] is False
    assert is_cryptic_filename("image_segmentation_benchmark_results.png")[0] is False


def test_sanitize_filename_blocks_illegal_and_reserved_names() -> None:
    assert sanitize_filename("CON", ".pdf") is None
    assert sanitize_filename("../etc/passwd", ".txt") == "etc_passwd.txt"
    assert sanitize_filename('Paper: "Attention" / All?', ".pdf") == "Paper_Attention_All.pdf"
    assert sanitize_filename("Invoice_2026.pdf", ".pdf") == "Invoice_2026.pdf"


def test_confidence_gating_rejects_low_confidence_llm_output() -> None:
    cfg = AIConfig(enabled=True, backend="ollama", min_confidence=0.75)

    def low_conf_mock(_preview: ContentPreview, _cfg: AIConfig) -> dict:
        return {
            "suggested_stem": "Guess_Name",
            "category": "Papers",
            "confidence": 0.40,
            "reason": "Weak guess",
        }

    enricher = AIEnricher(cfg, backend_fn=low_conf_mock)
    preview = ContentPreview(filename="document.pdf", suffix=".pdf", size_bytes=512)
    result = enricher.enrich_preview(preview)

    assert result.accepted is False
    assert result.suggested_filename is None
    assert result.category is None


def test_llm_backend_offline_falls_back_gracefully() -> None:
    # Point Ollama to a closed local port with tiny timeout to verify graceful fallback
    cfg = AIConfig(
        enabled=True,
        backend="ollama",
        base_url="http://127.0.0.1:1",
        timeout_seconds=1,
        min_confidence=0.70,
    )
    enricher = AIEnricher(cfg)
    preview = ContentPreview(
        filename="2403.12345.pdf",
        suffix=".pdf",
        size_bytes=2048,
        title_metadata="Sparse Attention Networks",
        text_excerpt="Abstract. Introduction. References.",
    )
    result = enricher.enrich_preview(preview)

    assert result.backend_used == "heuristic(fallback)"
    assert result.fallback_note is not None
    assert result.accepted is True
    assert result.category == "Papers"
    assert result.suggested_filename == "Paper_Sparse_Attention_Networks.pdf"


def test_benchmark_eval_dataset_passes_high_bar() -> None:
    dataset = Path(__file__).parent / "eval_dataset.json"
    report = evaluate_dataset(dataset, AIConfig(enabled=True, backend="heuristic"))

    assert report.cryptic_precision >= 0.95
    assert report.cryptic_recall >= 0.95
    assert report.category_accuracy >= 0.90
