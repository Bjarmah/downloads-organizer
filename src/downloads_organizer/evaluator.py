"""Quantitative evaluation harness for cryptic-filename detection and semantic routing."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

from downloads_organizer.ai_enricher import AIEnricher, ContentPreview, is_cryptic_filename
from downloads_organizer.config import AIConfig


@dataclass(frozen=True)
class EvalReport:
    """Metrics and failure-mode breakdown from running the benchmark dataset."""

    total_samples: int
    cryptic_tp: int
    cryptic_fp: int
    cryptic_tn: int
    cryptic_fn: int
    cryptic_precision: float
    cryptic_recall: float
    cryptic_f1: float
    category_total: int
    category_correct: int
    category_accuracy: float
    failures: list[dict[str, Any]]

    def format_summary(self) -> str:
        lines = [
            f"=== Applied AI Evaluation Report ({self.total_samples} samples) ===",
            (
                f"Cryptic Filename Detector : "
                f"Precision={self.cryptic_precision:.3f}  "
                f"Recall={self.cryptic_recall:.3f}  "
                f"F1={self.cryptic_f1:.3f}  "
                f"(TP={self.cryptic_tp}, FP={self.cryptic_fp}, TN={self.cryptic_tn}, FN={self.cryptic_fn})"
            ),
            (
                f"Semantic Category Routing : "
                f"Accuracy={self.category_accuracy:.3f} "
                f"({self.category_correct}/{self.category_total})"
            ),
        ]
        if self.failures:
            lines.append("\nFailure Modes:")
            for item in self.failures:
                lines.append(f"  - [{item['type']}] {item['filename']}: {item['detail']}")
        else:
            lines.append("\nFailure Modes: None (100% pass on benchmark)")
        return "\n".join(lines)


def evaluate_dataset(dataset_path: Path, ai_config: AIConfig) -> EvalReport:
    """Run quantitative evaluation on a labeled JSON benchmark dataset."""
    with dataset_path.open("r", encoding="utf-8") as fh:
        samples: list[dict[str, Any]] = json.load(fh)

    enricher = AIEnricher(ai_config)

    tp = fp = tn = fn = 0
    cat_total = 0
    cat_correct = 0
    failures: list[dict[str, Any]] = []

    for sample in samples:
        filename = str(sample["filename"])
        expected_cryptic = bool(sample["expected_cryptic"])
        pred_cryptic, cryptic_reason = is_cryptic_filename(filename)

        if expected_cryptic and pred_cryptic:
            tp += 1
        elif not expected_cryptic and pred_cryptic:
            fp += 1
            failures.append(
                {
                    "type": "cryptic_false_positive",
                    "filename": filename,
                    "detail": f"Flagged cryptic ({cryptic_reason}) but expected descriptive",
                }
            )
        elif expected_cryptic and not pred_cryptic:
            fn += 1
            failures.append(
                {
                    "type": "cryptic_false_negative",
                    "filename": filename,
                    "detail": "Missed cryptic filename (classified as descriptive)",
                }
            )
        else:
            tn += 1

        expected_cat = sample.get("expected_category")
        if expected_cat is not None and expected_cryptic:
            cat_total += 1
            dims_raw = sample.get("image_dimensions")
            dims = tuple(dims_raw) if dims_raw else None
            preview = ContentPreview(
                filename=filename,
                suffix=Path(filename).suffix.lower(),
                size_bytes=int(sample.get("size_bytes", 1024)),
                title_metadata=str(sample.get("title_metadata", "")),
                text_excerpt=str(sample.get("text_excerpt", "")),
                image_dimensions=dims,  # type: ignore[arg-type]
            )
            result = enricher.enrich_preview(preview)
            if result.category == expected_cat:
                cat_correct += 1
            else:
                failures.append(
                    {
                        "type": "category_mismatch",
                        "filename": filename,
                        "detail": (
                            f"Predicted={result.category!r} (conf={result.confidence:.2f}, "
                            f"reason={result.reason}) vs Expected={expected_cat!r}"
                        ),
                    }
                )

    precision = tp / (tp + fp) if (tp + fp) else 1.0
    recall = tp / (tp + fn) if (tp + fn) else 1.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    cat_acc = cat_correct / cat_total if cat_total else 1.0

    return EvalReport(
        total_samples=len(samples),
        cryptic_tp=tp,
        cryptic_fp=fp,
        cryptic_tn=tn,
        cryptic_fn=fn,
        cryptic_precision=precision,
        cryptic_recall=recall,
        cryptic_f1=f1,
        category_total=cat_total,
        category_correct=cat_correct,
        category_accuracy=cat_acc,
        failures=failures,
    )
