import sys
import json
import numpy as np
import pandas as pd
from pathlib import Path
from collections import Counter

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from src.data_preprocessing  import load_artifacts, ARTIFACT_DIR
from src.model_classification import classification_pipeline, load_model, predict,MODEL_PATH
from src.prediction_summary_generation  import summarisation_pipeline, load_summaries, SUMMARIES_PATH

REPORT_PATH = ARTIFACT_DIR / "evaluation_report.json"

# Compute classification Metrics from prediction results
def compute_metrics(results: dict, artifacts: dict) -> dict:
    """
    Parameters
        results   : prediction output of model_classification()
        artifacts : output of load_artifacts()
    Returns
        dict with overall metrics, per-class metrics, and confusion matrix
    """
    y_true  = results["y_true"]
    y_pred  = results["y_pred"]
    le      = artifacts["label_encoder"]
    classes = list(le.classes_)

    overall = {
        "accuracy"          : round(accuracy_score(y_true, y_pred), 4),
        "macro_f1"          : round(f1_score(y_true, y_pred, average="macro",    zero_division=0), 4),
        "weighted_f1"       : round(f1_score(y_true, y_pred, average="weighted", zero_division=0), 4),
        "macro_precision"   : round(precision_score(y_true, y_pred, average="macro",    zero_division=0), 4),
        "macro_recall"      : round(recall_score(y_true, y_pred, average="macro",       zero_division=0), 4),
    }

    # Per_class breakdown
    report = classification_report(
        y_true, y_pred,
        target_names=classes,
        output_dict=True,
        zero_division=0,
    )
    per_class = {
        cls: {
            "precision": round(report[cls]["precision"], 4),
            "recall"   : round(report[cls]["recall"],    4),
            "f1"       : round(report[cls]["f1-score"],  4),
            "support"  : int(report[cls]["support"]),
        }
        for cls in classes
    }
    # Confusion matrix (rows = true, cols = predicted)
    cm = confusion_matrix(y_true, y_pred).tolist()

    return {"overall": overall, "per_class": per_class, "confusion_matrix": cm, "classes": classes}

# Confidence analysis
def analyse_confidence(results: dict) -> dict:
    conf    = results["confidence"]
    correct = results["y_true"] == results["y_pred"]

    bands = {"high (≥0.85)": 0, "moderate (0.60–0.85)": 0, "low (<0.60)": 0}
    acc_by_band: dict[str, list] = {k: [] for k in bands}

    for c, ok in zip(conf, correct):
        if c >= 0.85:   band = "high (≥0.85)"
        elif c >= 0.60: band = "moderate (0.60–0.85)"
        else:           band = "low (<0.60)"
        bands[band] += 1
        acc_by_band[band].append(int(ok))

    return {
        band: {
            "count"   : cnt,
            "accuracy": round(np.mean(acc_by_band[band]), 4) if acc_by_band[band] else 0.0,
        }
        for band, cnt in bands.items()
    }

# Error analysis
def analyse_errors(results: dict) -> list[dict]:
    """
        Check for the most common misclassification pairs (true - predicted).
    """
    errors = [
        (t, p)
        for t, p in zip(results["y_true_labels"], results["y_pred_labels"])
        if t != p
    ]
    counts = Counter(errors)
    return [
        {"true": t, "predicted": p, "count": c}
        for (t, p), c in counts.most_common(5)
    ]

# Summarize the report
def analyse_summaries(summaries: list[dict]) -> dict:
    required_fields = [
        "issue_summary", "root_cause", "impact",
        "recommended_action", "severity_assessment",
    ]
    complete = sum(
        1 for s in summaries
        if all(s.get(f, "").strip() not in ("", "N/A") for f in required_fields)
    )
    correct_preds = sum(
        1 for s in summaries if s.get("true_label") == s.get("predicted_label")
    )
    avg_conf = round(float(np.mean([s.get("confidence", 0) for s in summaries])), 4)

    return {
        "total_summaries"          : len(summaries),
        "complete_summaries"       : complete,
        "completeness_rate"        : round(complete / len(summaries), 4) if summaries else 0,
        "summaries_with_correct_prediction": correct_preds,
        "average_confidence"       : avg_conf,
    }

# Print out the report
def print_report(metrics: dict, confidence: dict, errors: list, summary_stats: dict) -> None:
    _section("OVERALL CLASSIFICATION METRICS")
    ov = metrics["overall"]
    print(f"  Accuracy          : {ov['accuracy']:.4f}  ({ov['accuracy']:.1%})")
    print(f"  Macro F1          : {ov['macro_f1']:.4f}")
    print(f"  Weighted F1       : {ov['weighted_f1']:.4f}")
    print(f"  Macro Precision   : {ov['macro_precision']:.4f}")
    print(f"  Macro Recall      : {ov['macro_recall']:.4f}")

    _section("PER_CLASS METRICS")
    print(f"  {'Class':<10} {'Precision':>10} {'Recall':>8} {'F1':>8} {'Support':>8}")
    print(f"  {'─'*48}")
    for cls, m in metrics["per_class"].items():
        print(f"  {cls:<10} {m['precision']:>10.4f} {m['recall']:>8.4f} "
              f"{m['f1']:>8.4f} {m['support']:>8}")

    _section("CONFUSION MATRIX  (rows=true, cols=predicted)")
    classes = metrics["classes"]
    header  = "  " + " " * 10 + "  ".join(f"{c:>6}" for c in classes)
    print(header)
    for i, row in enumerate(metrics["confusion_matrix"]):
        vals = "  ".join(f"{v:>6}" for v in row)
        print(f"  {classes[i]:<10}{vals}")

    _section("CONFIDENCE DISTRIBUTION")
    print(f"  {'Band':<28} {'Count':>6}  {'Accuracy':>10}")
    print(f"  {'─'*48}")
    for band, stats in confidence.items():
        print(f"  {band:<28} {stats['count']:>6}  {stats['accuracy']:>10.1%}")

    _section("TOP MISCLASSIFICATIONS")
    if errors:
        for e in errors:
            print(f"  {e['true']} → {e['predicted']}  (×{e['count']})")
    else:
        print("  No misclassifications occured!")

    _section(" SUMMARY REPORT ")
    for k, v in summary_stats.items():
        label = k.replace("_", " ").capitalize()
        val   = f"{v:.1%}" if isinstance(v, float) and k.endswith("rate") else v
        print(f"  {label:<42}: {val}")


def _section(title: str) -> None:
    print(f"\n{'─'*60}")
    print(f"  {title}")
    print(f"{'─'*60}")

# Save report to disk
def save_report(report: dict, path: Path = REPORT_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"\n  Evaluation report saved on {path}")

# Metrics evaluation pipeline
def evaluation_pipeline(
    filepath: str | None = None,
    split: str = "test",
    summary_mode: str = "template",
    save: bool = True,
) -> dict:
    """
    Parameters
        filepath     
        split        : "test" | "train"
        summary_mode : "template"
        save         : Save the report JSON to disk if True

    Returns
        dict with keys: metrics, confidence, errors, summary_stats, full_report
    """
    print(f"\n{'='*60}")
    print("  EVALUATION")
    print(f"{'='*60}")

    #  Load models from disk
    if ARTIFACT_DIR.exists() and any(ARTIFACT_DIR.iterdir()):
        artifacts = load_artifacts()
    else:
        if not filepath:
            raise ValueError("No model found!")
        artifacts = classification_pipeline(filepath)["artifacts"]

    model = load_model() if MODEL_PATH.exists() else classification_pipeline(filepath)["model"]

    #  Predictions results
    results = predict(model, artifacts, split=split)

    #  Summaries generation
    if SUMMARIES_PATH.exists():
        summaries = load_summaries()
    else:
        summaries = summarisation_pipeline(filepath=filepath, split=split, mode=summary_mode)

    # Compute all metrics 
    metrics       = compute_metrics(results, artifacts)
    confidence    = analyse_confidence(results)
    errors        = analyse_errors(results)
    summary_stats = analyse_summaries(summaries)

    # Print out the report 
    print_report(metrics, confidence, errors, summary_stats)

    full_report = {
        "split"        : split,
        "metrics"      : metrics,
        "confidence"   : confidence,
        "errors"       : errors,
        "summary_stats": summary_stats,
    }

    if save:
        save_report(full_report)

    return {
        "metrics"      : metrics,
        "confidence"   : confidence,
        "errors"       : errors,
        "summary_stats": summary_stats,
        "full_report"  : full_report,
    }


# Entry point
if __name__ == "__main__":
    filepath = sys.argv[1] if len(sys.argv) > 1 else None
    split    = sys.argv[2] if len(sys.argv) > 2 else "test"
    evaluation_pipeline(filepath=filepath, split=split)