import sys
import json
from pathlib import Path

from src.data_preprocessing  import load_artifacts, ARTIFACT_DIR
from src.model_classification import classification_pipeline, load_model, predict, MODEL_PATH

# Define module configs
SUMMARIES_PATH = ARTIFACT_DIR / "summaries.json"
DEFAULT_MODE   = "template"
FLAN_MODEL_ID  = "google/flan-t5-base"

#Create the summary
def _confidence_band(conf: float) -> str:
    if conf >= 0.85: return "high"
    if conf >= 0.60: return "moderate"
    return "low"

_URGENCY = {
    "Critical": "requires immediate escalation",
    "High"    : "should be addressed within the hour",
    "Medium"  : "should be scheduled for investigation",
}

_ACTION_PREFIX = {
    "RC-01": "Restart affected service and",
    "RC-02": "Scale resources and",
    "RC-03": "Check credentials/certs and",
    "RC-04": "Inspect network path and",
    "RC-05": "Review recent deployment and",
    "RC-06": "Free disk space and",
    "RC-07": "Audit dependency versions and",
    "RC-08": "Harden input validation and",
}


def _template_summary(
    log_id: str,
    log_message: str,
    service: str,
    severity: str,
    predicted_label: str,
    label_info: dict,
    confidence: float,
) -> dict:
    """Build a structured summary dict from metadata"""
    label_name  = label_info.get("label", predicted_label)
    description = label_info.get("description", "").rstrip(".")
    resolution  = label_info.get("resolution", "Investigate and fix").rstrip(".")
    urgency     = _URGENCY.get(severity, "should be reviewed")
    conf_band   = _confidence_band(confidence)
    action_pfx  = _ACTION_PREFIX.get(predicted_label, "Investigate and")

    return {
        "log_id"             : log_id,
        "issue_summary"      : (
            f"{service} reported a {severity.lower()} severity error consistent "
            f"with {label_name.lower()} ({predicted_label})."
        ),
        "root_cause"         : (
            f"{description}, detected with {conf_band} classification confidence "
            f"({confidence:.0%})."
        ),
        "impact"             : (
            f"The {service} service is degraded; this {urgency}."
        ),
        "recommended_action" : (
            f"{action_pfx} {resolution.lower()}."
        ),
        "severity_assessment": severity,
    }

# Generate summary for one log entry
def generate_summary(
    log_id: str,
    log_message: str,
    service: str,
    severity: str,
    predicted_label: str,
    label_info: dict,
    confidence: float,
    mode: str = DEFAULT_MODE,
) -> dict:
    """
    Parameters
    mode : "template"
    """
    kwargs = dict(
        log_id=log_id, log_message=log_message, service=service,
        severity=severity, predicted_label=predicted_label,
        label_info=label_info, confidence=confidence,
    )
    if mode == "template":   return _template_summary(**kwargs)
    else: raise ValueError(f"Unknown mode '{mode}'. Use 'template' or 'flan-t5'.")


# Generate batch summaries for each log entry
def generate_summaries(
    results: dict,
    artifacts: dict,
    split: str = "test",
    mode: str = DEFAULT_MODE,
    verbose: bool = True,
) -> list[dict]:
    """
    Parameters
        results   : output of task3_classification.predict()
        artifacts : output of load_artifacts()
        split     : "test" | "train"
        mode      : "template"
        verbose   : print each summary as generated
    Returns
        list[dict], one summary per log entry, with prediction metadata
    """
    df        = artifacts[f"{split}_df"]
    label_map = artifacts['label_map']
    summaries = []

    print(f"\n{'='*60}")
    print(f"  SUMMARY GENERATION  [mode={mode}, split={split}, n={len(df)}]")
    print(f"{'='*60}")

    for i, (_, row) in enumerate(df.iterrows(), 1):
        pred_label = results["y_pred_labels"][i - 1]
        conf       = float(results["confidence"][i - 1])

        summary = generate_summary(
            log_id          = row["log_id"],
            log_message     = row["log_message"],
            service         = row["service"],
            severity        = row["severity"],
            predicted_label = pred_label,
            label_info      = label_map.get(pred_label, {}),
            confidence      = conf,
            mode            = mode,
        )
        # Enrich with prediction metadata
        summary["predicted_label"] = pred_label
        summary["true_label"]      = results["y_true_labels"][i - 1]
        summary["confidence"]      = round(conf, 4)
        summaries.append(summary)

        if verbose:
            _print_summary(summary, i, len(df))

    return summaries


def _print_summary(s: dict, idx: int, total: int) -> None:
    match = "✓" if s.get("true_label") == s.get("predicted_label") else "✗"
    print(f"\n  [{idx}/{total}] {s['log_id']}  {match}  "
          f"pred={s.get('predicted_label')}  conf={s.get('confidence', 0):.3f}")
    print(f"  Summary : {s.get('issue_summary', '')}")
    print(f"  Cause   : {s.get('root_cause', '')}")
    print(f"  Action  : {s.get('recommended_action', '')}")


# Save summaries to disk
def save_summaries(summaries: list[dict], path: Path = SUMMARIES_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(summaries, f, indent=2, ensure_ascii=False)
    print(f"\n {len(summaries)} summaries saved on {path}")

# Load summarries from disk
def load_summaries(path: Path = SUMMARIES_PATH) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        summaries = json.load(f)
    print(f" {len(summaries)} summaries loaded from {path}")
    return summaries

# Summary pipeline
def summarisation_pipeline(
    filepath: str | None = None,
    split: str = "test",
    mode: str = DEFAULT_MODE,
    save: bool = True,
) -> list[dict]:
    

    if ARTIFACT_DIR.exists() and any(ARTIFACT_DIR.iterdir()):
        artifacts = load_artifacts()
    else:
        if not filepath:
            raise ValueError("No model found!")
        artifacts = classification_pipeline(filepath)["artifacts"]

    model   = load_model() if MODEL_PATH.exists() else classification_pipeline(filepath)["model"]
    results = predict(model, artifacts, split=split)

    summaries = generate_summaries(results, artifacts, split=split, mode=mode)

    if save:
        save_summaries(summaries)

    print(f"\n{'='*60}")
    print(" Return summaries as expected ")
    print(f"{'='*60}\n")

    return summaries


if __name__ == "__main__":
    filepath = sys.argv[1] if len(sys.argv) > 1 else None
    mode     = sys.argv[2] if len(sys.argv) > 2 else DEFAULT_MODE
    summarisation_pipeline(filepath=filepath, mode=mode)