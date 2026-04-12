"""
TASK 4 — Structured Issue Summary Generation
=============================================
Uses the Anthropic API (Claude) to generate a concise, structured
summary for each log entry, enriched with its predicted root cause.

Imports from:
  task2_preprocessing  — load_artifacts, ARTIFACT_DIR
  task3_classification — classification_pipeline, load_model, predict

Dependencies:
  pip install anthropic
"""

import sys
import json
import time
import joblib
from pathlib import Path

import anthropic

from preprocessing  import load_artifacts, ARTIFACT_DIR
from classification import classification_pipeline, load_model, predict

# ── Config ────────────────────────────────────────────────────────────────────
MODEL          = "claude-sonnet-4-20250514"
MAX_TOKENS     = 400
SUMMARIES_PATH = ARTIFACT_DIR / "summaries.json"
RETRY_DELAY    = 2    # seconds between retries on rate-limit
MAX_RETRIES    = 3


# ── Prompt builder ────────────────────────────────────────────────────────────
def _build_prompt(
    log_id: str,
    log_message: str,
    service: str,
    severity: str,
    predicted_label: str,
    label_info: dict,
) -> str:
    """
    Construct a structured prompt for a single log entry.
    Injects predicted root cause and label metadata as context.
    """
    return f"""You are a senior site reliability engineer reviewing a system error log.

Log entry:
  ID       : {log_id}
  Service  : {service}
  Severity : {severity}
  Message  : {log_message}

Predicted root cause:
  Code        : {predicted_label}
  Category    : {label_info.get('label', 'Unknown')}
  Description : {label_info.get('description', '')}
  Keywords    : {label_info.get('keywords', '')}

Respond ONLY with a valid JSON object — no markdown, no preamble — using exactly these keys:

{{
  "log_id"          : "{log_id}",
  "issue_summary"   : "<one sentence describing what went wrong>",
  "root_cause"      : "<one sentence explaining the likely cause>",
  "impact"          : "<one sentence on potential business/system impact>",
  "recommended_action": "<one sentence on the immediate remediation step>",
  "severity_assessment": "<Critical | High | Medium>"
}}"""


# ── LLM call (single entry) ───────────────────────────────────────────────────
def generate_summary(
    client: anthropic.Anthropic,
    log_id: str,
    log_message: str,
    service: str,
    severity: str,
    predicted_label: str,
    label_info: dict,
) -> dict:
    """
    Call Claude to generate a structured summary for one log entry.
    Retries up to MAX_RETRIES times on transient errors.

    Returns
    -------
    dict — parsed JSON summary, or an error placeholder on failure
    """
    prompt = _build_prompt(
        log_id, log_message, service, severity, predicted_label, label_info
    )

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            response = client.messages.create(
                model=MODEL,
                max_tokens=MAX_TOKENS,
                messages=[{"role": "user", "content": prompt}],
            )
            raw = response.content[0].text.strip()
            return json.loads(raw)

        except json.JSONDecodeError:
            # Model returned non-JSON — return raw text wrapped in structure
            return {
                "log_id"             : log_id,
                "issue_summary"      : raw[:200],
                "root_cause"         : "Parse error — raw response stored",
                "impact"             : "Unknown",
                "recommended_action" : "Review raw response",
                "severity_assessment": severity,
            }
        except anthropic.RateLimitError:
            if attempt < MAX_RETRIES:
                time.sleep(RETRY_DELAY * attempt)
            else:
                return _error_summary(log_id, severity, "Rate limit exceeded")
        except Exception as e:
            return _error_summary(log_id, severity, str(e))


def _error_summary(log_id: str, severity: str, reason: str) -> dict:
    return {
        "log_id"             : log_id,
        "issue_summary"      : f"Summary generation failed: {reason}",
        "root_cause"         : "N/A",
        "impact"             : "N/A",
        "recommended_action" : "Retry or inspect log manually",
        "severity_assessment": severity,
    }


# ── Batch summary generation ──────────────────────────────────────────────────
def generate_summaries(
    client: anthropic.Anthropic,
    results: dict,
    artifacts: dict,
    split: str = "test",
    verbose: bool = True,
) -> list[dict]:
    """
    Generate a structured summary for every entry in a prediction result set.

    Parameters
    ----------
    client    : anthropic.Anthropic instance
    results   : output of task3_classification.predict()
    artifacts : output of load_artifacts()
    split     : "test" | "train" — selects the matching DataFrame
    verbose   : print each summary as it is generated

    Returns
    -------
    list[dict] — one structured summary dict per log entry
    """
    df        = artifacts[f"{split}_df"]
    label_map = artifacts["label_map"]
    summaries = []

    print(f"\n{'='*60}")
    print(f"  TASK 4 — SUMMARY GENERATION  [{split} set, {len(df)} entries]")
    print(f"{'='*60}")

    for i, (_, row) in enumerate(df.iterrows(), 1):
        log_id    = row["log_id"]
        pred_label = results["y_pred_labels"][i - 1]
        label_info = label_map.get(pred_label, {})

        summary = generate_summary(
            client       = client,
            log_id       = log_id,
            log_message  = row["log_message"],
            service      = row["service"],
            severity     = row["severity"],
            predicted_label = pred_label,
            label_info   = label_info,
        )
        # Attach prediction metadata for downstream use in Task 5
        summary["predicted_label"] = pred_label
        summary["true_label"]      = results["y_true_labels"][i - 1]
        summary["confidence"]      = round(float(results["confidence"][i - 1]), 4)
        summaries.append(summary)

        if verbose:
            _print_summary(summary, i, len(df))

    return summaries


def _print_summary(s: dict, idx: int, total: int) -> None:
    match = "✓" if s.get("true_label") == s.get("predicted_label") else "✗"
    print(f"\n  [{idx}/{total}] {s['log_id']}  {match}  "
          f"pred={s.get('predicted_label')}  conf={s.get('confidence', '?')}")
    print(f"  Summary   : {s.get('issue_summary', '')}")
    print(f"  Root cause: {s.get('root_cause', '')}")
    print(f"  Action    : {s.get('recommended_action', '')}")


# ── Persistence ───────────────────────────────────────────────────────────────
def save_summaries(summaries: list[dict], path: Path = SUMMARIES_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(summaries, f, indent=2, ensure_ascii=False)
    print(f"\n  ✓ {len(summaries)} summaries saved → {path}")


def load_summaries(path: Path = SUMMARIES_PATH) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        summaries = json.load(f)
    print(f"  ✓ {len(summaries)} summaries loaded from {path}")
    return summaries


# ── Orchestrated pipeline ─────────────────────────────────────────────────────
def summarisation_pipeline(
    api_key: str,
    filepath: str | None = None,
    split: str = "test",
    save: bool = True,
) -> list[dict]:
    """
    End-to-end Task 4 pipeline.

    Loads Task 2 artefacts and Task 3 model (running upstream tasks if needed),
    then generates and optionally saves structured summaries for each log entry.

    Parameters
    ----------
    api_key  : Anthropic API key
    filepath : Excel path — only needed if Task 2 artefacts are absent
    split    : "test" | "train"
    save     : persist summaries to disk if True

    Returns
    -------
    list[dict] — structured summaries
    """
    client = anthropic.Anthropic(api_key=api_key)

    # Load or build upstream artefacts
    if ARTIFACT_DIR.exists() and any(ARTIFACT_DIR.iterdir()):
        artifacts = load_artifacts()
    else:
        if not filepath:
            raise ValueError("No saved artefacts. Pass filepath to run Tasks 2-3 first.")
        output    = classification_pipeline(filepath)
        artifacts = output["artifacts"]

    # Load or train classifier
    from classification import MODEL_PATH
    if MODEL_PATH.exists():
        model = load_model()
    else:
        output = classification_pipeline(filepath, )
        model  = output["model"]

    results   = predict(model, artifacts, split=split)
    summaries = generate_summaries(client, results, artifacts, split=split)

    if save:
        save_summaries(summaries)

    print(f"\n{'='*60}")
    print("  ✓ Task 4 complete — summaries ready for Task 5 (Evaluation)")
    print(f"{'='*60}\n")

    return summaries


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import os
    api_key  = os.getenv("ANTHROPIC_API_KEY") or (sys.argv[1] if len(sys.argv) > 1 else "")
    filepath = sys.argv[2] if len(sys.argv) > 2 else None

    if not api_key:
        print("Usage: python task4_summarisation.py <ANTHROPIC_API_KEY> [excel_path]")
        sys.exit(1)

    summaries = summarisation_pipeline(api_key=api_key, filepath=filepath)

##


# ══════════════════════════════════════════════════════════════════════════════
# MODE 2 — FLAN-T5 SUMMARISER  (optional, free, local)
# ══════════════════════════════════════════════════════════════════════════════

_flan_pipeline = None   # lazy-loaded once on first use


def _load_flan():
    global _flan_pipeline
    if _flan_pipeline is None:
        try:
            from transformers import pipeline
            print(f"\n  Loading {FLAN_MODEL_ID} (first run downloads ~300 MB)...")
            _flan_pipeline = pipeline(
                "text2text-generation",
                model=FLAN_MODEL_ID,
                max_new_tokens=120,
            )
            print("  ✓ FLAN-T5 ready.")
        except ImportError:
            raise ImportError(
                "Run: pip install transformers sentencepiece torch\n"
                "Or use the default: mode='template'"
            )
    return _flan_pipeline


def _flan_field(pipe, prompt: str) -> str:
    return pipe(prompt, do_sample=False)[0]["generated_text"].strip().rstrip(".")


def _flan_summary(
    log_id: str,
    log_message: str,
    service: str,
    severity: str,
    predicted_label: str,
    label_info: dict,
    confidence: float,
) -> dict:
    """Generate each summary field by prompting FLAN-T5 individually."""
    pipe       = _load_flan()
    label_name = label_info.get("label", predicted_label)
    resolution = label_info.get("resolution", "investigate the issue")
    ctx = (
        f"Log from {service} (severity: {severity}): {log_message[:200]} "
        f"Root cause category: {label_name}."
    )
    fields = {
        "issue_summary"      : f"Summarize this system error in one sentence: {ctx}",
        "root_cause"         : f"In one sentence, explain the root cause: {ctx}",
        "impact"             : f"In one sentence, what is the business impact: {ctx}",
        "recommended_action" : f"In one sentence, recommend a fix: {ctx} Typical resolution: {resolution}.",
    }
    result = {"log_id": log_id, "severity_assessment": severity}
    for key, prompt in fields.items():
        result[key] = _flan_field(pipe, prompt)
    return result



# ══════════════════════════════════════════════════════════════════════════════
# MODE 2 — FLAN-T5 SUMMARISER  (optional, free, local)
# ══════════════════════════════════════════════════════════════════════════════

_flan_pipeline = None   # lazy-loaded once on first use


def _load_flan():
    global _flan_pipeline
    if _flan_pipeline is None:
        try:
            from transformers import pipeline
            print(f"\n  Loading {FLAN_MODEL_ID} (first run downloads ~300 MB)...")
            _flan_pipeline = pipeline(
                "text2text-generation",
                model=FLAN_MODEL_ID,
                max_new_tokens=120,
            )
            print("  ✓ FLAN-T5 ready.")
        except ImportError:
            raise ImportError(
                "Run: pip install transformers sentencepiece torch\n"
                "Or use the default: mode='template'"
            )
    return _flan_pipeline


def _flan_field(pipe, prompt: str) -> str:
    return pipe(prompt, do_sample=False)[0]["generated_text"].strip().rstrip(".")


def _flan_summary(
    log_id: str,
    log_message: str,
    service: str,
    severity: str,
    predicted_label: str,
    label_info: dict,
    confidence: float,
) -> dict:
    """Generate each summary field by prompting FLAN-T5 individually."""
    pipe       = _load_flan()
    label_name = label_info.get("label", predicted_label)
    resolution = label_info.get("resolution", "investigate the issue")
    ctx = (
        f"Log from {service} (severity: {severity}): {log_message[:200]} "
        f"Root cause category: {label_name}."
    )
    fields = {
        "issue_summary"      : f"Summarize this system error in one sentence: {ctx}",
        "root_cause"         : f"In one sentence, explain the root cause: {ctx}",
        "impact"             : f"In one sentence, what is the business impact: {ctx}",
        "recommended_action" : f"In one sentence, recommend a fix: {ctx} Typical resolution: {resolution}.",
    }
    result = {"log_id": log_id, "severity_assessment": severity}
    for key, prompt in fields.items():
        result[key] = _flan_field(pipe, prompt)
    return result


# ══════════════════════════════════════════════════════════════════════════════
# UNIFIED ENTRY POINT
# ══════════════════════════════════════════════════════════════════════════════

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
    Generate a structured summary for a single log entry.

    Parameters
    ----------
    mode : "template" (default, no dependencies) | "flan-t5" (local LLM)
    """
    kwargs = dict(
        log_id=log_id, log_message=log_message, service=service,
        severity=severity, predicted_label=predicted_label,
        label_info=label_info, confidence=confidence,
    )
    if mode == "template":   return _template_summary(**kwargs)
    elif mode == "flan-t5":  return _flan_summary(**kwargs)
    else: raise ValueError(f"Unknown mode '{mode}'. Use 'template' or 'flan-t5'.")
