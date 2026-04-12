
import os
import json
import shutil
import tempfile
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, UploadFile, File, HTTPException, Query
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from src.data_preprocessing import load_artifacts, preprocess_pipeline, ARTIFACT_DIR
from src.model_classification import classification_pipeline, load_model, predict, predict_unseen, MODEL_PATH
from src.prediction_summary_generation import summarisation_pipeline, load_summaries, generate_summary, SUMMARIES_PATH
from src.model_evaluation     import evaluation_pipeline, REPORT_PATH

# Initiate FastAPI app
app = FastAPI(
    title="Log Classification API",
    description="AI pipeline system log root-cause classification and summarisation.",
    version="1.0.0",
)

# Define Schemas 
class LogEntry(BaseModel):
    log_message : str  = Field(..., example="Connection to database timed out after 30s")
    severity    : str  = Field("Medium", example="High")
    service     : str  = Field("unknown", example="payment-service")


class PredictRequest(BaseModel):
    entries: list[LogEntry] = Field(..., min_length=1)


class PredictionResult(BaseModel):
    log_message     : str
    predicted_label : str
    label_name      : str
    confidence      : float


class SummariseRequest(BaseModel):
    entries : list[LogEntry]
    mode    : str = Field("template", pattern="^(template|flan-t5)$")


class SummaryResult(BaseModel):
    log_message          : str
    predicted_label      : str
    label_name           : str
    confidence           : float
    issue_summary        : str
    root_cause           : str
    impact               : str
    recommended_action   : str
    severity_assessment  : str


# Load models modules
def _require_artifacts() -> dict:
    if not ARTIFACT_DIR.exists() or not any(ARTIFACT_DIR.iterdir()):
        raise HTTPException(
            status_code=503,
            detail="Pipeline not initiated! POST /pipeline/run with your Excel file first.",
        )
    return load_artifacts()


def _require_model():
    if not MODEL_PATH.exists():
        raise HTTPException(
            status_code=503,
            detail="Model not trained. POST /pipeline/run first.",
        )
    return load_model()


# Define the api endpoints
@app.get("/health", tags=["Status"])
def health():
    """ Check the api status is live, returns pipeline readiness."""
    trained   = MODEL_PATH.exists()
    artifacts = ARTIFACT_DIR.exists() and any(ARTIFACT_DIR.iterdir())
    summaries = SUMMARIES_PATH.exists()
    return {
        "status"           : "ok",
        "artifacts_ready"  : artifacts,
        "model_trained"    : trained,
        "summaries_saved"  : summaries,
    }

# 
@app.post("/pipeline/run", tags=["Pipeline"])
async def run_pipeline(
    file        : UploadFile = File(..., description="Excel workbook (.xlsx)"),
    split       : str = Query("test",     description="Evaluation split: test | train"),
    summary_mode: str = Query("template", description="Summary mode: template"),
):
    """
    Dataset upload,  and run the pipeline
    Saves all models to disk for downstream endpoint calls.
    """
    if not file.filename.endswith((".xlsx", ".xls")):
        raise HTTPException(status_code=400, detail="Upload an Excel file (.xlsx)")

    # Save upload to a temp file
    with tempfile.NamedTemporaryFile(delete=False, suffix=".xlsx") as tmp:
        shutil.copyfileobj(file.file, tmp)
        tmp_path = tmp.name

    try:
        output = evaluation_pipeline(
            filepath=tmp_path,
            split=split,
            summary_mode=summary_mode,
            save=True,
        )
    finally:
        os.unlink(tmp_path)

    return {
        "message"      : "Pipeline completed successfully.",
        "overall_metrics": output["metrics"]["overall"],
        "summary_stats": output["summary_stats"],
    }

# Prediction endpoint
@app.post("/predict", response_model=list[PredictionResult], tags=["Classification"])
def predict_logs(request: PredictRequest):
    """
    Returns
        predicted root-cause label and confidence per entry.
    """
    artifacts = _require_artifacts()
    model     = _require_model()

    results = predict_unseen(
        model        = model,
        artifacts    = artifacts,
        log_messages = [e.log_message for e in request.entries],
        severities   = [e.severity    for e in request.entries],
        services     = [e.service     for e in request.entries],
    )
    return results

# Summary endpoint
@app.post("/summarise", response_model=list[SummaryResult], tags=["Summarisation"])
def summarise_logs(request: SummariseRequest):
    artifacts = _require_artifacts()
    model     = _require_model()

    predictions = predict_unseen(
        model        = model,
        artifacts    = artifacts,
        log_messages = [e.log_message for e in request.entries],
        severities   = [e.severity    for e in request.entries],
        services     = [e.service     for e in request.entries],
    )

    label_map = artifacts["label_map"]
    output    = []

    for entry, pred in zip(request.entries, predictions):
        label_info = label_map.get(pred["predicted_label"], {})
        summary    = generate_summary(
            log_id          = "LIVE",
            log_message     = entry.log_message,
            service         = entry.service,
            severity        = entry.severity,
            predicted_label = pred["predicted_label"],
            label_info      = label_info,
            confidence      = pred["confidence"],
            mode            = request.mode,
        )
        output.append({
            **pred,
            "issue_summary"      : summary.get("issue_summary", ""),
            "root_cause"         : summary.get("root_cause", ""),
            "impact"             : summary.get("impact", ""),
            "recommended_action" : summary.get("recommended_action", ""),
            "severity_assessment": summary.get("severity_assessment", entry.severity),
        })

    return output

# Evaluation endpoint
@app.get("/evaluate", tags=["Evaluation"])
def get_evaluation(split: str = Query("train")):
    """
    Returns
        saved evaluation report. Run /pipeline/run first to generate it.
    """
    if REPORT_PATH.exists():
        with open(REPORT_PATH) as f:
            return json.load(f)

    # Recompute if report missing but artefacts exist
    artifacts = _require_artifacts()
    model     = _require_model()
    results   = predict(model, artifacts, split=split)

    from src.model_evaluation import compute_metrics, analyse_confidence, analyse_errors
    metrics    = compute_metrics(results, artifacts)
    confidence = analyse_confidence(results)
    errors     = analyse_errors(results)

    return {
        "split"     : split,
        "metrics"   : metrics,
        "confidence": confidence,
        "errors"    : errors,
    }

# Batch of Summaries endpoint
@app.get("/summaries", tags=["Summarisation"])
def get_summaries(
    label      : Optional[str] = Query(None, description="Filter by predicted label, e.g. RC-03"),
    correct_only: bool         = Query(False, description="Return only correctly classified entries"),
):
    if not SUMMARIES_PATH.exists():
        raise HTTPException(
            status_code=404,
            detail="No summaries found. Run /pipeline/run first.",
        )
    summaries = load_summaries()

    if label:
        summaries = [s for s in summaries if s.get("predicted_label") == label.upper()]
    if correct_only:
        summaries = [s for s in summaries if s.get("true_label") == s.get("predicted_label")]

    return {"count": len(summaries), "summaries": summaries}