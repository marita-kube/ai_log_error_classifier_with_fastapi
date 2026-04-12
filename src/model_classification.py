import sys
import joblib
import numpy as np
import pandas as pd
from pathlib import Path

from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.calibration import CalibratedClassifierCV
from scipy.sparse import hstack, csr_matrix

from src.data_preprocessing import load_artifacts, preprocess_pipeline, ARTIFACT_DIR
from src.data_preprocessing import clean_text

# Define the model configs
MODEL_TYPE   = "logreg"   # "logreg" | "svm"
MODEL_PATH   = ARTIFACT_DIR / "classifier.pkl"
RANDOM_STATE = 42
CV_FOLDS     = 5

# Build the Model  
def _build_model(model_type: str = MODEL_TYPE):
    if model_type == "logreg":
        return LogisticRegression(
            max_iter=1000,
            solver="lbfgs",
            C=1.0,
            random_state=RANDOM_STATE,
        )
    elif model_type == "svm":
        base = LinearSVC(max_iter=2000, random_state=RANDOM_STATE)
        return CalibratedClassifierCV(base, cv=3)
    else:
        raise ValueError(f"Unknown model_type '{model_type}'. Use 'logreg' or 'svm'.")


# Train the model, 
def train_classifier(artifacts: dict, model_type: str = MODEL_TYPE):
    """
    Parameters
        artifacts  : dict from load_artifacts() or preprocess_pipeline()
        model_type : "logreg" | "svm"
    Returns
        model : fitted estimator
        cv_scores : np.ndarray of per-fold accuracy scores
    """
    X_train, y_train = artifacts["X_train"], artifacts["y_train"]
    model = _build_model(model_type)

    print(f"\n{'='*60}")
    print(f"  MODEL CLASSIFICATION  [{model_type.upper()}]")
    print(f"{'='*60}")

    # Cross-validation on training data only
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    cv_scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="accuracy")
    print(f"\n  {CV_FOLDS}-fold CV accuracy : {cv_scores.mean():.3f} ± {cv_scores.std():.3f}")
    print(f"  Per-fold             : {np.round(cv_scores, 3)}")

    # Fit on full training set
    model.fit(X_train, y_train)
    print(f"\n  Model trained on  {X_train.shape[0]} training samples "
          f"({X_train.shape[1]} features)")
    return model, cv_scores


# Prediction module
def predict(
    model,
    artifacts: dict,
    split: str = "test",
) -> dict:
    """
    Parameters
        model     : fitted estimator from train_classifier()
        artifacts : dict from load_artifacts()
        split     : "test" | "train"
    Returns:
        dict with keys:
            y_true, y_pred (int arrays),
            y_pred_labels, y_true_labels (RC-xx strings),
            confidence (max predicted probability per row),
            log_ids (from the corresponding DataFrame)
    """
    le = artifacts["label_encoder"]
    df = artifacts[f"{split}_df"]
    X  = artifacts[f"X_{split}"]
    y  = artifacts[f"y_{split}"]

    y_pred       = model.predict(X)
    probabilities = model.predict_proba(X)
    confidence   = probabilities.max(axis=1)

    results = {
        "y_true"        : y,
        "y_pred"        : y_pred,
        "y_true_labels" : le.inverse_transform(y),
        "y_pred_labels" : le.inverse_transform(y_pred),
        "confidence"    : confidence,
        "log_ids"       : df["log_id"].tolist(),
    }

    _print_predictions(results, split)
    return results


def _print_predictions(results: dict, split: str) -> None:
    print(f"\n  Predict on {split} set ({'─'*30})")
    correct = (results["y_true"] == results["y_pred"]).sum()
    total   = len(results["y_true"])
    print(f"  Correct : {correct}/{total}  ({correct/total:.1%})")
    print(f"  Avg confidence : {results['confidence'].mean():.3f}\n")
    print(f"  {'log_id':<12} {'true':<8} {'predicted':<10} {'conf':>6}  match")
    print(f"  {'─'*52}")
    for log_id, true, pred, conf in zip(
        results["log_ids"],
        results["y_true_labels"],
        results["y_pred_labels"],
        results["confidence"],
    ):
        ok = "✓" if true == pred else "✗"
        print(f"  {log_id:<12} {true:<8} {pred:<10} {conf:>6.3f}  {ok}")


# Predict on unseen data
def predict_unseen(
    model,
    artifacts: dict,
    log_messages: list[str],
    severities: list[str] | None = None,
    services: list[str] | None = None,
) -> list[dict]:
    """
    Parameters
        model        : fitted estimator
        artifacts    : dict from load_artifacts()
        log_messages : list of raw log_message strings
        severities   : optional list matching log_messages (default: "Medium")
        services     : optional list matching log_messages (default: "unknown")
    Returns
        list of dicts: [{log_message, predicted_label, label_name, confidence}, ...]
    """

    n = len(log_messages)
    severities = severities or ["Medium"] * n
    services   = services   or ["unknown"] * n

    # Text features
    cleaned  = [clean_text(m) for m in log_messages]
    X_text   = artifacts["vectorizer"].transform(cleaned)

    # Metadata features, align to training schema
    sev_enc  = artifacts["severity_enc"]
    svc_cols = artifacts["service_cols"]["columns"]

    sev_vals  = sev_enc.transform([[s] for s in severities])
    svc_dummies = pd.get_dummies(pd.Series(services))
    svc_aligned = svc_dummies.reindex(columns=svc_cols, fill_value=0).values.astype(float)
    X_meta    = csr_matrix(np.hstack([sev_vals, svc_aligned]))

    X = hstack([X_text, X_meta], format="csr")

    le         = artifacts["label_encoder"]
    label_map  = artifacts["label_map"]
    y_pred     = model.predict(X)
    probs      = model.predict_proba(X)
    confidence = probs.max(axis=1)
    pred_labels = le.inverse_transform(y_pred)

    results = []
    for msg, label, conf in zip(log_messages, pred_labels, confidence):
        results.append({
            "log_message"     : msg,
            "predicted_label" : label,
            "label_name"      : label_map.get(label, {}).get("label", "Unknown"),
            "confidence"      : round(float(conf), 4),
        })

    print(f"\n  Predictions on unseen data ")
    for r in results:
        print(f"  [{r['predicted_label']}] {r['label_name']} (conf={r['confidence']:.3f})")
        print(f"  {r['log_message'][:90]}\n")

    return results


# Save the model
def save_model(model, path: Path = MODEL_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    print(f"\n  Model created in {path}  ({path.stat().st_size/1024:.1f} KB)")


def load_model(path: Path = MODEL_PATH):
    model = joblib.load(path)
    print(f" Model loaded from {path}")
    return model

# Classification Orchestration pipeline 
def classification_pipeline(
    filepath: str | None = None,
    model_type: str = MODEL_TYPE,
) -> dict:
    """
    Parameters
        filepath   : 
        model_type : "logreg" | "svm"

    Returns
        dict with keys: model, cv_scores, test_results, train_results, artifacts
    """
    # run preprocessing if not yet saved
    if ARTIFACT_DIR.exists() and any(ARTIFACT_DIR.iterdir()):
        artifacts = load_artifacts()
    else:
        if not filepath:
            raise ValueError("No saved artefacts found. Pass filepath to run Task 2 first.")
        artifacts = preprocess_pipeline(filepath, save=True)

    model, cv_scores = train_classifier(artifacts, model_type)
    test_results  = predict(model, artifacts, split="test")
    train_results = predict(model, artifacts, split="train")
    save_model(model)

    print(f"\n{'='*60}")
    print("  Ensure classification runs as expected")
    print(f"{'='*60}\n")

    return {
        "model"        : model,
        "cv_scores"    : cv_scores,
        "test_results" : test_results,
        "train_results": train_results,
        "artifacts"    : artifacts,
    }

if __name__ == "__main__":
    filepath = sys.argv[1] if len(sys.argv) > 1 else None
    output   = classification_pipeline(filepath)