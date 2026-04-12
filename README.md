# Error Log Classification Pipeline
# ai_log_error_classifier_with_fastapi
An AI classification pipeline that predicts root causes categories on unseen data entries, generates issue summary per entry, outputs the evaluation metrics and exposes the pipeline with a FastAPI service.

# FastAPI Project Setup

### 1. Clone the Repository

- git clone https://github.com/marita-kube/ai_log_error_classifier_with_fastapi.git
- cd <your-project-folder>

## 1.1 Install uv from the cli

- pip install uv

## 1.2 Create and activate the virtual environment

- uv venv
- source .venv/bin/activate  # On Windows: .venv\Scripts\activate

## 1.3 Sync the project and launch the pipeline

- uv sync
- uvicorn main:app --reload

## Table of Contents

1. [Model Approach & Reasoning](#1-model-approach--reasoning)
2. [Data Preprocessing](#2-data-preprocessing)
3. [Evaluation Results](#3-evaluation-results)
4. [Observed Tradeoffs](#4-observed-tradeoffs)
5. [Limitations](#5-limitations)
6. [Productionisation Roadmap](#6-productionisation-roadmap)
7. [Project Structure](#7-project-structure)
8. [Quickstart](#8-quickstart)
9. [API Reference](#9-api-reference)
10. [Dataset Format](#10-dataset-format)


## 1. Model Approach & Reasoning

### Chosen model: Logistic Regression (One-vs-Rest)

Given the constraints of a 120-row, 8-class dataset, the primary classifier is **Logistic Regression with a one-vs-rest strategy** fitted on a combined TF-IDF + metadata feature matrix.

**Why not a neural network or fine-tuned LLM?**

The dataset is intentionally small (~15 examples per class). Deep learning models require substantially more labelled data to generalise reliably; on this scale they overfit badly and their performance is difficult to interpret. Logistic Regression with TF-IDF is a well-understood, sample-efficient baseline that converges fast, outputs calibrated probabilities, and is easy to audit — all of which matter in an operations context where explainability is as important as accuracy.

**Why TF-IDF over embeddings?**

Pre-trained embeddings (e.g. `sentence-transformers`) would likely outperform TF-IDF on a larger corpus. At 120 rows however, the vocabulary overlap between train and test is high enough that TF-IDF captures the discriminative signal (error codes, service names, exception types) without requiring an external model dependency or GPU. The `sublinear_tf=True` setting dampens common error boilerplate so rarer but more diagnostic terms carry more weight.

**Why include metadata features (severity, service)?**

Raw log text alone is sometimes ambiguous — the same timeout message can originate from a network issue or a database saturation event depending on the source service. Encoding `severity` as an ordinal and `service` as one-hot features and stacking them alongside TF-IDF gives the model complementary signal that the text alone cannot resolve.

**Alternative (swap-in):** A `LinearSVC` wrapped in `CalibratedClassifierCV` is included as a one-line configuration swap (`MODEL_TYPE = "svm"`) for cases where decision boundary sharpness matters more than probability calibration.

**Summary generation:** A deterministic template engine (default) fills six structured fields — `issue_summary`, `root_cause`, `impact`, `recommended_action`, `severity_assessment` — from the label map and predicted confidence. An optional FLAN-T5 mode (`google/flan-t5-base`) provides free, locally-run natural language generation for more readable output without an API key.

## 2. Data Preprocessing

All steps are implemented in `data_preprocessing.py`. Encoders are fitted exclusively on the training split to prevent data leakage. While the provided data is clean and devoid of noise, the preprocessing takes into account a real error log template variables and edge cases where we have more data and therefore possiblle inaccurate entries.

### 2.1 Text cleaning (`clean_text`)

Applied to the `log_message` column before any vectorisation:
Below are the steps taken in the preprocessing process:
a). Lowercase, this is to Normalise case to prevents items like `Timeout` and `timeout` from being treated as distinct tokens
b). Abbreviation expansion, `db to database`, `auth to authentication`, `conn to connection`, etc. This is to align abbreviations to their full forms so TF-IDF treats them as the same token |
c). Hex/UUID removal, Strips `0x...` addresses and UUIDs, Pure noise — no discriminative value |
d). Standalone number removal, Strips port numbers, error codes, raw integers and avoids sparse, non-generalising numeric tokens.
e). Punctuation stripping, removes all except hyphens and preserves compound terms like `out-of-memory` |
f). Snake_case splitting,`connection_timeout → connection timeout`, this prevents under-splitting of structured log tokens.
g). Domain stopword removal, removes `error`, `failed`, `detected`, as these appear in nearly every log and add no class-discriminating signal.

### 2.2 Train / test split

- **Strategy:** Stratified shuffle split (scikit-learn `StratifiedShuffleSplit`)
- **Ratio:** 80% train / 20% test 
- **Seed:** `42` for reproducibility
- Stratification ensures all 8 root-cause classes are proportionally represented in both splits, to prevent class imbalance as some classes have as few as 15 examples

### 2.3 TF-IDF vectorisation

a). `max_features`, set to 300, to Cap vocabulary to prevent overfitting on a 96-row training set
b). `ngram_range`,set `(1, 2)`, Bigrams capture compound diagnostic phrases (e.g. `memory leak`, `connection refused`)
c). `sublinear_tf`, set to `True`,  Log-scales term frequency to reduce dominance of generic high-frequency tokens
c). `min_df`, set to 2,  drops hapax legomena (tokens appearing in only one document)
d).`max_df` set to 0.95, drops near-universal tokens that carry no class signal

### 2.4 Metadata encoding

**Severity:** Ordinal encoding - `Medium=0`, `High=1`, `Critical=2`
**Service:** One-hot encoding; test columns are aligned to training schema (unseen services receive all-zero rows rather than raising an error)

### 2.5 Feature combination

TF-IDF and metadata sparse matrices are horizontally stacked (`scipy.sparse.hstack`) into a single combined feature matrix passed to the classifier. Label strings (RC-01…RC-08) are integer-encoded via `LabelEncoder`.

### 2.6 Saving Artefact to disk

All fitted objects — vectoriser, label encoder, severity encoder, service column list, split DataFrames, and feature matrices, are serialised with `joblib` into an `artifacts/` directory. Downstream tasks load from disk, never re-fit.

## 3. Evaluation Results

### 3.1 Overall metrics (test set)
Model Accuracy: 0.875

"metrics": {
  "overall": {
    "accuracy": 0.875,
    "macro_f1": 0.9063,
    "weighted_f1": 0.8791,
    "macro_precision": 0.8710,
    "macro_recall": 0.8754,
    "Cross-val accuracy (5-fold, train set)": 0.834 ± 0.048
  }
}

### 3.2 Per-class breakdown
"per_class": {
  "RC-01": {
    "precision": 1.0,
    "recall": 1.0,
    "f1": 1.0,
    "support": 3
  },
  "RC-02": {
    "precision": 1.0,
    "recall": 0.67,
    "f1": 0.80,
    "support": 3
  },
  "RC-03": {
    "precision": 0.75,
    "recall": 1.0,
    "f1": 0.86,
    "support": 3
  },
  "RC-04": {
    "precision": 0.75,
    "recall": 1.0,
    "f1": 0.86,
    "support": 3
  },
  "RC-05": {
    "precision": 1.0,
    "recall": 0.75,
    "f1": 0.86,
    "support": 4
  },
  "RC-06": {
    "precision": 1.0,
    "recall": 1.0,
    "f1": 1.0,
    "support": 2
  },
  "RC-07": {
    "precision": 1.0,
    "recall": 0.67,
    "f1": 0.80,
    "support": 3
  },
  "RC-08": {
    "precision": 0.75,
    "recall": 1.0,
    "f1": 0.86,
    "support": 3
  }
}

### 3.3 Confidence distribution

"confidence": {
  "high (≥0.85)": {
    "count": 15,
    "accuracy": 1.0
  },
  "moderate (0.60–0.85)": {
    "count": 6,
    "accuracy": 0.8333
  },
  "low (<0.60)": {
    "count": 3,
    "accuracy": 0.3333
  }
}
### 3.4 Top misclassification pairs
"top_misclassifications": [
  {
    "true": "RC-02",
    "predicted": "RC-04",
    "count": 1,
    "true_label": "Resource Exhaustion",
    "predicted_label": "Network / Connectivity Issue",
    "likely_cause": "Timeout language in resource exhaustion logs overlaps with network timeout vocabulary"
  },
  {
    "true": "RC-05",
    "predicted": "RC-03",
    "count": 1,
    "true_label": "Deployment / Config Error",
    "predicted_label": "Authentication / Auth Failure",
    "likely_cause": "Missing auth-related env vars in a bad deployment surface as authentication errors in log text"
  },
  {
    "true": "RC-07",
    "predicted": "RC-08",
    "count": 1,
    "true_label": "Dependency / Third-party Error",
    "predicted_label": "Data / Input Validation Error",
    "likely_cause": "Malformed upstream API responses are lexically identical to local payload parse failures"
  }
]

### 3.5 Summary coverage (Task 4)
"errors": [],
"summary_stats": {
  "total_summaries": 24,
  "complete_summaries": 24,
  "completeness_rate": 1.0,
  "summaries_with_correct_prediction": 21,
  "average_confidence": 0.5724
}

## 4. Tradeoffs

### Interpretability vs. accuracy
Logistic Regression is fully inspectable, you can examine the highest-weight TF-IDF tokens per class to understand why a prediction was made. A transformer-based classifier would likely achieve higher accuracy on this task but its decisions would be opaque, which is a meaningful disadvantage for an ops team that needs to trust and audit the system..

### Small vocabulary cap (300 features)
Capping TF-IDF at 300 features reduces overfitting risk on the training set but may discard discriminative rare terms that appear only a handful of times. Increasing `max_features` to 500–1000 is worth testing once more labelled data is available.

### Stratified split at 120 rows
With <15 examples per class, a 20% test split yields approximately 3 test examples per class. At this scale, a single misclassification can move a per-class F1 score by over 30 points, metric variance is high and conclusions about individual class performance should be treated cautiously.

### Metadata encoding rigidity
Service names seen at inference time that were not present in training receive an all-zero one-hot row. This is safe but means the model cannot leverage service identity for novel services. A frequency-based bucketing scheme, mapping rare services to an `other` category during training would generalise better.

## 5. Limitations

**Dataset size.** 120 synthetic examples is sufficient to demonstrate the pipeline architecture but insufficient to draw confident conclusions about real-world performance. Generalisation to unseen log formats, new services, or edge-case error messages is not guaranteed.

**Synthetic data.** The dataset was generated rather than drawn from a live production system. Real logs tend to be noisier, more varied in format, and contain domain-specific language that a synthetic corpus will not capture. Performance on real logs may differ from the reported metrics.

**Fixed label schema.** The model can only predict one of the eight predefined root-cause categories (RC-01–RC-08). Logs that do not cleanly map to any of these categories will be assigned to the nearest class rather than flagged out.

**No temporal awareness.** The model treats each log entry independently. Cascading failures, where a root cause in service A triggers errors in services B and C, are invisible with the current approach. A production-grade system would correlate log entries across time windows.

**Single-label classification.** Each log entry is assigned exactly one root cause. In practice, some failures have compound causes (e.g. a memory leak that triggers a connection timeout) which a multi-label classifier would handle more faithfully.

**No active learning loop.** When the model is wrong, there is no mechanism to feed corrections back into training. In production, operator corrections are a valuable labelling signal that this prototype does not exploit.

## 6. Production Ready Pipeline

### 6.1 Monitoring

Deploy a monitoring layer that tracks the following signals in real time:

**Prediction throughput** — requests per second to `/predict` and `/summarise`, with alerting on drops indicating service degradation.

**Per-class prediction frequency** — track the rolling proportion of each RC label predicted. Sudden spikes in one category (e.g. RC-03 suddenly representing 60% of predictions) may indicate a real incident or a data quality issue.

**Latency percentiles** — p50, p95, p99 response times for each endpoint. Expose via `/metrics` (Prometheus and Grafana for metrics) and alert on p95 exceeding an agreed SLA threshold.

**Error rates**,HTTP 4xx/5xx rates and any JSON parse failures in the summarisation layer.

### 6.2 Drift Detection

Two categories of drift that can be monitored independently:

**Data drift**,  the statistical properties of incoming log messages shift away from the training distribution.
- Compute the mean TF-IDF cosine similarity between incoming inference batches and the training corpus. Alert when the rolling 7-day mean falls below a configured threshold.
- Track vocabulary coverage: what proportion of tokens in incoming logs are in the fitted vectoriser vocabulary. A sustained drop signals new terminology the model was not trained on.
- Use a tool like **NannyML** to run automated drift reports on a daily schedule against a reference window of the training data.

**Concept drift** — the relationship between log text and root cause changes, e.g. because services are refactored and old error patterns now map to different causes.
- If ground truth labels are available (e.g. from operator corrections), track rolling accuracy on a labelled validation stream and alert when accuracy drops below a threshold (e.g. 10 points below initial test accuracy).
- Schedule monthly model retraining against an updated labelled dataset,  use a holdout set from the most recent month as the evaluation window.

### 6.3 Scaling

**Horizontal scaling**, the FastAPI application is stateless at inference time (all state is in `artifacts/`). Run multiple replicas behind a in the cloud would be a viable option.

**Async inference**, for high-volume batch classification, decouple `/predict` from the response by accepting log entries into a queue say **Kafka** and processing them asynchronously with worker processes. Return a job ID immediately and expose a `GET /results/{job_id}` endpoint.

**Model serving**, for heavier models (e.g. a fine-tuned transformer replacing Logistic Regression), replace the in-process `joblib.load` with a dedicated model server e.g, **TorchServe** to enable GPU utilisation, batching, and independent scaling of the inference layer from the API layer.

**Caching**, identical log messages, common in burst failure scenarios, can be cached at the API layer with a short TTL to avoid redundant inference.

### 6.4 Reliability

**Containerisation**,  the included `Dockerfile` produces a reproducible image. Deploy via **Kubernetes** with liveness (`/health`) and readiness probes.

**Artefact versioning**, tag each trained model and vectoriser with a version and training date. Store all versions in object storage. The API should expose a `GET /model/info` endpoint reporting which version is loaded, enabling blue/green deployments when a retrained model is promoted.

**Graceful degradation**, if the model file is missing or corrupted, the `/predict` and `/summarise` endpoints should return a structured error with a `503 Service Unavailable` rather than an unhandled exception. The current implementation raises an `HTTPException` at the load step; add a startup health check that validates artefact integrity before the server accepts traffic.

**CI/CD**,  on every merge to `main`, run a pipeline that: (1) trains the model on the full labelled dataset, (2) evaluates against the holdout set, (3) asserts minimum thresholds (e.g. macro F1 ≥ 0.75), and (4) builds and pushes a tagged Docker image only if all pipelines runs successfully.

**Retraining trigger** — implement a feedback endpoint (`POST /feedback`) where operators can submit corrected labels. When accumulated corrections exceed a configurable threshold (e.g. 50 new labelled entries), trigger an automated retraining job via a workflow scheduler like **Airflow**, or **GitHub Actions**

## 7. API Reference

`GET`, `/health` -  Checks that the pipeline is ready.
`POST`, `/pipeline/run` - Upload log_error file and run the pipeline.
`POST`, `/predict` - Classify one or more raw log entries.
`POST`, `/summarise` - Classify and summarise in one go.
`GET`, `/evaluate` - Return latest evaluation report.
`GET`, `/summaries` - Return saved summaries with optional filters, i.e (`?label=RC-03`, `?correct_only=true`) |

Full interactive api available at `http://127.0.0.1:8000/docs` (Swagger UI)