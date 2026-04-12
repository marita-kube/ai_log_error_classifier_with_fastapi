import re
import sys
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.sparse import hstack, csr_matrix

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import LabelEncoder, OrdinalEncoder

# Import ingestion pipeline module
from src.data_ingestion import load_dataset, get_label_map

# Define the constants features and disk folder to save the models
SEVERITY_ORDER   = [["Medium", "High", "Critical"]]
RANDOM_STATE     = 42
TEST_SIZE        = 0.20  
TFIDF_MAX_FEATS  = 300   
TFIDF_NGRAM      = (1, 2) 
ARTIFACT_DIR     = Path("artifacts")  


# ══════════════════════════════════════════════════════════════════════════════
# 1. TEXT CLEANING
# ════════════════════════════════════════════════════════════════════════════
# Tokens that carry no discriminative signal in system logs
_STOPWORDS = {
    "error", "failed", "failure", "detected", "encountered", "occurred",
    "an", "a", "the", "in", "on", "at", "to", "for", "of", "is", "was",
    "has", "have", "with", "from", "by", "not", "due", "during",
}

# Map common log abbreviations to full terms before vectorisation
_EXPANSIONS = {
    r"\bdb\b"      : "database",
    r"\bconn\b"    : "connection",
    r"\bauth\b"    : "authentication",
    r"\btimeout\b" : "timeout",
    r"\bapi\b"     : "api",
    r"\bsvc\b"     : "service",
    r"\bmem\b"     : "memory",
    r"\bcpu\b"     : "cpu",
    r"\bdisk\b"    : "disk",
    r"\bhttp\b"    : "http",
    r"\bssl\b"     : "ssl",
    r"\btls\b"     : "tls",
    r"\beof\b"     : "end of file",
    r"\bnull\b"    : "null",
    r"\bexc\b"     : "exception",
}

# Extra preprocessing to cleanup the log_message edge cases
def clean_text(text: str) -> str:
    """
    Parameters
        text : str  — raw log_message value
    Returns
        str: cleaned, normalised text
    """
    text = str(text).lower().strip()

    # Expand abbreviations before stripping punctuation
    for pattern, replacement in _EXPANSIONS.items():
        text = re.sub(pattern, replacement, text)

    # Remove hex addresses such as 0x... and UUIDs
    text = re.sub(r"0x[0-9a-f]+", " ", text)
    text = re.sub(r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b", " ", text)

    # Remove standalone numbers port numbers, error codes, timestamps embedded
    text = re.sub(r"\b\d+\b", " ", text)

    # Remove punctuation except underscores and hyphens 
    text = re.sub(r"[^\w\s\-]", " ", text)
    # split snake_case tokens
    text = re.sub(r"_", " ", text)    

    # Collapse whitespace
    text = re.sub(r"\s+", " ", text).strip()

    # Remove stopwords
    tokens = [t for t in text.split() if t not in _STOPWORDS and len(t) > 1]
    return " ".join(tokens)


def apply_text_cleaning(logs_df: pd.DataFrame) -> pd.DataFrame:
    """
    Parameters
        logs_df : pd.DataFrame — output load_dataset()[0] from the ingestion pipeline
    Returns
        pd.DataFrame — original df with an added `clean_message` column
    """
    df = logs_df.copy()
    df["clean_message"] = df["log_message"].apply(clean_text)
    _section("Cleaning text and add a new column clean_message")
    print(f" clean_message column added with({len(df)} rows)")
    print("\n  Visualize to compare original vs cleaned:")
    for _, row in df.head(2).iterrows():
        print(f"\n  [{row['log_id']}]")
        print(f"  Original : {row['log_message'][:110]}")
        print(f"  Cleaned  : {row['clean_message'][:110]}")
    return df


# Encode severity and service categorical features
def encode_metadata(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> tuple[csr_matrix, csr_matrix, OrdinalEncoder, dict]:
    """
    Parameters
        train_df, test_df : DataFrames produced by split_dataset()
    Returns
        X_meta_train : csr_matrix  — encoded metadata for train set
        X_meta_test  : csr_matrix  — encoded metadata for test set
        severity_enc : fitted OrdinalEncoder
        service_dummies_cols : dict mapping {'columns': list[str]}
    """
    # Severity (ordinal: Medium=0, High=1, Critical=2)
    sev_enc = OrdinalEncoder(
        categories=SEVERITY_ORDER,
        handle_unknown="use_encoded_value",
        unknown_value=-1,
    )
    sev_train = sev_enc.fit_transform(train_df[["severity"]])
    sev_test  = sev_enc.transform(test_df[["severity"]])

    # Service (one-hot encode, fit on train) ──────────────────────────────────────
    all_services = sorted(train_df["service"].unique().tolist())
    def _ohe_service(df: pd.DataFrame) -> np.ndarray:
        dummies = pd.get_dummies(df["service"])
        # Align to training columns, fill missing values with 0
        dummies = dummies.reindex(columns=all_services, fill_value=0)
        return dummies.values.astype(float)

    svc_train = _ohe_service(train_df)
    svc_test  = _ohe_service(test_df)

    X_meta_train = csr_matrix(np.hstack([sev_train, svc_train]))
    X_meta_test  = csr_matrix(np.hstack([sev_test,  svc_test]))

    _section("METADATA ENCODING")
    print(f"  Severity categories : {SEVERITY_ORDER[0]}")
    print(f"  Service categories  : {all_services}")
    print(f"  Metadata feature dim: {X_meta_train.shape[1]} "
          f"(1 severity + {len(all_services)} services)")

    return X_meta_train, X_meta_test, sev_enc, {"columns": all_services}

# TF-IDF vectoriser 
def build_tfidf(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    max_features: int = TFIDF_MAX_FEATS,
    ngram_range: tuple = TFIDF_NGRAM,
) -> tuple[csr_matrix, csr_matrix, TfidfVectorizer]:
    """
    Parameters
        train_df     : DataFrame with `clean_message` column
        test_df      : DataFrame with `clean_message` column
        max_features : int, vocabulary cap (default 300 for small corpus)
        ngram_range  : tuple, (min_n, max_n) for n-gram extraction
    Returns
        X_tfidf_train : csr_matrix
        X_tfidf_test  : csr_matrix
        vectorizer    : fitted TfidfVectorizer
    """
    vectorizer = TfidfVectorizer(
        max_features=max_features,
        ngram_range=ngram_range,
        sublinear_tf=True,       
        min_df=2,                
        max_df=0.95,
        strip_accents="unicode",
        analyzer="word",
    )

    X_tfidf_train = vectorizer.fit_transform(train_df["clean_message"])
    X_tfidf_test  = vectorizer.transform(test_df["clean_message"])

    _section("TF-IDF VECTORISATION")
    print(f"  Vocabulary size      : {len(vectorizer.vocabulary_):,} terms")
    print(f"  n-gram range         : {ngram_range}")
    print(f"  Train matrix shape   : {X_tfidf_train.shape}")
    print(f"  Test  matrix shape   : {X_tfidf_test.shape}")

    # Check top terms per class
    print("\n  Top 6 TF-IDF terms globally (by mean score across train):")
    mean_scores = np.asarray(X_tfidf_train.mean(axis=0)).flatten()
    top_idx = mean_scores.argsort()[-6:][::-1]
    terms = vectorizer.get_feature_names_out()
    print("  " + ", ".join(f'"{terms[i]}"' for i in top_idx))

    return X_tfidf_train, X_tfidf_test, vectorizer

# Label encoding
def encode_labels(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, LabelEncoder]:
    """
    Parameters
        train_df, test_df : DataFrames with `root_cause_label` column
    Returns
        y_train      : np.ndarray of int
        y_test       : np.ndarray of int
        label_enc    : fitted LabelEncoder
    """
    label_enc = LabelEncoder()
    y_train = label_enc.fit_transform(train_df["root_cause_label"])
    y_test  = label_enc.transform(test_df["root_cause_label"])

    _section("LABEL ENCODING")
    print(f"  Classes : {list(label_enc.classes_)}")
    print(f"  Mapping : { {cls: idx for idx, cls in enumerate(label_enc.classes_)} }")
    print(f"  y_train shape: {y_train.shape}  |  y_test shape: {y_test.shape}")

    return y_train, y_test, label_enc

# Stratified train, test split
def split_dataset(
    logs_df: pd.DataFrame,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Parameters
        logs_df      : full cleaned DataFrame from apply_text_cleaning()
        test_size    : fraction held out for evaluation, default 0.20 (20%)
        random_state : int seed for reproducibility
    Returns
    train_df, test_df : pd.DataFrames
    """
    splitter = StratifiedShuffleSplit(
        n_splits=1,
        test_size=test_size,
        random_state=random_state,
    )
    train_idx, test_idx = next(
        splitter.split(logs_df, logs_df["root_cause_label"])
    )
    train_df = logs_df.iloc[train_idx].reset_index(drop=True)
    test_df  = logs_df.iloc[test_idx].reset_index(drop=True)

    _section("TRAIN / TEST SPLIT")
    print(f"  Strategy   : Stratified shuffle (seed={random_state})")
    print(f"  Train rows : {len(train_df)}  ({1-test_size:.0%})")
    print(f"  Test  rows : {len(test_df)}   ({test_size:.0%})")
    print("\n  Class distribution of (train | test):")
    train_counts = train_df["root_cause_label"].value_counts().sort_index()
    test_counts  = test_df["root_cause_label"].value_counts().sort_index()
    for label in train_counts.index:
        print(f"    {label} :  train={train_counts[label]}  |  test={test_counts.get(label, 0)}")

    return train_df, test_df

# Merge feature matrix
def combine_features(
    X_tfidf_train: csr_matrix,
    X_tfidf_test: csr_matrix,
    X_meta_train: csr_matrix,
    X_meta_test: csr_matrix,
) -> tuple[csr_matrix, csr_matrix]:
    """
    Parameters
        X_tfidf_train / test : sparse matrices from build_tfidf()
        X_meta_train  / test : sparse matrices from encode_metadata()
    Returns
        X_train : Merged csr_matrix (TF-IDF + metadata)
        X_test  : Merged csr_matrix (TF-IDF + metadata)
    """
    X_train = hstack([X_tfidf_train, X_meta_train], format="csr")
    X_test  = hstack([X_tfidf_test,  X_meta_test],  format="csr")

    _section("MERGED FEATURE MATRIX")
    print(f"  TF-IDF dims : {X_tfidf_train.shape[1]}")
    print(f"  Metadata dims: {X_meta_train.shape[1]}")
    print(f"  Combined  X_train shape : {X_train.shape}")
    print(f"  Combined  X_test  shape : {X_test.shape}")

    return X_train, X_test


# Save models module
def save_artifacts(artifacts: dict, out_dir: Path = ARTIFACT_DIR) -> None:
    """
    Parameters
        artifacts : dict, from preprocess_pipeline()
        out_dir   : Path,  write into or create and write into destination folder
    """
    out_dir.mkdir(parents=True, exist_ok=True)

    joblib.dump(
        {"train_df": artifacts["train_df"],
         "test_df" : artifacts["test_df"],
         "full_df" : artifacts["full_df"],
         "label_map":artifacts["label_map"], },
        out_dir / "preprocessed_data.pkl",
    )
    joblib.dump(
        {"X_train": artifacts["X_train"],
         "X_test" : artifacts["X_test"],
         "y_train": artifacts["y_train"],
         "y_test" : artifacts["y_test"]},
        out_dir / "feature_matrices.pkl",
    )
    joblib.dump(artifacts["vectorizer"],     out_dir / "vectorizer.pkl")
    joblib.dump(artifacts["label_encoder"],  out_dir / "label_encoder.pkl")
    joblib.dump(artifacts["severity_enc"],   out_dir / "severity_encoder.pkl")
    joblib.dump(artifacts["service_cols"],   out_dir / "service_columns.pkl")

    _section("ARTEFACTS SAVED")
    for f in sorted(out_dir.iterdir()):
        size_kb = f.stat().st_size / 1024
        print(f"  {f.name:<35} {size_kb:>6.1f} KB")

# Reload artifacts to be used downstream
def load_artifacts(out_dir: Path = ARTIFACT_DIR) -> dict:
    """
    Returns
    dict with keys:
        train_df, test_df, full_df,
        X_train, X_test, y_train, y_test,
        vectorizer, label_encoder, severity_enc, service_cols
    """
    data     = joblib.load(out_dir / "preprocessed_data.pkl")
    features = joblib.load(out_dir / "feature_matrices.pkl")

    artifacts = {
        **data,
        **features,
        "vectorizer"   : joblib.load(out_dir / "vectorizer.pkl"),
        "label_encoder": joblib.load(out_dir / "label_encoder.pkl"),
        "severity_enc" : joblib.load(out_dir / "severity_encoder.pkl"),
        "service_cols" : joblib.load(out_dir / "service_columns.pkl"),
    }
    print(f"\n Models loaded from '{out_dir}/'")
    return artifacts

# Full orchestration pipeline
def preprocess_pipeline(
    filepath: str,
    test_size: float = TEST_SIZE,
    max_tfidf_features: int = TFIDF_MAX_FEATS,
    ngram_range: tuple = TFIDF_NGRAM,
    save: bool = True,
) -> dict:
    """
    Parameters
        filepath           : str, path to the Excel workbook
        test_size          : float, fraction for test split (default 0.20)
        max_tfidf_features : int,  TF-IDF vocabulary cap
        ngram_range        : tuple, TF-IDF n-gram range
        save               : bool, save models if True
    Returns
        dict with all artefacts (DataFrames, matrices, encoders)
    """
    print(f"\n{'='*60}")
    print(" PREPROCESSING PIPELINE")
    print(f"{'='*60}")

    # Load the dataset
    logs_df, labels_df = load_dataset(filepath)
    label_map = get_label_map(labels_df)

    # Clean text
    full_df = apply_text_cleaning(logs_df)

    # Split (before fitting any encoder to avoid leakage)
    train_df, test_df = split_dataset(full_df, test_size=test_size)

    # Build TF-IDF
    X_tfidf_train, X_tfidf_test, vectorizer = build_tfidf(
        train_df, test_df,
        max_features=max_tfidf_features,
        ngram_range=ngram_range,
    )

    # Metadata encoding
    X_meta_train, X_meta_test, severity_enc, service_cols = encode_metadata(
        train_df, test_df
    )

    # Merge the matrix
    X_train, X_test = combine_features(
        X_tfidf_train, X_tfidf_test,
        X_meta_train,  X_meta_test,
    )

    # Label encoding
    y_train, y_test, label_encoder = encode_labels(train_df, test_df)

    artifacts = {
        "full_df"      : full_df,
        "train_df"     : train_df,
        "test_df"      : test_df,
        "X_train"      : X_train,
        "X_test"       : X_test,
        "y_train"      : y_train,
        "y_test"       : y_test,
        "vectorizer"   : vectorizer,
        "label_encoder": label_encoder,
        "severity_enc" : severity_enc,
        "service_cols" : service_cols,
        "label_map"    : label_map,
    }

    # Save the modles
    if save:
        save_artifacts(artifacts)

    print(f"\n{'='*60}")
    print("  Ensure the pipeline has expected outputs")
    print(f"{'='*60}\n")

    return artifacts


# Partition the outputs for easy readerbility
def _section(title: str) -> None:
    print(f"\n{'─'*60}")
    print(f"  {title}")
    print(f"{'─'*60}")


if __name__ == "__main__":
    filepath = sys.argv[1] if len(sys.argv) > 1 else "data/logs_dataset.xlsx"
    artifacts = preprocess_pipeline(filepath, save=True)

    # Ensure we have the expected outputs
    le = artifacts["label_encoder"]
    print(f"  Classes  : {list(le.classes_)}")
    print(f"  X_train  : {artifacts['X_train'].shape}")
    print(f"  X_test   : {artifacts['X_test'].shape}")
    print(f"  y_train  : {artifacts['y_train'].shape}")
    print(f"  y_test   : {artifacts['y_test'].shape}")
    print(artifacts.keys())