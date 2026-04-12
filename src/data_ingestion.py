import pandas as pd
from pathlib import Path

# Expected COLUMNS
LOG_DATASET_COLS = [
    "log_id",
    "timestamp",
    "service",
    "severity",
    "log_message",
    "root_cause_label",
]

ROOT_CAUSE_COLS = [
    "id",
    "label",
    "description",
    "example_keywords",
    "severity",
    "typical_resolution",
]

# Load the dataset from the Excel Workbook
def load_dataset(filepath: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Parameters
    filepath : str
        Path to the .xlsx file.

    Returns
    logs_df : pd.DataFrame
        Cleaned log_dataset sheet (120 rows × 6 cols).
    labels_df : pd.DataFrame
        Cleaned root_cause_labels sheet (8 rows × 6 cols).
    """
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at: {path.resolve()}")
    if path.suffix.lower() not in {".xlsx", ".xls"}:
        raise ValueError(f"Expected an Excel file (.xlsx/.xls), got: {path.suffix}")
    print(f"  Loading dataset from: {path.name}")

    # log_dataset
    logs_df = pd.read_excel(filepath, sheet_name="log_dataset")
    logs_df = _clean_logs(logs_df)
    _validate_columns(logs_df, LOG_DATASET_COLS, sheet_name="log_dataset")

    # root_cause_labels 
    labels_df = pd.read_excel(filepath, sheet_name="root_cause_labels")
    labels_df = _clean_labels(labels_df)
    _validate_columns(labels_df, ROOT_CAUSE_COLS, sheet_name="root_cause_labels")

    return logs_df, labels_df

# Clean and normalise the log_dataset worksheet
def _clean_logs(df: pd.DataFrame) -> pd.DataFrame:
    """Normalise column names, parse timestamps, strip whitespace."""
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df["log_message"] = df["log_message"].astype(str).str.strip()
    df["root_cause_label"] = df["root_cause_label"].astype(str).str.strip().str.upper()
    df["severity"] = df["severity"].astype(str).str.strip().str.capitalize()
    df["service"] = df["service"].astype(str).str.strip()
    return df.reset_index(drop=True)

# Clean and normalise the root_cause_labels worksheet
def _clean_labels(df: pd.DataFrame) -> pd.DataFrame:
    """Normalise column names and strip whitespace."""
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
    for col in df.select_dtypes(include="object").columns:
        df[col] = df[col].astype(str).str.strip()
    df["id"] = df["id"].str.upper()
    return df.reset_index(drop=True)


def _validate_columns(df: pd.DataFrame, expected: list[str], sheet_name: str) -> None:
    """Raise an error if any expected column is missing."""
    missing = [c for c in expected if c not in df.columns]
    if missing:
        raise ValueError(
            f"Sheet '{sheet_name}' is missing columns: {missing}\n"
            f"Found columns: {list(df.columns)}"
        )


# View a summary of the created dataframes
def explore_dataset(logs_df: pd.DataFrame, labels_df: pd.DataFrame) -> None:
    """
    Parameters
    logs_df    : output of load_dataset()[0]
    labels_df  : output of load_dataset()[1]
    """
    _section("log_dataset")
    print(f"  Rows      : {len(logs_df):,}")
    print(f"  Columns   : {list(logs_df.columns)}")
    print(f"  Date range: {logs_df['timestamp'].min()} - {logs_df['timestamp'].max()}")
    print(f"  Nulls     : {logs_df.isnull().sum().to_dict()}")

    print("\n  # Severity distribution summary")
    print(logs_df["severity"].value_counts().to_string())

    print("\n  # Root cause label distribution summary")
    print(logs_df["root_cause_label"].value_counts().to_string())

    print("\n  # Services in dataset summary")
    print(logs_df["service"].value_counts().to_string())

    print("\n  # Sample log entries (first 3) ───────────────────")
    for _, row in logs_df.head(3).iterrows():
        print(f"\n  [{row['log_id']}] {row['severity']} | {row['service']}")
        print(f"Label   : {row['root_cause_label']}")
        print(f"Message : {row['log_message'][:120]}...")

    _section("root_cause_labels")
    print(f"  Rows    : {len(labels_df)}")
    print(f"  Columns : {list(labels_df.columns)}")
    print()
    for _, row in labels_df.iterrows():
        print(f"  {row['id']} | {row['label']}")
        print(f"       Severity   : {row['severity']}")
        print(f"       Keywords   : {row['example_keywords'][:80]}")
        print(f"       Resolution : {row['typical_resolution'][:80]}")
        print()

    _section("Ensure all expected columns are set as required.")
    log_labels  = set(logs_df["root_cause_label"].unique())
    ref_labels  = set(labels_df["id"].unique())
    unmatched   = log_labels - ref_labels
    if unmatched:
        print(f"Labels in logs not found in reference sheet: {unmatched}")
    else:
        print(f"All {len(log_labels)} root-cause labels in logs match the reference sheet.")
    print()

# Partition printouts for easy readbility
def _section(title: str) -> None:
    print(f"\n{'─'*60}")
    print(f"  {title}")
    print(f"{'─'*60}")


# Create a lookup dict to be used later in the pipeline
def get_label_map(labels_df: pd.DataFrame) -> dict[str, dict]:
    return {
        row["id"]: {
            "label"      : row["label"],
            "description": row["description"],
            "keywords"   : row["example_keywords"],
            "resolution" : row["typical_resolution"],
            "severity"   : row["severity"],
        }
        for _, row in labels_df.iterrows()
    }


# run file
if __name__ == "__main__":
    import sys

    # Accept filepath as CLI arg or fall back to a default name
    filepath = sys.argv[1] if len(sys.argv) > 1 else "data/logs_dataset.xlsx"

    logs_df, labels_df = load_dataset(filepath)
    explore_dataset(logs_df, labels_df)

    # Confirm the label map works
    label_map = get_label_map(labels_df)
    print(f"  Label map built — {len(label_map)} entries.")
    print(f"  Example: RC-01 - {label_map.get('RC-01', {}).get('label', 'N/A')}")