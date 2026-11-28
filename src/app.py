from pathlib import Path
import pandas as pd
import streamlit as st

DATA_PATH = Path("data/student_dropout.csv")
TARGET_COL = "Target"
EVAL_COL = "Curricular units 1st sem (evaluations)"
OUTLIER_COLS = [
    "Age at enrollment",
    "Admission grade",
    "Curricular units 1st sem (grade)",
    "Curricular units 2nd sem (grade)",
]


@st.cache_data
def load_data(path: Path) -> pd.DataFrame:
    """Load the student dropout dataset from CSV."""
    return pd.read_csv(path)


def compute_iqr_summary(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Compute an IQR-based outlier summary table without modifying df."""
    rows = []
    n_rows = len(df)

    for col in columns:
        series = df[col].dropna()
        q1 = series.quantile(0.25)
        q3 = series.quantile(0.75)
        iqr = q3 - q1
        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr

        below_count = int((series < lower_bound).sum())
        above_count = int((series > upper_bound).sum())
        total_outliers = below_count + above_count
        outlier_pct = (total_outliers / n_rows * 100) if n_rows > 0 else 0.0

        rows.append(
            {
                "Feature": col,
                "Q1": round(float(q1), 2),
                "Q3": round(float(q3), 2),
                "IQR": round(float(iqr), 2),
                "Lower Bound": round(float(lower_bound), 2),
                "Upper Bound": round(float(upper_bound), 2),
                "Outliers (< Lower)": below_count,
                "Outliers (> Upper)": above_count,
                "Total Outliers": total_outliers,
                "Outlier %": round(outlier_pct, 2),
            }
        )

    return pd.DataFrame(rows)


def main() -> None:
    st.set_page_config(page_title="Student Dropout EDA", layout="wide")
    st.title("Student Dropout & Academic Success — Data Overview")

    if not DATA_PATH.exists():
        st.error(f"Dataset not found at `{DATA_PATH}`.")
        st.stop()

    df = load_data(DATA_PATH)

    # Dataset-level metrics
    n_rows = df.shape[0]
    n_features = df.shape[1] - 1 if TARGET_COL in df.columns else df.shape[1]
    n_missing = int(df.isna().sum().sum())
    n_duplicates = int(df.duplicated().sum())

    st.subheader("Dataset Health Summary")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Rows", f"{n_rows:,}")
    col2.metric("Features", f"{n_features:,}")
    col3.metric("Missing Values", f"{n_missing:,}")
    col4.metric("Duplicate Rows", f"{n_duplicates:,}")

    # Zero-evaluation count
    st.subheader("1st Semester Evaluation Check")
    zero_eval_count = int((df[EVAL_COL] == 0).sum())
    zero_eval_pct = (zero_eval_count / n_rows * 100) if n_rows > 0 else 0.0
    st.metric(
        label=f"Students with 0 in `{EVAL_COL}`",
        value=f"{zero_eval_count:,}",
        delta=f"{zero_eval_pct:.2f}% of dataset",
        delta_color="off",
    )

    # IQR outlier summary (non-destructive)
    st.subheader("IQR Outlier Summary (All Rows Retained)")
    iqr_summary_df = compute_iqr_summary(df, OUTLIER_COLS)
    st.dataframe(iqr_summary_df, use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()