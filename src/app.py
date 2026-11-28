from pathlib import Path
import pandas as pd
import streamlit as st
import seaborn as sns
import matplotlib.pyplot as plt
import os

st.set_page_config(page_title="Student Dropout & Academic Success", layout="wide")
os.makedirs("figures", exist_ok=True)  # Ensure figures directory exists
sns.set_theme(style="whitegrid", context="notebook")

DATA_PATH = Path("data/student_dropout.csv")
TARGET_COL = "Target"
EVAL_COL = "Curricular units 1st sem (evaluations)"
OUTLIER_COLS = [
    "Age at enrollment",
    "Admission grade",
    "Curricular units 1st sem (grade)",
    "Curricular units 2nd sem (grade)",
]
NUMERIC_COLS = [
    "Age at enrollment",
    "Admission grade",
    "Curricular units 1st sem (approved)",
    "Curricular units 1st sem (grade)",
    "Curricular units 2nd sem (approved)",
    "Curricular units 2nd sem (grade)",
]
OUTCOME_ORDER = ["Graduate", "Enrolled", "Dropout"]
PALETTE = {"Graduate": "#2a9d8f", "Enrolled": "#e9c46a", "Dropout": "#e76f51"}


@st.cache_data
def load_data(path: Path) -> pd.DataFrame:
    """Load the student dropout dataset from CSV."""
    return pd.read_csv(path)


def compute_iqr_outlier_table(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Compute an IQR-based outlier summary table without modifying df."""
    rows = []
    total_rows = len(df)

    for col in columns:
        series = pd.to_numeric(df[col], errors="coerce")
        q1 = series.quantile(0.25)
        q3 = series.quantile(0.75)
        iqr = q3 - q1
        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr

        outlier_mask = (series < lower_bound) | (series > upper_bound)
        outlier_count = int(outlier_mask.sum())
        outlier_pct = (outlier_count / total_rows * 100) if total_rows > 0 else 0.0

        rows.append(
            {
                "Feature": col,
                "Q1": round(float(q1), 2),
                "Q3": round(float(q3), 2),
                "IQR": round(float(iqr), 2),
                "Lower Bound": round(float(lower_bound), 2),
                "Upper Bound": round(float(upper_bound), 2),
                "Outlier Count": outlier_count,
                "Outlier %": round(outlier_pct, 2),
            }
        )

    return pd.DataFrame(rows)


def main() -> None:
    st.title("Predicting Student Dropout and Academic Success")
    df = load_data(DATA_PATH)

    tab1, tab2 = st.tabs(
        [
            "Tab 1: Dataset Overview and Cleaning",
            "Tab 2: Exploratory Data Analysis",
        ]
    )

    # Dataset-level metrics
    with tab1:
        st.header("Dataset Overview and Data Quality")

        n_rows, n_cols = df.shape[0]
        missing_values = int(df.isna().sum().sum())
        duplicate_values = int(df.duplicated().sum())

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Rows", f"{n_rows:,}")
        col2.metric("Features", f"{n_cols - 1:,}")
        col3.metric("Missing Values", f"{missing_values:,}")
        col4.metric("Duplicates", f"{duplicate_rows:,}")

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
        outlier_df = compute_iqr_outlier_table(df, OUTLIER_COLS)
        st.dataframe(outlier_df, use_container_width=True, hide_index=True)
        
    with tab2:
        st.header("Exploratory Data Analysis (EDA)")
        
        st.subhead("1. Descriptive Statistics")
        desc_df = df[NUMERIC_COLS].describe().T.round(2)
        st.dataframe(desc_df, use_container_width=True)
        st.caption(
            "Table 1: Summary statistics (count, mean, standard deviation, min, max, and quartiles) "
            "for key demographic, admission, and semester performance variables."
        )  
        st.subheader("2. Feature Summary by Student Outcome")
        grouped_df = (
            df.goupedby("Target")[NUMERIC_COLS]
            .agg(["mean", "median", "std"])
            .reindex(OUTCOME_ORDER)
            .round(2)
        )
        grouped_display = grouped_df.copy()
        grouped_display.columns = [f"{col} ({stat})" for col, stat in grouped_display.columns]
        st.dataframe(grouped_display, use_container_width=True)
        st.caption(
            "Table 2: Mean, median, and standard deviation of numeric features segmented by student outcome."
        )
        
        st.divider()
        
        # 3. Target Class Distribution Bar Chart
        st.subheader("3. Target Class Distribution")
        fig_dist, ax_dist = plt.subplots(figsize=(8, 4.8))
        sns.countplot(
            data=df,
            x="Target",
            order=OUTCOME_ORDER,
            hue="Target",
            palette=PALETTE,
            legend=False,
            ax=ax_dist,
        )

        total = len(df)
        for patch in ax_dist.patches:
            count = int(patch.get_height())
            pct = 100 * count / total
            ax_dist.annotate(
                f"{count:,}\n({pct:.1f}%)",
                (patch.get_x() + patch.get_width() / 2, patch.get_height()),
                ha="center",
                va="bottom",
                fontsize=10,
                fontweight="bold",
                xytext=(0, 4),
                textcoords="offset points",
            )

        ax_dist.set_title("Distribution of Student Academic Outcomes", fontsize=13, fontweight="bold", pad=12)
        ax_dist.set_xlabel("Academic Outcome (Target)", fontsize=11)
        ax_dist.set_ylabel("Number of Students", fontsize=11)
        ax_dist.set_ylim(0, ax_dist.get_ylim()[1] * 1.15)
        sns.despine(ax=ax_dist)
        fig_dist.tight_layout()

        dist_path = "figures/target_class_distribution.png"
        fig_dist.savefig(dist_path, dpi=300, bbox_inches="tight")
        st.pyplot(fig_dist)
        plt.close(fig_dist)

        st.caption(
            "Figure 1: Counts and percentages of students across Graduate, Enrolled, and Dropout outcomes. "
            "Saved to `figures/target_class_distribution.png`."
        )
        st.markdown(
            "**Interpretation:** Noticeable class imbalance—fewer `Enrolled` students compared to `Graduate` "
            "and `Dropout`—should inform stratified train-test splitting and metric selection (such as macro-F1) "
            "during modeling."
        )

        st.divider()

        # 4. Side-by-Side Boxplots: 1st vs 2nd Semester Grades Across Outcomes
        st.subheader("4. 1st vs. 2nd Semester Grades Across Outcomes")
        fig_box, axes = plt.subplots(1, 2, figsize=(13, 5.5), sharey=True)

        grade_cols = [
            ("Curricular units 1st sem (grade)", "1st Semester Grade"),
            ("Curricular units 2nd sem (grade)", "2nd Semester Grade"),
        ]

        for ax, (col_name, panel_title) in zip(axes, grade_cols):
            sns.boxplot(
                data=df,
                x="Target",
                y=col_name,
                order=OUTCOME_ORDER,
                hue="Target",
                palette=PALETTE,
                legend=False,
                width=0.55,
                fliersize=3,
                ax=ax,
            )
            ax.set_title(panel_title, fontsize=12, fontweight="bold", pad=10)
            ax.set_xlabel("Academic Outcome (Target)", fontsize=11)
            sns.despine(ax=ax)

        axes[0].set_ylabel("Grade (0–20 Scale)", fontsize=11)
        axes[1].set_ylabel("")
        fig_box.suptitle(
            "Comparison of 1st and 2nd Semester Grades by Student Outcome",
            fontsize=14,
            fontweight="bold",
            y=1.02,
        )
        fig_box.tight_layout()

        box_path = "figures/semester_grades_boxplots.png"
        fig_box.savefig(box_path, dpi=300, bbox_inches="tight")
        st.pyplot(fig_box)
        plt.close(fig_box)

        st.caption(
            "Figure 2: Side-by-side boxplots comparing 1st and 2nd semester grade distributions across "
            "Graduate, Enrolled, and Dropout students on a shared vertical scale. "
            "Saved to `figures/semester_grades_boxplots.png`."
        )
        st.markdown(
            "**Interpretation:** Graduates consistently exhibit higher median grades and tighter upper-quartile "
            "performance across both semesters. In contrast, Dropout students display lower medians, wider spread, "
            "and a pronounced concentration near zero—especially in the 2nd semester—indicating early academic "
            "disengagement or missed evaluations as a strong early-warning signal."
        )

if __name__ == "__main__":
    main()
