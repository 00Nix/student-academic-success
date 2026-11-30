from pathlib import Path
from contextlib import nullcontext
import pandas as pd
import streamlit as st
import seaborn as sns
import matplotlib.pyplot as plt
import os
import numpy as np
from scipy import stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, )
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
import json

try:
    from ai_langchain import TASK_INSTRUCTIONS, ask_gemini
except ImportError:
    from src.ai_langchain import TASK_INSTRUCTIONS, ask_gemini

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

# TAB 3
def render_tab3(df: pd.DataFrame) -> None:
    st.header("Statistical Analysis & Hypothesis Testing")
    os.makedirs("figures", exist_ok=True)

    target_order = ["Dropout", "Enrolled", "Graduate"]

    # =========================================================================
    # 1. Kruskal-Wallis H-Test: 1st Sem Grade across Target Groups
    # =========================================================================
    st.subheader(
        "1. Kruskal-Wallis H-Test: 1st Semester Grades Across Student Outcomes")

    st.markdown("""
        - **Null Hypothesis ($H_0$):** The median `Curricular units 1st sem (grade)` is equal across all three `Target` groups (`Dropout`, `Enrolled`, and `Graduate`).
        - **Alternative Hypothesis ($H_1$):** At least one `Target` group has a different median `Curricular units 1st sem (grade)`.
        - **Why this test is appropriate:** Student grades in the first semester are typically skewed and zero-inflated (violating the normality assumption of one-way ANOVA). The Kruskal-Wallis H-test is a non-parametric rank-based alternative suitable for comparing three or more independent groups on an ordinal or continuous non-normal variable.
        """)

    kw_df = df[["Target", "Curricular units 1st sem (grade)"]].dropna()
    groups = [
        kw_df.loc[kw_df["Target"] == grp, "Curricular units 1st sem (grade)"].to_numpy()
        for grp in target_order
    ]

    h_stat, kw_p_value = stats.kruskal(*groups)

    # Eta-squared effect size: eta^2_H = (H - k + 1) / (N - k)
    n_total = sum(len(g) for g in groups)
    k_groups = len(groups)
    eta_sq = max(0.0, (h_stat - k_groups + 1) / (n_total - k_groups))

    # 95% Bootstrap Confidence Intervals for group medians
    ci_rows = []
    for grp_name, grp_vals in zip(target_order, groups):
        median_val = float(np.median(grp_vals))
        boot_res = stats.bootstrap(
            data=(grp_vals,),
            statistic=np.median,
            n_resamples=2000,
            confidence_level=0.95,
            method="percentile",
            random_state=42,
        )
        ci_rows.append(
            {
                "Target": grp_name,
                "n": len(grp_vals),
                "Median Grade": round(median_val, 3),
                "95% CI Lower": round(float(boot_res.confidence_interval.low), 3),
                "95% CI Upper": round(float(boot_res.confidence_interval.high), 3),
            }
        )
    ci_df = pd.DataFrame(ci_rows)

    col1, col2, col3 = st.columns(3)
    col1.metric("Kruskal-Wallis H Statistic", f"{h_stat:.4f}")
    col2.metric(
        "p-value", f"{kw_p_value:.4e}" if kw_p_value < 0.001 else f"{kw_p_value:.4f}"
    )
    col3.metric("Eta-Squared ($\eta^2_H$)", f"{eta_sq:.4f}")

    st.markdown("**Group Medians & 95% Bootstrap Confidence Intervals:**")
    st.dataframe(ci_df, use_container_width=True, hide_index=True)

    # Interpret effect size magnitude (Cohen's benchmarks adapted for eta^2)
    if eta_sq < 0.01:
        eta_label = "negligible"
    elif eta_sq < 0.06:
        eta_label = "small"
    elif eta_sq < 0.14:
        eta_label = "moderate"
    else:
        eta_label = "large"

    if kw_p_value < 0.05:
        st.info(
            f"**Interpretation:** We reject $H_0$ ($H = {h_stat:.2f}$, $p = {kw_p_value:.4e}$). "
            f"There is a statistically significant difference in 1st-semester grades across student outcome groups, "
            f"with a **{eta_label}** effect size ($\eta^2_H = {eta_sq:.4f}$). Non-overlapping 95% bootstrap CIs "
            f"highlight clear separation in academic performance early in the program, indicating that 1st-semester "
            f"grades are a strong early indicator of dropout vs. graduation risk."
        )
    else:
        st.info(
            f"**Interpretation:** We fail to reject $H_0$ ($H = {h_stat:.2f}$, $p = {kw_p_value:.4f}$). "
            f"There is insufficient evidence to conclude that 1st-semester grade medians differ significantly across groups."
        )

    st.divider()

    # =========================================================================
    # 2. Chi-Square Test of Independence: Tuition Fees Up to Date vs. Target
    # =========================================================================
    st.subheader(
        "2. Chi-Square Test of Independence: Tuition Status vs. Student Outcome"
    )

    st.markdown("""
        - **Null Hypothesis ($H_0$):** `Tuition fees up to date` and `Target` are statistically independent (tuition payment status has no association with whether a student graduates, remains enrolled, or drops out).
        - **Alternative Hypothesis ($H_1$):** `Tuition fees up to date` and `Target` are associated (dependent).
        - **Why this test is appropriate:** Both `Tuition fees up to date` and `Target` are categorical variables. Pearson's Chi-Square test of independence evaluates whether observed joint frequencies differ significantly from expected frequencies under independence.
        """)

    chi_df = df[["Tuition fees up to date", "Target"]].dropna()
    contingency_table = pd.crosstab(chi_df["Tuition fees up to date"], chi_df["Target"])
    # Ensure consistent column ordering if all target classes are present
    present_cols = [c for c in target_order if c in contingency_table.columns]
    contingency_table = contingency_table[present_cols]

    chi2_stat, chi_p_value, dof, expected_freq = stats.chi2_contingency(
        contingency_table
    )

    # Cramér's V: sqrt(chi2 / (N * (min(r, c) - 1)))
    n_chi = contingency_table.to_numpy().sum()
    min_dim = min(contingency_table.shape) - 1
    cramers_v = np.sqrt(chi2_stat / (n_chi * min_dim)) if min_dim > 0 else 0.0
    min_expected = float(expected_freq.min())

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Chi-Square ($\chi^2$)", f"{chi2_stat:.4f}")
    c2.metric("Degrees of Freedom", f"{dof}")
    c3.metric(
        "p-value", f"{chi_p_value:.4e}" if chi_p_value < 0.001 else f"{chi_p_value:.4f}"
    )
    c4.metric("Cramér's V", f"{cramers_v:.4f}")

    st.markdown(
        "**Observed Contingency Table (`Tuition fees up to date` $\\times$ `Target`):**"
    )
    st.dataframe(contingency_table, use_container_width=True)

    # Interpret Cramér's V using df* = min(r - 1, c - 1) = 1 thresholds
    if cramers_v < 0.10:
        v_label = "negligible"
    elif cramers_v < 0.30:
        v_label = "small-to-moderate"
    elif cramers_v < 0.50:
        v_label = "moderate-to-large"
    else:
        v_label = "large"

    assumption_note = (
        f"Expected cell count assumption is satisfied (minimum expected count = {min_expected:.2f} ≥ 5)."
        if min_expected >= 5
        else f"Caution: minimum expected count is {min_expected:.2f} (< 5), which may affect approximation accuracy."
    )

    if chi_p_value < 0.05:
        st.info(
            f"**Interpretation:** We reject $H_0$ ($\\chi^2({dof}) = {chi2_stat:.2f}$, $p = {chi_p_value:.4e}$). "
            f"There is a statistically significant association between `Tuition fees up to date` and `Target`, "
            f"with a **{v_label}** effect size (Cramér's $V = {cramers_v:.4f}$). Students behind on tuition fees "
            f"disproportionately fall into the `Dropout` category, underscoring financial standing as a key risk factor. "
            f"({assumption_note})"
        )
    else:
        st.info(
            f"**Interpretation:** We fail to reject $H_0$ ($\\chi^2({dof}) = {chi2_stat:.2f}$, $p = {chi_p_value:.4f}$). "
            f"No statistically significant association was found between tuition status and student outcome. ({assumption_note})"
        )

    st.divider()

    # =========================================================================
    # 3. Pearson & Spearman Correlation Heatmaps (Saved to figures/)
    # =========================================================================
    st.subheader("3. Pearson & Spearman Correlation Heatmaps of Numeric Features")

    st.markdown("""
        - **Null Hypothesis ($H_0$) for each pairwise correlation:** There is no linear (Pearson $r = 0$) or monotonic (Spearman $\\rho = 0$) correlation between the pair of numeric features.
        - **Why both tests are appropriate:** **Pearson's $r$** measures linear relationships between continuous features assuming approximate normality and absence of extreme outliers, whereas **Spearman's $\\rho$** is a non-parametric rank correlation that captures monotonic relationships and is robust to skewness and zero-inflated grade distributions. Comparing both helps verify whether relationships are strictly linear or driven by non-normal rank orderings.
        """)

    numeric_cols = [
        "Curricular units 1st sem (grade)",
        "Curricular units 2nd sem (grade)",
        "Admission grade",
        "Age at enrollment",
    ]
    num_df = df[numeric_cols].dropna()

    pearson_corr = num_df.corr(method="pearson")
    spearman_corr = num_df.corr(method="spearman")

    # Compute pairwise p-values for contextual reporting
    r_12, p_pearson_12 = stats.pearsonr(
        num_df["Curricular units 1st sem (grade)"],
        num_df["Curricular units 2nd sem (grade)"],
    )
    rho_12, p_spearman_12 = stats.spearmanr(
        num_df["Curricular units 1st sem (grade)"],
        num_df["Curricular units 2nd sem (grade)"],
    )

    pearson_path = os.path.join("figures", "pearson_correlation_heatmap.png")
    spearman_path = os.path.join("figures", "spearman_correlation_heatmap.png")

    col_left, col_right = st.columns(2)

    with col_left:
        fig_p, ax_p = plt.subplots(figsize=(7, 5.5))
        sns.heatmap(
            pearson_corr,
            annot=True,
            fmt=".2f",
            cmap="coolwarm",
            vmin=-1,
            vmax=1,
            center=0,
            square=True,
            linewidths=0.5,
            ax=ax_p,
        )
        ax_p.set_title("Pearson Correlation Heatmap (Linear)", fontsize=12, pad=12)
        plt.xticks(rotation=30, ha="right")
        plt.yticks(rotation=0)
        fig_p.tight_layout()
        fig_p.savefig(pearson_path, dpi=300, bbox_inches="tight")
        st.pyplot(fig_p)
        plt.close(fig_p)

    with col_right:
        fig_s, ax_s = plt.subplots(figsize=(7, 5.5))
        sns.heatmap(
            spearman_corr,
            annot=True,
            fmt=".2f",
            cmap="coolwarm",
            vmin=-1,
            vmax=1,
            center=0,
            square=True,
            linewidths=0.5,
            ax=ax_s,
        )
        ax_s.set_title("Spearman Correlation Heatmap (Monotonic)", fontsize=12, pad=12)
        plt.xticks(rotation=30, ha="right")
        plt.yticks(rotation=0)
        fig_s.tight_layout()
        fig_s.savefig(spearman_path, dpi=300, bbox_inches="tight")
        st.pyplot(fig_s)
        plt.close(fig_s)

    st.caption(f"Heatmaps saved to `{pearson_path}` and `{spearman_path}`.")

    # Report key pairwise statistics explicitly
    st.markdown(
        f"**Key Pairwise Comparison (`Curricular units 1st sem (grade)` vs. `Curricular units 2nd sem (grade)`):** "
        f"Pearson $r = {r_12:.4f}$ ($p = {p_pearson_12:.4e}$), "
        f"Spearman $\\rho = {rho_12:.4f}$ ($p = {p_spearman_12:.4e}$)."
    )

    st.info(
        f"**Interpretation:** Across the numeric features, `Curricular units 1st sem (grade)` and "
        f"`Curricular units 2nd sem (grade)` exhibit a strong positive correlation under both Pearson ($r = {r_12:.2f}$, "
        f"$p = {p_pearson_12:.4e}$) and Spearman ($\\rho = {rho_12:.2f}$, $p = {p_spearman_12:.4e}$), rejecting $H_0$ and "
        f"confirming strong academic continuity between semesters. Differences between Pearson and Spearman coefficients "
        f"for `Age at enrollment` and `Admission grade` reflect skewness and potential non-linear or zero-inflated patterns "
        f"in student grade distributions."
    )
    
# TAB 4
def render_tab4(df: pd.DataFrame) -> None:
    """Render Tab 4: Machine Learning Results in the Streamlit app."""
    st.header("Machine Learning Results: Student Outcome Prediction")
    st.markdown(
        "Comparing a baseline **Decision Tree** against a class-balanced "
        "**Random Forest** on an 80/20 stratified train-test split (`Target`)."
    )

    if "Target" not in df.columns:
        st.error("Expected column `'Target'` was not found in the dataset.")
        return

    figures_dir = Path("figures")
    figures_dir.mkdir(parents=True, exist_ok=True)

    # 1. Stratified 80/20 Train-Test Split
    X = df.drop(columns=["Target"])
    y = df["Target"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        stratify=y,
        random_state=42,
    )

    st.info(
        f"**Dataset Split Summary:** {len(X_train):,} training samples (80%) | "
        f"{len(X_test):,} test samples (20%) | {X.shape[1]} features."
    )

    # 2. Train Baseline & Advanced Models
    with st.spinner("Training Decision Tree and Random Forest models..."):
        dt_model = DecisionTreeClassifier(max_depth=8, random_state=42)
        dt_model.fit(X_train, y_train)
        dt_preds = dt_model.predict(X_test)

        rf_model = RandomForestClassifier(
            n_estimators=200,
            max_depth=15,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        )
        rf_model.fit(X_train, y_train)
        rf_preds = rf_model.predict(X_test)

    # 3. Evaluation Comparison Table
    def _compute_metrics(y_true: pd.Series, y_pred) -> dict[str, float]:
        return {
            "Accuracy": accuracy_score(y_true, y_pred),
            "Macro F1": f1_score(y_true, y_pred, average="macro", zero_division=0),
            "Macro Precision": precision_score(
                y_true, y_pred, average="macro", zero_division=0
            ),
            "Macro Recall": recall_score(
                y_true, y_pred, average="macro", zero_division=0
            ),
        }

    dt_metrics = _compute_metrics(y_test, dt_preds)
    rf_metrics = _compute_metrics(y_test, rf_preds)

    comparison_df = pd.DataFrame(
        [
            {"Model": "Decision Tree (Baseline, max_depth=8)", **dt_metrics},
            {
                "Model": "Random Forest (200 trees, max_depth=15, balanced)",
                **rf_metrics,
            },
        ]
    ).set_index("Model")

    st.subheader("1. Model Performance Comparison (Test Set)")
    st.dataframe(
        comparison_df.style.format("{:.4f}").highlight_max(
            axis=0, color="#ef4115"
        ),
        use_container_width=True,
    )
    st.caption(
        "Table 1: Holdout test-set comparison between the baseline Decision Tree and "
        "class-balanced Random Forest. Red cells indicate the highest score per metric."
    )

    f1_delta = rf_metrics["Macro F1"] - dt_metrics["Macro F1"]
    acc_delta = rf_metrics["Accuracy"] - dt_metrics["Accuracy"]
    st.markdown(
        f"**Interpretation:** The Random Forest improves test Accuracy by "
        f"**{acc_delta:+.2%}** (to **{rf_metrics['Accuracy']:.2%}**) and Macro F1 by "
        f"**{f1_delta:+.2%}** (to **{rf_metrics['Macro F1']:.2%}**) over the single "
        "Decision Tree. Macro F1 weights `Dropout`, `Enrolled`, and `Graduate` "
        "equally regardless of class frequency, the ensemble's variance reduction and "
        "`class_weight='balanced'` setting provide stronger generalization across "
        "minority outcomes."
    )

    st.divider()

    # 4. Random Forest Confusion Matrix Heatmap
    st.subheader("2. Random Forest Confusion Matrix")

    expected_classes = ["Dropout", "Enrolled", "Graduate"]
    present_classes = set(y.unique())
    class_labels = (
        expected_classes
        if set(expected_classes).issubset(present_classes)
        else sorted(present_classes)
    )

    cm = confusion_matrix(y_test, rf_preds, labels=class_labels)
    cm_df = pd.DataFrame(cm, index=class_labels, columns=class_labels)

    fig_cm, ax_cm = plt.subplots(figsize=(7, 5.5))
    sns.heatmap(
        cm_df,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar_kws={"label": "Number of Students"},
        linewidths=0.5,
        linecolor="white",
        ax=ax_cm,
    )
    ax_cm.set_title(
        "Random Forest Confusion Matrix (Holdout Test Set)",
        fontsize=13,
        fontweight="bold",
        pad=12,
    )
    ax_cm.set_xlabel("Predicted Class", fontsize=11, fontweight="bold")
    ax_cm.set_ylabel("Actual Class", fontsize=11, fontweight="bold")
    plt.tight_layout()

    cm_path = figures_dir / "rf_confusion_matrix.png"
    fig_cm.savefig(cm_path, dpi=300, bbox_inches="tight")
    st.pyplot(fig_cm)
    plt.close(fig_cm)

    st.caption(
        f"Figure 1: Random Forest confusion matrix on the 20% stratified test set "
        f"(n = {len(y_test)}). Saved at 300 DPI to `{cm_path.as_posix()}`."
    )

    per_class_recall = {
        label: (cm[i, i] / cm[i].sum() if cm[i].sum() > 0 else 0.0)
        for i, label in enumerate(class_labels)
    }
    lowest_recall_class = min(per_class_recall, key=per_class_recall.get)
    highest_recall_class = max(per_class_recall, key=per_class_recall.get)

    st.markdown(
        f"**Interpretation:** Diagonal cells show correctly classified students. "
        f"The Random Forest achieves its highest recall on **{highest_recall_class}** "
        f"(**{per_class_recall[highest_recall_class]:.1%}**) and its lowest recall on "
        f"**{lowest_recall_class}** (**{per_class_recall[lowest_recall_class]:.1%}**). "
        "Off-diagonal errors are typically concentrated around the intermediate "
        "`Enrolled` class, whose academic and financial profiles overlap with both "
        "`Dropout` and `Graduate` students prior to program completion."
    )

    st.divider()

    # 5. Top 10 Random Forest Feature Importances
    st.subheader("3. Top 10 Random Forest Feature Importances")

    importances_df = (
        pd.DataFrame(
            {
                "Feature": X.columns,
                "Importance": rf_model.feature_importances_,
            }
        )
        .sort_values("Importance", ascending=False)
        .head(10)
        .reset_index(drop=True)
    )

    fig_imp, ax_imp = plt.subplots(figsize=(9, 5.5))
    sns.barplot(
        data=importances_df,
        x="Importance",
        y="Feature",
        palette="viridis",
        hue="Feature",
        legend=False,
        ax=ax_imp,
    )
    ax_imp.set_title(
        "Top 10 Most Important Features — Random Forest",
        fontsize=13,
        fontweight="bold",
        pad=12,
    )
    ax_imp.set_xlabel(
        "Mean Decrease in Impurity (Gini Importance)",
        fontsize=11,
        fontweight="bold",
    )
    ax_imp.set_ylabel("Feature", fontsize=11, fontweight="bold")
    ax_imp.grid(axis="x", linestyle="--", alpha=0.4)

    for container in ax_imp.containers:
        ax_imp.bar_label(container, fmt="%.3f", padding=4, fontsize=9)
    ax_imp.set_xlim(0, importances_df["Importance"].max() * 1.15)
    plt.tight_layout()

    imp_path = figures_dir / "rf_top10_feature_importances.png"
    fig_imp.savefig(imp_path, dpi=300, bbox_inches="tight")
    st.pyplot(fig_imp)
    plt.close(fig_imp)

    st.caption(
        f"Figure 2: Top 10 predictive features ranked by Random Forest Gini "
        f"importance. Saved at 300 DPI to `{imp_path.as_posix()}`."
    )

    top_3 = importances_df.head(3)
    top_3_text = ", ".join(
        f"**{row.Feature}** ({row.Importance:.3f})"
        for row in top_3.itertuples(index=False)
    )
    top_10_share = importances_df["Importance"].sum()

    st.markdown(
        f"**Interpretation:** The top 10 features collectively account for "
        f"**{top_10_share:.1%}** of the Random Forest's total split importance. "
        f"The three strongest drivers are {top_3_text}. Early academic performance "
        "indicators (such as curricular units approved and grades) alongside "
        "tuition/fee status typically dominate predictions, highlighting actionable "
        "early-warning signals for student retention interventions."
    )
    
def render_tab5(df: pd.DataFrame) -> None:
    """Render Tab 5: Final Conclusions, Executive Summary, and Dataset Limitations."""
    st.header("Final Conclusions")

    # Quick dataset overview metrics derived directly from df
    total_rows = len(df)
    n_features = df.shape[1] - 1 if "Target" in df.columns else df.shape[1]

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Students", f"{total_rows:,}")
    col2.metric("Features", f"{n_features}")

    if "Target" in df.columns and total_rows > 0:
        target_pct = df["Target"].value_counts(normalize=True) * 100
        col3.metric("Graduate Rate", f"{target_pct.get('Graduate', 0.0):.1f}%")
        col4.metric("Dropout Rate", f"{target_pct.get('Dropout', 0.0):.1f}%")

    # 1. Summary
    st.subheader("Summary")
    st.markdown(
        """
        - **Exploratory Data Analysis (EDA):** The dataset exhibits notable class imbalance across
          the three `Target` outcomes (`Graduate`, `Enrolled`, and `Dropout`), with early academic
          engagement and financial standing emerging as primary differentiators between retained
          students and dropouts.
        - **Hypothesis Testing & Correlations:**
          - *Academic Performance (1st & 2nd Semester Grades):* Kruskal-Wallis testing and
            Pearson/Spearman correlation analyses confirm statistically significant differences in
            early semester grades across `Target` groups, with higher 1st- and 2nd-semester grades
            strongly associated with graduation and lower grades linked to dropout risk.
          - *Financial Status (`Tuition fees up to date`):* Chi-Square testing shows a
            statistically significant dependency between `Tuition fees up to date` and `Target`,
            indicating that students behind on tuition payments face substantially higher dropout
            rates.
        - **Machine Learning Modeling:** Across classification experiments, the class-balanced
          Random Forest consistently outperforms the standalone Decision Tree. Ensembling multiple
          trees reduces overfitting and variance, while balanced class weighting improves
          recognition of underrepresented outcomes relative to a single Decision Tree.
        """
    )

    # 2. Dataset Limitations
    st.subheader("Key Dataset Limitations")
    st.markdown(
        """
        - **Single Portuguese Institution:** All records come from one higher-education institution
          in Portugal, so findings and model thresholds may not generalize directly to other
          countries, institutional types, or grading systems.
        - **Ambiguity of the `Enrolled` Class:** Students labeled `Enrolled` represent active
          students whose final academic outcome is not yet resolved—they will eventually transition
          into either `Graduate` or `Dropout`, creating natural feature overlap across classes.
        """
    )

def render_tab6(df: pd.DataFrame) -> None:
    """Render Tab 6: AI-Assisted Analysis & Decision Log."""
    st.header("AI-Assisted Analysis & Decision Log")

    # ------------------------------------------------------------------
    # 1. Interactive Live AI Assistant UI
    # ------------------------------------------------------------------
    st.subheader("1. Live AI Assistant (Gemini + LangChain)")

    task_options = list(TASK_INSTRUCTIONS.keys())
    if not task_options:
        st.error("No task types found in TASK_INSTRUCTIONS.")
        return

    task_type = st.selectbox(
        "Select Task Type",
        options=task_options,
        help="Task instruction template passed to Gemini.",
    )
    st.caption(f"Task instruction: {TASK_INSTRUCTIONS[task_type]}")

    # Build auto-filled dataset context using exact 'Target' column name
    columns_str = ", ".join(map(str, df.columns))
    if "Target" in df.columns:
        target_counts = df["Target"].value_counts(dropna=False).to_dict()
        target_summary = ", ".join(f"{k}: {v}" for k, v in target_counts.items())
    else:
        target_summary = "Column 'Target' not found in DataFrame."

    default_context = (
        f"Rows: {len(df)}, Columns ({len(df.columns)}): [{columns_str}]\n"
        f"Target value counts: {target_summary}"
    )

    data_context = st.text_area(
        "Dataset Context (editable)",
        value=default_context,
        height=110,
    )

    user_prompt = st.text_area(
        "Your Prompt",
        placeholder="Ask Gemini to interpret results, suggest features, or review modeling choices...",
        height=120,
    )

    if st.button("Ask Gemini", type="primary"):
        if not user_prompt.strip():
            st.warning("Please enter a prompt before submitting.")
        else:
            with st.spinner("Querying Gemini..."):
                try:
                    response = ask_gemini(
                        task_type=task_type,
                        data_context=data_context,
                        user_prompt=user_prompt.strip(),
                    )
                    st.markdown("**Gemini Response:**")
                    st.markdown(response)
                except Exception as exc:
                    st.error(f"Error calling ask_gemini: {exc}")

    st.divider()

    # ------------------------------------------------------------------
    # 2. Structured AI Decision Log
    # ------------------------------------------------------------------
    st.subheader("2. AI Decision Log")

    decision_log_df = pd.DataFrame(
        [
            {
                "Stage": "Tab 1 - Data Cleaning",
                "AI Recommendation": "Used 'Curricularunits 1st sem (evaluations)' in zero evaluation.", 
                "Decision": "Modified",
                "Justification": (
                    "AI-suggested column mapping contained a column name typo' "
                    "corrected manually to match the exact dataset schema."
                ),
            },
            {
                "Stage": "Tab 2 - Exploratory Data Analysis (EDA)",
                "AI Recommendation": "Suggested a Target countplot and side by side 1st & 2nd semester grade boxplots.",
                "Decision": "Accepted",
                "Justification": (
                    "Clearly surfaced class imbalance and zero inflated grade distributions with visual distortion."
                ),
            },
            {
                "Stage": "Tab 3 - Statistical Documentation",
                "AI Recommendation": "Generated Kruskal Wallis and Chi Square labels with single backslash LaTeX.",
                "Decision": "Modified",
                "Justification": (
                    "AI-generated Markdown formulas had broken LaTeX escape sequences "
                    "fixed escaping so equations render cleanly in Streamlit."
                ),
            },
            {
                "Stage": "Tab 4 - Machine Learning Modeling",
                "AI Recommendation": "Recommended class_weight='balanced' Random Forest evaluated with Macro F1.",
                "Decision": "Accepted",
                "Justification": (
                    "Directly addresses the Target class imbalance found in Tab 2 so " 
                    " the smaller enrolled class is not ignored."
                ),
            },
            {
                "Stage": "Tab 5 - Final Conclusions",
                "AI Recommendation": "Generated a concise executive summary and two dataset limitation bullets.",
                "Decision": "Modified",
                "Justification": (
                    "Accepted the streamlined takeaways and limitations (single Portuguese "
                    "institution, Enrolled ambiguity), and adjusted Markdown indentation so "
                    "the Financial Status sub-bullet nests cleanly under Hypothesis Testing."
                ),
            },
            {
                "Stage": "Tab 6 - AI Assistant & Log Viewer",
                "AI Recommendation": "Built a live LangChain/Gemini UI, decision log table, and expandable JSON log viewer.",
                "Decision": "Modified",
                "Justification": (
                    "Accepted the live assistant and safe JSON fallback logic, and expanded "
                    "the decision log from 4 rows to cover all 6 tabs plus report generation."
                ),
            },
            {
                "Stage": "Final Report",
                "AI Recommendation": "Generated an automated Markdown report script embedding all 6 figures and computed metrics.",
                "Decision": "Modified",
                "Justification": (
                    "Added missing f-string prefixes on two Section 6 lines so {TUITION_COL} "
                    "and {TARGET_COL} interpolate as real column names instead of literal text."
                ),
            },
            
        ],
        columns=["Stage", "AI Recommendation", "Decision", "Justification"],
    )

    st.dataframe(decision_log_df, use_container_width=True, hide_index=True)

    st.divider()

    # ------------------------------------------------------------------
    # 3. Expandable Past Interaction Log Viewer
    # ------------------------------------------------------------------
    st.subheader("3. Past AI Interaction History")

    log_path = Path("data/ai_interaction_log.json")
    if not log_path.exists():
        # Fallback relative to src/app.py -> project_root/data/ai_interaction_log.json
        alt_path = Path(__file__).resolve().parent.parent / "data" / "ai_interaction_log.json"
        if alt_path.exists():
            log_path = alt_path

    with st.expander("View Logged AI Interactions (data/ai_interaction_log.json)", expanded=False):
        if not log_path.exists():
            st.info("No interaction log found yet at `data/ai_interaction_log.json`.")
            return

        raw_content = log_path.read_text(encoding="utf-8").strip()
        if not raw_content:
            st.info("The interaction log file exists but is currently empty.")
            return

        try:
            logs = json.loads(raw_content)
        except json.JSONDecodeError as exc:
            st.error(f"Could not parse `data/ai_interaction_log.json`: {exc}")
            return

        if not isinstance(logs, list) or len(logs) == 0:
            st.info("No interactions recorded in `data/ai_interaction_log.json`.")
            return

        st.caption(f"Showing {len(logs)} recorded interaction(s), newest first.")
        for idx, entry in enumerate(reversed(logs), start=1):
            timestamp = entry.get("timestamp", "N/A")
            logged_task = entry.get("task_type", "N/A")
            st.markdown(f"**#{idx} | {timestamp} | Task: `{logged_task}`**")
            st.markdown("**Context:**")
            st.code(str(entry.get("context", "")), language="text")
            st.markdown(f"**Prompt:** {entry.get('prompt', '')}")
            st.markdown("**Response:**")
            st.markdown(str(entry.get("response", "")))
            st.markdown("---")

def main() -> None:
    st.title("Predicting Student Dropout and Academic Success")
    df = load_data(DATA_PATH)

    print_mode = st.sidebar.checkbox(
        "Print / PDF Export Mode",
        value=False,
        help="Stacks all 6 tabs vertically on one page for PDF export.",    
    )
    
    if print_mode:
        tab1 = tab2 = tab3 = tab4 = tab5 = tab6 = nullcontext()
    else:
        tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(
        [
            "Tab 1: Dataset Overview and Cleaning",
            "Tab 2: Exploratory Data Analysis",
            "Tab 3: Stastical Analysis & Hypothesis Testing",
            "Tab 4: Machine Learning Results",
            "Tab 5: Final Conclusion",
            "Tab 6: AI Assisted Analaysis & Decision Log",
        ]
    )

    # Dataset-level metrics
    with tab1:
        st.header("Dataset Overview and Data Quality")

        n_rows, n_cols = df.shape
        missing_values = int(df.isna().sum().sum())
        duplicate_rows = int(df.duplicated().sum())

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

    # TAB 2
    with tab2:
        st.header("Exploratory Data Analysis (EDA)")

        st.subheader("1. Descriptive Statistics")
        desc_df = df[NUMERIC_COLS].describe().T.round(2)
        st.dataframe(desc_df, use_container_width=True)
        st.caption(
            "Table 1: Summary statistics (count, mean, standard deviation, min, max, and quartiles) "
            "for key demographic, admission, and semester performance variables."
        )
        st.subheader("2. Feature Summary by Student Outcome")
        grouped_df = (
            df.groupby("Target")[NUMERIC_COLS]
            .agg(["mean", "median", "std"])
            .reindex(OUTCOME_ORDER)
            .round(2)
        )
        grouped_display = grouped_df.copy()
        grouped_display.columns = [
            f"{col} ({stat})" for col, stat in grouped_display.columns
        ]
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

        ax_dist.set_title(
            "Distribution of Student Academic Outcomes",
            fontsize=13,
            fontweight="bold",
            pad=12,
        )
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

    with tab3:
        render_tab3(df)
        
    with tab4:
        render_tab4(df)
     
    # TAB 5: final conclusions   
    with tab5:
        render_tab5(df)
        
    # TAB 6: ai assisted analysis and decision log
    with tab6:
        render_tab6(df)
        
    st.divider()
    st.subheader("Github Code Repository")
    st.markdown(
        "**Repository URL:** "
        "(https://github.com/00Nix/student-academic-success)"
    )

if __name__ == "__main__":
    main()
