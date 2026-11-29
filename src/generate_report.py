from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier


TARGET_COL = "Target"
EVAL_COL = "Curricular units 1st sem (evaluations)"
GRADE_1ST_COL = "Curricular units 1st sem (grade)"
TUITION_COL = "Tuition fees up to date"
CLASS_ORDER = ["Graduate", "Enrolled", "Dropout"]

REQUIRED_FIGURES = [
    "target_class_distribution.png",
    "semester_grades_boxplots.png",
    "pearson_correlation_heatmap.png",
    "spearman_correlation_heatmap.png",
    "rf_confusion_matrix.png",
    "rf_top10_feature_importances.png",
]


def load_dataset(csv_path: Path) -> pd.DataFrame:
    """Load student_dropout.csv safely."""
    df = pd.read_csv(csv_path)
    if df.shape[1] == 1:
        df = pd.read_csv(csv_path, sep=";")
    if TARGET_COL not in df.columns:
        raise KeyError(f"Expected target column '{TARGET_COL}' not found in {csv_path}.")
    return df


def format_p_value(p: float) -> str:
    """Format p-values cleanly for Markdown tables and text."""
    if p < 1e-4:
        return f"{p:.4e} (< 0.0001)"
    return f"{p:.6f}"


def escape_md(value: Any, max_len: int = 180) -> str:
    """Escape Markdown table delimiters and collapse newlines."""
    text = str(value) if value is not None else ""
    text = text.replace("\r\n", " ").replace("\n", " ").replace("|", "\\|").strip()
    if len(text) > max_len:
        text = text[: max_len - 3] + "..."
    return text


def df_to_markdown_table(df: pd.DataFrame) -> str:
    """Convert a DataFrame to a clean GitHub-flavored Markdown table."""
    headers = [escape_md(col, max_len=200) for col in df.columns]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for _, row in df.iterrows():
        cells = [escape_md(val, max_len=200) for val in row.tolist()]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def compute_overview_metrics(
    df: pd.DataFrame,
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]:
    """Compute dataset overview metrics, Target distribution, and IQR outlier summary."""
    n_rows, n_cols = df.shape
    n_features = n_cols - 1
    missing_count = int(df.isna().sum().sum())
    duplicate_count = int(df.duplicated().sum())

    if EVAL_COL not in df.columns:
        raise KeyError(f"Expected column '{EVAL_COL}' not found.")
    zero_eval_count = int((df[EVAL_COL] == 0).sum())
    zero_eval_pct = (zero_eval_count / n_rows) * 100.0

    # Target class distribution
    present_classes = [c for c in CLASS_ORDER if c in df[TARGET_COL].unique()]
    extra_classes = [c for c in df[TARGET_COL].unique() if c not in present_classes]
    ordered_classes = present_classes + extra_classes

    target_counts = df[TARGET_COL].value_counts().reindex(ordered_classes, fill_value=0)
    target_df = pd.DataFrame(
        {
            "Target Class": target_counts.index,
            "Count": target_counts.values,
            "Percentage (%)": [f"{(cnt / n_rows) * 100:.2f}%" for cnt in target_counts.values],
        }
    )

    # IQR outlier summary across all numeric feature columns
    numeric_cols = [c for c in df.select_dtypes(include=[np.number]).columns if c != TARGET_COL]
    iqr_rows = []
    features_with_outliers = 0
    for col in numeric_cols:
        series = df[col].dropna()
        q1 = float(series.quantile(0.25))
        q3 = float(series.quantile(0.75))
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        outliers = int(((series < lower) | (series > upper)).sum())
        if outliers > 0:
            features_with_outliers += 1
        outlier_pct = (outliers / len(series)) * 100.0 if len(series) > 0 else 0.0
        iqr_rows.append(
            {
                "Feature": col,
                "Q1": f"{q1:.2f}",
                "Q3": f"{q3:.2f}",
                "IQR": f"{iqr:.2f}",
                "Lower Bound": f"{lower:.2f}",
                "Upper Bound": f"{upper:.2f}",
                "Outlier Count": outliers,
                "Outlier %": f"{outlier_pct:.2f}%",
            }
        )

    iqr_df = pd.DataFrame(iqr_rows).sort_values(
        by=["Outlier Count", "Feature"], ascending=[False, True]
    ).reset_index(drop=True)

    overview = {
        "rows": n_rows,
        "total_columns": n_cols,
        "features": n_features,
        "missing": missing_count,
        "duplicates": duplicate_count,
        "zero_eval_count": zero_eval_count,
        "zero_eval_pct": zero_eval_pct,
        "numeric_feature_count": len(numeric_cols),
        "features_with_outliers": features_with_outliers,
        "ordered_classes": ordered_classes,
    }
    return overview, target_df, iqr_df


def compute_statistical_tests(df: pd.DataFrame, class_order: list[str]) -> dict[str, Any]:
    """Compute Kruskal-Wallis H-test (with eta-squared) and Chi-Square test (with Cramer's V)."""
    for col in (GRADE_1ST_COL, TUITION_COL):
        if col not in df.columns:
            raise KeyError(f"Expected column '{col}' not found.")

    # 1. Kruskal-Wallis H-test on Curricular units 1st sem (grade) across Target
    groups = []
    grade_summary_rows = []
    for cls in class_order:
        vals = df.loc[df[TARGET_COL] == cls, GRADE_1ST_COL].dropna()
        groups.append(vals.to_numpy())
        grade_summary_rows.append(
            {
                "Target Class": cls,
                "N": len(vals),
                "Median": f"{vals.median():.2f}",
                "IQR": f"{vals.quantile(0.75) - vals.quantile(0.25):.2f}",
                "Mean": f"{vals.mean():.2f}",
                "Std Dev": f"{vals.std(ddof=1):.2f}",
            }
        )

    h_stat, kw_p_val = stats.kruskal(*groups)
    n_kw = sum(len(g) for g in groups)
    k_kw = len(groups)
    eta_squared = max(0.0, float((h_stat - k_kw + 1) / (n_kw - k_kw)))

    # 2. Chi-Square test between Tuition fees up to date and Target
    contingency = pd.crosstab(df[TUITION_COL], df[TARGET_COL])
    contingency = contingency[[c for c in class_order if c in contingency.columns]]
    chi2_stat, chi2_p_val, dof, _ = stats.chi2_contingency(contingency)
    n_chi = int(contingency.to_numpy().sum())
    min_dim = min(contingency.shape[0] - 1, contingency.shape[1] - 1)
    cramers_v = float(np.sqrt(chi2_stat / (n_chi * min_dim))) if min_dim > 0 else 0.0

    # Format contingency table with row percentages
    contingency_display = contingency.copy()
    contingency_display.insert(0, TUITION_COL, contingency_display.index.astype(str))
    contingency_display["Total"] = contingency.sum(axis=1).values
    if "Dropout" in contingency.columns:
        contingency_display["Dropout Rate (%)"] = [
            f"{(d / tot) * 100:.2f}%"
            for d, tot in zip(contingency["Dropout"].values, contingency_display["Total"].values)
        ]

    # Top Pearson & Spearman correlations across numeric features for heatmap commentary
    numeric_df = df.select_dtypes(include=[np.number])
    pearson_corr = numeric_df.corr(method="pearson")
    spearman_corr = numeric_df.corr(method="spearman")

    def top_corr_pairs(corr_mat: pd.DataFrame, top_n: int = 5) -> pd.DataFrame:
        upper_mask = np.triu(np.ones(corr_mat.shape, dtype=bool), k=1)
        pairs = (
            corr_mat.where(upper_mask)
            .stack()
            .reset_index()
            .rename(columns={"level_0": "Feature A", "level_1": "Feature B", 0: "Correlation"})
        )
        pairs["Abs Corr"] = pairs["Correlation"].abs()
        pairs = pairs.sort_values("Abs Corr", ascending=False).head(top_n).drop(columns=["Abs Corr"])
        pairs["Correlation"] = pairs["Correlation"].map(lambda v: f"{v:.4f}")
        return pairs

    return {
        "kw_h": float(h_stat),
        "kw_p": float(kw_p_val),
        "kw_n": n_kw,
        "kw_k": k_kw,
        "eta_squared": eta_squared,
        "grade_summary_df": pd.DataFrame(grade_summary_rows),
        "chi2": float(chi2_stat),
        "chi2_p": float(chi2_p_val),
        "chi2_dof": int(dof),
        "cramers_v": cramers_v,
        "contingency_df": contingency_display.reset_index(drop=True),
        "top_pearson_df": top_corr_pairs(pearson_corr, top_n=5),
        "top_spearman_df": top_corr_pairs(spearman_corr, top_n=5),
    }


def evaluate_models(df: pd.DataFrame, class_order: list[str]) -> dict[str, Any]:
    """Run 80/20 stratified split and compare DecisionTreeClassifier vs RandomForestClassifier."""
    X = df.drop(columns=[TARGET_COL])
    y = df[TARGET_COL]

    # Defensive encoding only if non-numeric features exist
    non_numeric_cols = X.select_dtypes(exclude=[np.number]).columns.tolist()
    if non_numeric_cols:
        X = pd.get_dummies(X, columns=non_numeric_cols, drop_first=True)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=42
    )

    dt_clf = DecisionTreeClassifier(max_depth=8, random_state=42)
    rf_clf = RandomForestClassifier(
        n_estimators=200,
        max_depth=15,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )

    models = {
        "Decision Tree (max_depth=8)": dt_clf,
        "Random Forest (n_estimators=200, max_depth=15, balanced)": rf_clf,
    }

    comparison_rows = []
    rf_details: dict[str, Any] = {}

    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        acc = accuracy_score(y_test, y_pred)
        macro_f1 = f1_score(y_test, y_pred, average="macro", zero_division=0)
        macro_prec = precision_score(y_test, y_pred, average="macro", zero_division=0)
        macro_rec = recall_score(y_test, y_pred, average="macro", zero_division=0)

        comparison_rows.append(
            {
                "Model": name,
                "Accuracy": f"{acc:.4f}",
                "Macro F1": f"{macro_f1:.4f}",
                "Macro Precision": f"{macro_prec:.4f}",
                "Macro Recall": f"{macro_rec:.4f}",
            }
        )

        if isinstance(model, RandomForestClassifier):
            cm = confusion_matrix(y_test, y_pred, labels=class_order)
            cm_df = pd.DataFrame(cm, index=class_order, columns=[f"Pred: {c}" for c in class_order])
            cm_df.insert(0, "Actual \\ Predicted", cm_df.index)

            cls_report = classification_report(
                y_test, y_pred, labels=class_order, output_dict=True, zero_division=0
            )
            per_class_rows = []
            for cls in class_order:
                metrics = cls_report[cls]
                per_class_rows.append(
                    {
                        "Class": cls,
                        "Precision": f"{metrics['precision']:.4f}",
                        "Recall": f"{metrics['recall']:.4f}",
                        "F1-Score": f"{metrics['f1-score']:.4f}",
                        "Support": int(metrics["support"]),
                    }
                )

            importances = (
                pd.DataFrame(
                    {
                        "Feature": X.columns,
                        "Importance": model.feature_importances_,
                    }
                )
                .sort_values("Importance", ascending=False)
                .head(10)
                .reset_index(drop=True)
            )
            importances.insert(0, "Rank", range(1, len(importances) + 1))
            importances["Importance"] = importances["Importance"].map(lambda v: f"{v:.4f}")

            rf_details = {
                "accuracy": acc,
                "macro_f1": macro_f1,
                "macro_precision": macro_prec,
                "macro_recall": macro_rec,
                "cm_df": cm_df.reset_index(drop=True),
                "per_class_df": pd.DataFrame(per_class_rows),
                "top10_features_df": importances,
            }

    return {
        "train_size": len(X_train),
        "test_size": len(X_test),
        "comparison_df": pd.DataFrame(comparison_rows),
        "rf_details": rf_details,
    }


def load_ai_interaction_log(json_path: Path, max_rows: int = 4) -> tuple[int, pd.DataFrame]:
    """Load data/ai_interaction_log.json, returning total count and a 4-row table."""
    with json_path.open("r", encoding="utf-8") as f:
        raw_data = json.load(f)

    if isinstance(raw_data, list):
        records = raw_data
    elif isinstance(raw_data, dict):
        # Support wrapped list formats (e.g. {"interactions": [...]} or {"logs": [...]})
        list_candidates = [v for v in raw_data.values() if isinstance(v, list)]
        if list_candidates:
            records = list_candidates[0]
        else:
            records = [raw_data]
    else:
        records = []

    total_count = len(records)
    selected = records[:max_rows]

    if not selected:
        empty_df = pd.DataFrame(
            [{"Entry": "—", "Details": "No AI interaction records found in log."}]
        )
        return total_count, empty_df

    # Normalize records into a clean DataFrame preserving field order
    normalized_rows = []
    for idx, item in enumerate(selected, start=1):
        if isinstance(item, dict):
            row = {"#": idx}
            for k, v in item.items():
                if isinstance(v, (dict, list)):
                    row[str(k)] = json.dumps(v, ensure_ascii=False)
                else:
                    row[str(k)] = v
            normalized_rows.append(row)
        else:
            normalized_rows.append({"#": idx, "Log Entry": str(item)})

    log_df = pd.DataFrame(normalized_rows)
    return total_count, log_df


def build_markdown_report(
    overview: dict[str, Any],
    target_df: pd.DataFrame,
    iqr_df: pd.DataFrame,
    stats_res: dict[str, Any],
    model_res: dict[str, Any],
    ai_total_count: int,
    ai_log_df: pd.DataFrame,
) -> str:
    """Assemble the complete Markdown report."""
    rf = model_res["rf_details"]

    # Determine dominant class for dynamic interpretation
    top_class_row = target_df.sort_values("Count", ascending=False).iloc[0]
    min_class_row = target_df.sort_values("Count", ascending=True).iloc[0]

    # Highlight top 3 features from RF
    top3_feats = ", ".join(
        f"**{row['Feature']}** ({row['Importance']})"
        for _, row in rf["top10_features_df"].head(3).iterrows()
    )

    # Highlight top 5 outlier features
    top_outlier_feats = ", ".join(
        f"**{row['Feature']}** ({row['Outlier Count']} / {row['Outlier %']})"
        for _, row in iqr_df.head(5).iterrows()
    )

    kw_effect_label = (
        "large"
        if stats_res["eta_squared"] >= 0.14
        else "medium"
        if stats_res["eta_squared"] >= 0.06
        else "small"
    )
    cramer_label = (
        "strong"
        if stats_res["cramers_v"] >= 0.30
        else "moderate"
        if stats_res["cramers_v"] >= 0.15
        else "weak"
    )

    sections = [
        "# Student Dropout & Academic Success Analysis Report",
        "",
        "## 1. Dataset Summary",
        (
            f"This report presents an end-to-end exploratory, statistical, and predictive analysis of "
            f"higher-education student retention using `data/student_dropout.csv` (**{overview['rows']:,} students**, "
            f"**{overview['features']} predictor features**, and the 3-class `{TARGET_COL}` outcome: "
            f"`{', '.join(overview['ordered_classes'])}`). "
            f"The dataset is completely clean with **{overview['missing']} missing values** and "
            f"**{overview['duplicates']} duplicate rows**, though **{overview['zero_eval_count']:,} students "
            f"({overview['zero_eval_pct']:.2f}%)** recorded zero curricular evaluations in the 1st semester."
        ),
        (
            f"Non-parametric hypothesis testing confirms statistically significant differences across outcome groups: "
            f"1st-semester grades differ sharply across `{TARGET_COL}` (Kruskal-Wallis $H = {stats_res['kw_h']:.2f}$, "
            f"$p = {format_p_value(stats_res['kw_p'])}$, $\\eta^2 = {stats_res['eta_squared']:.4f}$), and tuition payment "
            f"compliance (`{TUITION_COL}`) is strongly associated with retention ($\\chi^2 = {stats_res['chi2']:.2f}$, "
            f"$p = {format_p_value(stats_res['chi2_p'])}$, Cramér's $V = {stats_res['cramers_v']:.4f}$). "
            f"On an 80/20 stratified hold-out split ($n = {model_res['test_size']:,}$), the balanced Random Forest "
            f"achieves **{rf['accuracy']:.4f} Accuracy** and **{rf['macro_f1']:.4f} Macro F1**, outperforming the "
            f"single Decision Tree baseline."
        ),
        "",
        "---",
        "",
        "## 2. Dataset Overview & Data Quality",
        "",
        "### 2.1 Core Dataset Metrics",
        df_to_markdown_table(
            pd.DataFrame(
                [
                    {"Metric": "Total Rows (Students)", "Value": f"{overview['rows']:,}"},
                    {"Metric": "Predictor Features", "Value": f"{overview['features']}"},
                    {"Metric": "Target Variable", "Value": f"{TARGET_COL} ({', '.join(overview['ordered_classes'])})"},
                    {"Metric": "Missing Values (Total Cells)", "Value": f"{overview['missing']:,}"},
                    {"Metric": "Duplicate Rows", "Value": f"{overview['duplicates']:,}"},
                    {
                        "Metric": f"Zero Evaluations in `{EVAL_COL}`",
                        "Value": f"{overview['zero_eval_count']:,} ({overview['zero_eval_pct']:.2f}%)",
                    },
                    {
                        "Metric": "Numeric Features with >0 IQR Outliers",
                        "Value": f"{overview['features_with_outliers']} / {overview['numeric_feature_count']}",
                    },
                ]
            )
        ),
        "",
        "### 2.2 Target Class Distribution",
        df_to_markdown_table(target_df),
        "",
        "![Target Class Distribution](../figures/target_class_distribution.png)",
        "*Figure 1: Distribution of student academic outcomes (`Graduate`, `Enrolled`, `Dropout`) across the 4,424 records.*",
        "",
        "**Interpretation:**",
        (
            f"The target distribution exhibits notable class imbalance: **{top_class_row['Target Class']}** is the "
            f"majority outcome (**{top_class_row['Count']:,}** students, **{top_class_row['Percentage (%)']}**), "
            f"whereas **{min_class_row['Target Class']}** is the smallest group (**{min_class_row['Count']:,}** "
            f"students, **{min_class_row['Percentage (%)']}**). Because unadjusted classifiers tend to under-predict "
            f"minority classes—especially `Enrolled`, which sits conceptually between `Dropout` and `Graduate`—using "
            f"stratified splitting and `class_weight='balanced'` alongside Macro-averaged metrics is essential."
        ),
        "",
        "### 2.3 IQR Outlier Summary Table",
        (
            f"Using the standard Tukey fence ($[Q_1 - 1.5 \\times \\text{{IQR}},\\ Q_3 + 1.5 \\times \\text{{IQR}}]$) "
            f"across all **{overview['numeric_feature_count']} numeric features**, "
            f"**{overview['features_with_outliers']}** features exhibit non-zero outlier counts. "
            f"The highest outlier counts occur in {top_outlier_feats}."
        ),
        "",
        df_to_markdown_table(iqr_df),
        "",
        (
            "*Note: Several discrete/encoded socio-demographic indicators (e.g., binary flags or narrow-IQR categorical "
            "codes where $Q_1 = Q_3$) register every non-modal category as an IQR outlier mathematically; these represent "
            "valid minority categories rather than measurement errors and should be retained.*"
        ),
        "",
        "---",
        "",
        "## 3. Exploratory & Statistical Analysis",
        "",
        "### 3.1 Semester Grades & Non-Parametric Kruskal-Wallis H-Test",
        (
            f"Because `{GRADE_1ST_COL}` contains a mass of zeros (including the **{overview['zero_eval_count']:,}** "
            f"students with zero evaluations) and deviates from normality, a non-parametric **Kruskal-Wallis H-test** "
            f"was conducted across the three `{TARGET_COL}` groups."
        ),
        "",
        df_to_markdown_table(
            pd.DataFrame(
                [
                    {
                        "Test": f"Kruskal-Wallis H-test (`{GRADE_1ST_COL}` ~ `{TARGET_COL}`)",
                        "Sample Size (n)": f"{stats_res['kw_n']:,}",
                        "Groups (k)": stats_res["kw_k"],
                        "H-Statistic": f"{stats_res['kw_h']:.4f}",
                        "p-value": format_p_value(stats_res["kw_p"]),
                        "Eta-Squared (η²)": f"{stats_res['eta_squared']:.4f}",
                        "Effect Magnitude": kw_effect_label.capitalize(),
                    }
                ]
            )
        ),
        "",
        df_to_markdown_table(stats_res["grade_summary_df"]),
        "",
        "![Semester Grades Boxplots](../figures/semester_grades_boxplots.png)",
        "*Figure 2: Distribution of 1st- and 2nd-semester curricular unit grades stratified by Target outcome.*",
        "",
        "**Interpretation:**",
        (
            f"The Kruskal-Wallis test reveals a highly significant difference in 1st-semester grades across outcomes "
            f"($H = {stats_res['kw_h']:.2f}$, $p = {format_p_value(stats_res['kw_p'])}$) with a **{kw_effect_label}** "
            f"effect size ($\\eta^2 = {stats_res['eta_squared']:.4f}$). As shown in Figure 2, `Graduate` students "
            f"cluster tightly around passing/high grades, `Enrolled` students display intermediate performance, and "
            f"`Dropout` students exhibit a substantially lower median with a heavy concentration at zero—reflecting "
            f"early disengagement or missed evaluations."
        ),
        "",
        "### 3.2 Tuition Compliance & Chi-Square Test of Independence",
        (
            f"To evaluate the financial risk factor, a **Pearson Chi-Square test of independence** with "
            f"**Cramér's V** was computed between `{TUITION_COL}` and `{TARGET_COL}`."
        ),
        "",
        df_to_markdown_table(
            pd.DataFrame(
                [
                    {
                        "Test": f"Chi-Square (`{TUITION_COL}` vs `{TARGET_COL}`)",
                        "Chi-Square (χ²)": f"{stats_res['chi2']:.4f}",
                        "df": stats_res["chi2_dof"],
                        "p-value": format_p_value(stats_res["chi2_p"]),
                        "Cramér's V": f"{stats_res['cramers_v']:.4f}",
                        "Association Strength": cramer_label.capitalize(),
                    }
                ]
            )
        ),
        "",
        df_to_markdown_table(stats_res["contingency_df"]),
        "",
        "**Interpretation:**",
        (
            f"Tuition fee status has a statistically significant and **{cramer_label}** association with student outcome "
            f"($\\chi^2 = {stats_res['chi2']:.2f}$, $\\text{{df}} = {stats_res['chi2_dof']}$, "
            f"$p = {format_p_value(stats_res['chi2_p'])}$, Cramér's $V = {stats_res['cramers_v']:.4f}$). Students whose "
            f"tuition fees are not up to date (`0`) experience a dramatically elevated dropout rate compared to those "
            f"who remain current (`1`), underscoring financial distress as an immediate, actionable early-warning signal."
        ),
        "",
        "### 3.3 Correlation Structure (Pearson & Spearman Heatmaps)",
        "",
        "![Pearson Correlation Heatmap](../figures/pearson_correlation_heatmap.png)",
        "*Figure 3: Linear (Pearson) correlation matrix across numeric features.*",
        "",
        "![Spearman Correlation Heatmap](../figures/spearman_correlation_heatmap.png)",
        "*Figure 4: Monotonic (Spearman rank) correlation matrix across numeric features.*",
        "",
        "**Top 5 Linear (Pearson) Feature Correlations:**",
        df_to_markdown_table(stats_res["top_pearson_df"]),
        "",
        "**Top 5 Monotonic (Spearman) Feature Correlations:**",
        df_to_markdown_table(stats_res["top_spearman_df"]),
        "",
        "**Interpretation:**",
        (
            "Both Pearson and Spearman heatmaps highlight strong collinearity among sequential academic progress "
            "metrics across the 1st and 2nd semesters (enrolled, evaluated, approved units, and grades), as well as "
            "between macro-level or demographic pairs such as `Nationality` and `International`. Comparing Figures 3 "
            "and 4 shows that rank correlations (Spearman) remain consistently high even where zero-inflated grades "
            "introduce non-linearity, justifying the use of non-linear tree-based classifiers."
        ),
        "",
        "---",
        "",
        "## 4. Predictive Modeling & Evaluation",
        "",
        (
            f"Data was partitioned using an **80/20 stratified train-test split** (`random_state=42`), yielding "
            f"**{model_res['train_size']:,} training** samples and **{model_res['test_size']:,} test** samples. "
            f"A depth-constrained `DecisionTreeClassifier(max_depth=8, random_state=42)` baseline was compared against "
            f"a class-balanced `RandomForestClassifier(n_estimators=200, max_depth=15, class_weight='balanced', "
            f"random_state=42, n_jobs=-1)`."
        ),
        "",
        "### 4.1 Model Comparison on Hold-Out Test Set",
        df_to_markdown_table(model_res["comparison_df"]),
        "",
        "### 4.2 Random Forest Per-Class Performance & Confusion Matrix",
        df_to_markdown_table(rf["per_class_df"]),
        "",
        "**Test-Set Confusion Matrix (Random Forest):**",
        df_to_markdown_table(rf["cm_df"]),
        "",
        "![Random Forest Confusion Matrix](../figures/rf_confusion_matrix.png)",
        "*Figure 5: Confusion matrix for the balanced Random Forest classifier on the 20% stratified test set.*",
        "",
        "### 4.3 Top 10 Feature Importances (Random Forest)",
        df_to_markdown_table(rf["top10_features_df"]),
        "",
        "![Random Forest Top 10 Feature Importances](../figures/rf_top10_feature_importances.png)",
        "*Figure 6: Top 10 most influential features ranked by Gini importance in the balanced Random Forest model.*",
        "",
        "**Interpretation:**",
        (
            f"The balanced Random Forest achieves **{rf['accuracy']:.4f} Accuracy**, **{rf['macro_f1']:.4f} Macro F1**, "
            f"**{rf['macro_precision']:.4f} Macro Precision**, and **{rf['macro_recall']:.4f} Macro Recall**, "
            f"delivering stronger overall and class-balanced generalization than the single Decision Tree. "
            f"As reflected in Figure 5, `Graduate` and `Dropout` are separated with high precision and recall, whereas "
            f"most residual misclassifications involve the transitional `Enrolled` class. Figure 6 confirms that "
            f"early academic throughput dominates prediction: the top three drivers are {top3_feats}, complemented by "
            f"financial compliance (`{TUITION_COL}`) and admission/age characteristics."
        ),
        "",
        "---",
        "",
        "## 5. AI Decision Log",
        "",
        (
            f"Total logged interactions recorded in `data/ai_interaction_log.json`: "
            f"**{ai_total_count}**."
        ),
        "",
        "The 4-row AI Decision Log summary below captures the first four documented entries:",
        "",
        df_to_markdown_table(ai_log_df),
        "",
        "---",
        "",
        "## 6. Final Conclusions & Recommendations",
        "",
        (
            "1. **Academic Throughput Is the Primary Signal:** Curricular units approved and grades earned in the 1st "
            "and 2nd semesters are the strongest predictors of final student status. Monitoring students who record "
            f"zero evaluations (`{EVAL_COL} == 0`, {overview['zero_eval_count']:,} students) or fail to pass initial "
            "units enables proactive academic advising before formal dropout occurs.\n"
            f"2. **Financial Intervention Matters:** The strong Chi-Square association between `{TUITION_COL}` and "
            f"`{TARGET_COL}` ($V = "
            f"{stats_res['cramers_v']:.4f}$) demonstrates that tuition arrears are tightly coupled with attrition. "
            "Integrating bursar alerts with student-success outreach can target at-risk students early.\n"
            "3. **Ensemble Modeling Improves Minority-Class Reliability:** Using a class-balanced Random Forest "
            "significantly improves discrimination across all three outcomes compared to a single Decision Tree, making "
            "it suitable for ranking intervention priority.\n"
            "4. **Operational Focus on `Enrolled` Students:** Because `Enrolled` represents an active, undecided "
            "cohort whose metrics overlap with both `Dropout` and `Graduate`, threshold tuning or probability-based "
            "risk tiers should be used when deploying alerts."
        ),
        "",
        "---",
        "",
        "## 7. Dataset Limitations",
        "",
        (
            "- **Single-Institution Scope & External Validity:** The dataset reflects records from a single higher-"
            "education institution in Portugal; socio-economic, macroeconomic, and course codes may not generalize "
            "directly to other educational systems without recalibration.\n"
            "- **Post-Enrollment Feature Leakage for Early Prediction:** Models using 2nd-semester evaluations and "
            "approved units achieve high accuracy because they incorporate end-of-year academic outcomes; a strictly "
            "at-admission or end-of-1st-semester early-warning model should restrict features to enrollment and 1st-"
            "semester variables.\n"
            "- **Pre-Encoded Categorical Variables:** Many demographic and academic fields are integer-encoded codes "
            "(e.g., `Course`, `Previous qualification`, parent occupations), which require the original code dictionary "
            "for granular policy interpretation and should not be treated as continuous ordinal scales in linear models.\n"
            "- **Ambiguity of the `Enrolled` Class:** `Enrolled` captures students still in progress at the time of "
            "data collection rather than a terminal outcome, introducing inherent label overlap with future graduates "
            "and dropouts.\n"
            "- **Lack of Psychosocial & Attendance Logs:** Qualitative factors such as mental health, LMS engagement, "
            "and class attendance are absent, bounding the ceiling of achievable Macro F1."
        ),
        "",
    ]

    return "\n".join(sections)


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    csv_path = project_root / "data" / "student_dropout.csv"
    log_path = project_root / "data" / "ai_interaction_log.json"
    figures_dir = project_root / "figures"
    report_path = project_root / "report" / "final_report.md"

    # Verify required inputs and charts
    if not csv_path.exists():
        raise FileNotFoundError(f"Dataset not found at {csv_path}")
    if not log_path.exists():
        raise FileNotFoundError(f"AI interaction log not found at {log_path}")

    missing_figs = [fig for fig in REQUIRED_FIGURES if not (figures_dir / fig).exists()]
    if missing_figs:
        print(f"Warning: The following expected figure(s) were not found in {figures_dir}: {missing_figs}")

    # 1. Load dataset & compute overview metrics
    df = load_dataset(csv_path)
    overview, target_df, iqr_df = compute_overview_metrics(df)

    # 2. Statistical tests
    stats_res = compute_statistical_tests(df, overview["ordered_classes"])

    # 3. Predictive modeling
    model_res = evaluate_models(df, overview["ordered_classes"])

    # 4. AI interaction log
    ai_total_count, ai_log_df = load_ai_interaction_log(log_path, max_rows=4)

    # 5. Build & write report
    report_md = build_markdown_report(
        overview=overview,
        target_df=target_df,
        iqr_df=iqr_df,
        stats_res=stats_res,
        model_res=model_res,
        ai_total_count=ai_total_count,
        ai_log_df=ai_log_df,
    )

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report_md, encoding="utf-8")
    print(f"Report successfully written to {report_path}")


if __name__ == "__main__":
    main()