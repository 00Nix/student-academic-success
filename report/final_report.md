# Student Dropout & Academic Success Analysis Report

## 1. Dataset Summary
This report presents an end-to-end exploratory, statistical, and predictive analysis of higher-education student retention using `data/student_dropout.csv` (**4,424 students**, **36 predictor features**, and the 3-class `Target` outcome: `Graduate, Enrolled, Dropout`). The dataset is completely clean with **0 missing values** and **0 duplicate rows**, though **349 students (7.89%)** recorded zero curricular evaluations in the 1st semester.
Non-parametric hypothesis testing confirms statistically significant differences across outcome groups: 1st-semester grades differ sharply across `Target` (Kruskal-Wallis $H = 1094.20$, $p = 2.4953e-238 (< 0.0001)$, $\eta^2 = 0.2470$), and tuition payment compliance (`Tuition fees up to date`) is strongly associated with retention ($\chi^2 = 823.55$, $p = 1.4716e-179 (< 0.0001)$, Cramér's $V = 0.4315$). On an 80/20 stratified hold-out split ($n = 885$), the balanced Random Forest achieves **0.7514 Accuracy** and **0.7070 Macro F1**, outperforming the single Decision Tree baseline.

---

## 2. Dataset Overview & Data Quality

### 2.1 Core Dataset Metrics
| Metric | Value |
| --- | --- |
| Total Rows (Students) | 4,424 |
| Predictor Features | 36 |
| Target Variable | Target (Graduate, Enrolled, Dropout) |
| Missing Values (Total Cells) | 0 |
| Duplicate Rows | 0 |
| Zero Evaluations in `Curricular units 1st sem (evaluations)` | 349 (7.89%) |
| Numeric Features with >0 IQR Outliers | 28 / 36 |

### 2.2 Target Class Distribution
| Target Class | Count | Percentage (%) |
| --- | --- | --- |
| Graduate | 2209 | 49.93% |
| Enrolled | 794 | 17.95% |
| Dropout | 1421 | 32.12% |

![Target Class Distribution](../figures/target_class_distribution.png)
*Figure 1: Distribution of student academic outcomes (`Graduate`, `Enrolled`, `Dropout`) across the 4,424 records.*

**Interpretation:**
The target distribution exhibits notable class imbalance: **Graduate** is the majority outcome (**2,209** students, **49.93%**), whereas **Enrolled** is the smallest group (**794** students, **17.95%**). Because unadjusted classifiers tend to under-predict minority classes—especially `Enrolled`, which sits conceptually between `Dropout` and `Graduate`—using stratified splitting and `class_weight='balanced'` alongside Macro-averaged metrics is essential.

### 2.3 IQR Outlier Summary Table
Using the standard Tukey fence ($[Q_1 - 1.5 \times \text{IQR},\ Q_3 + 1.5 \times \text{IQR}]$) across all **36 numeric features**, **28** features exhibit non-zero outlier counts. The highest outlier counts occur in **Scholarship holder** (1099 / 24.84%), **Curricular units 2nd sem (grade)** (877 / 19.82%), **Curricular units 1st sem (grade)** (726 / 16.41%), **Previous qualification** (707 / 15.98%), **Curricular units 1st sem (credited)** (577 / 13.04%).

| Feature | Q1 | Q3 | IQR | Lower Bound | Upper Bound | Outlier Count | Outlier % |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Scholarship holder | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 1099 | 24.84% |
| Curricular units 2nd sem (grade) | 10.75 | 13.33 | 2.58 | 6.88 | 17.21 | 877 | 19.82% |
| Curricular units 1st sem (grade) | 11.00 | 13.40 | 2.40 | 7.40 | 17.00 | 726 | 16.41% |
| Previous qualification | 1.00 | 1.00 | 0.00 | 1.00 | 1.00 | 707 | 15.98% |
| Curricular units 1st sem (credited) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 577 | 13.04% |
| Application order | 1.00 | 2.00 | 1.00 | -0.50 | 3.50 | 541 | 12.23% |
| Curricular units 2nd sem (credited) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 530 | 11.98% |
| Tuition fees up to date | 1.00 | 1.00 | 0.00 | 1.00 | 1.00 | 528 | 11.93% |
| Marital Status | 1.00 | 1.00 | 0.00 | 1.00 | 1.00 | 505 | 11.42% |
| Debtor | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 503 | 11.37% |
| Daytime/evening attendance | 1.00 | 1.00 | 0.00 | 1.00 | 1.00 | 483 | 10.92% |
| Course | 9085.00 | 9556.00 | 471.00 | 8378.50 | 10262.50 | 442 | 9.99% |
| Age at enrollment | 19.00 | 25.00 | 6.00 | 10.00 | 34.00 | 441 | 9.97% |
| Curricular units 1st sem (enrolled) | 5.00 | 7.00 | 2.00 | 2.00 | 10.00 | 424 | 9.58% |
| Curricular units 2nd sem (enrolled) | 5.00 | 7.00 | 2.00 | 2.00 | 10.00 | 369 | 8.34% |
| Curricular units 1st sem (without evaluations) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 294 | 6.65% |
| Curricular units 2nd sem (without evaluations) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 282 | 6.37% |
| Mother's occupation | 4.00 | 9.00 | 5.00 | -3.50 | 16.50 | 182 | 4.11% |
| Curricular units 1st sem (approved) | 3.00 | 6.00 | 3.00 | -1.50 | 10.50 | 180 | 4.07% |
| Previous qualification (grade) | 125.00 | 140.00 | 15.00 | 102.50 | 162.50 | 179 | 4.05% |
| Father's occupation | 4.00 | 9.00 | 5.00 | -3.50 | 16.50 | 177 | 4.00% |
| Curricular units 1st sem (evaluations) | 6.00 | 10.00 | 4.00 | 0.00 | 16.00 | 158 | 3.57% |
| International | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 110 | 2.49% |
| Nacionality | 1.00 | 1.00 | 0.00 | 1.00 | 1.00 | 110 | 2.49% |
| Curricular units 2nd sem (evaluations) | 6.00 | 10.00 | 4.00 | 0.00 | 16.00 | 109 | 2.46% |
| Admission grade | 117.90 | 134.80 | 16.90 | 92.55 | 160.15 | 86 | 1.94% |
| Educational special needs | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 51 | 1.15% |
| Curricular units 2nd sem (approved) | 2.00 | 6.00 | 4.00 | -4.00 | 12.00 | 44 | 0.99% |
| Application mode | 1.00 | 39.00 | 38.00 | -56.00 | 96.00 | 0 | 0.00% |
| Displaced | 0.00 | 1.00 | 1.00 | -1.50 | 2.50 | 0 | 0.00% |
| Father's qualification | 3.00 | 37.00 | 34.00 | -48.00 | 88.00 | 0 | 0.00% |
| GDP | -1.70 | 1.79 | 3.49 | -6.94 | 7.03 | 0 | 0.00% |
| Gender | 0.00 | 1.00 | 1.00 | -1.50 | 2.50 | 0 | 0.00% |
| Inflation rate | 0.30 | 2.60 | 2.30 | -3.15 | 6.05 | 0 | 0.00% |
| Mother's qualification | 2.00 | 37.00 | 35.00 | -50.50 | 89.50 | 0 | 0.00% |
| Unemployment rate | 9.40 | 13.90 | 4.50 | 2.65 | 20.65 | 0 | 0.00% |

*Note: Several discrete/encoded socio-demographic indicators (e.g., binary flags or narrow-IQR categorical codes where $Q_1 = Q_3$) register every non-modal category as an IQR outlier mathematically; these represent valid minority categories rather than measurement errors and should be retained.*

---

## 3. Exploratory & Statistical Analysis

### 3.1 Semester Grades & Non-Parametric Kruskal-Wallis H-Test
Because `Curricular units 1st sem (grade)` contains a mass of zeros (including the **349** students with zero evaluations) and deviates from normality, a non-parametric **Kruskal-Wallis H-test** was conducted across the three `Target` groups.

| Test | Sample Size (n) | Groups (k) | H-Statistic | p-value | Eta-Squared (η²) | Effect Magnitude |
| --- | --- | --- | --- | --- | --- | --- |
| Kruskal-Wallis H-test (`Curricular units 1st sem (grade)` ~ `Target`) | 4,424 | 3 | 1094.2017 | 2.4953e-238 (< 0.0001) | 0.2470 | Large |

| Target Class | N | Median | IQR | Mean | Std Dev |
| --- | --- | --- | --- | --- | --- |
| Graduate | 2209 | 13.00 | 1.74 | 12.64 | 2.70 |
| Enrolled | 794 | 12.00 | 1.86 | 11.13 | 3.68 |
| Dropout | 1421 | 10.93 | 12.20 | 7.26 | 6.03 |

![Semester Grades Boxplots](../figures/semester_grades_boxplots.png)
*Figure 2: Distribution of 1st- and 2nd-semester curricular unit grades stratified by Target outcome.*

**Interpretation:**
The Kruskal-Wallis test reveals a highly significant difference in 1st-semester grades across outcomes ($H = 1094.20$, $p = 2.4953e-238 (< 0.0001)$) with a **large** effect size ($\eta^2 = 0.2470$). As shown in Figure 2, `Graduate` students cluster tightly around passing/high grades, `Enrolled` students display intermediate performance, and `Dropout` students exhibit a substantially lower median with a heavy concentration at zero—reflecting early disengagement or missed evaluations.

### 3.2 Tuition Compliance & Chi-Square Test of Independence
To evaluate the financial risk factor, a **Pearson Chi-Square test of independence** with **Cramér's V** was computed between `Tuition fees up to date` and `Target`.

| Test | Chi-Square (χ²) | df | p-value | Cramér's V | Association Strength |
| --- | --- | --- | --- | --- | --- |
| Chi-Square (`Tuition fees up to date` vs `Target`) | 823.5527 | 2 | 1.4716e-179 (< 0.0001) | 0.4315 | Strong |

| Tuition fees up to date | Graduate | Enrolled | Dropout | Total | Dropout Rate (%) |
| --- | --- | --- | --- | --- | --- |
| 0 | 29 | 42 | 457 | 528 | 86.55% |
| 1 | 2180 | 752 | 964 | 3896 | 24.74% |

**Interpretation:**
Tuition fee status has a statistically significant and **strong** association with student outcome ($\chi^2 = 823.55$, $\text{df} = 2$, $p = 1.4716e-179 (< 0.0001)$, Cramér's $V = 0.4315$). Students whose tuition fees are not up to date (`0`) experience a dramatically elevated dropout rate compared to those who remain current (`1`), underscoring financial distress as an immediate, actionable early-warning signal.

### 3.3 Correlation Structure (Pearson & Spearman Heatmaps)

![Pearson Correlation Heatmap](../figures/pearson_correlation_heatmap.png)
*Figure 3: Linear (Pearson) correlation matrix across numeric features.*

![Spearman Correlation Heatmap](../figures/spearman_correlation_heatmap.png)
*Figure 4: Monotonic (Spearman rank) correlation matrix across numeric features.*

**Top 5 Linear (Pearson) Feature Correlations:**
| Feature A | Feature B | Correlation |
| --- | --- | --- |
| Curricular units 1st sem (credited) | Curricular units 2nd sem (credited) | 0.9448 |
| Curricular units 1st sem (enrolled) | Curricular units 2nd sem (enrolled) | 0.9426 |
| Mother's occupation | Father's occupation | 0.9105 |
| Curricular units 1st sem (approved) | Curricular units 2nd sem (approved) | 0.9040 |
| Curricular units 1st sem (grade) | Curricular units 2nd sem (grade) | 0.8372 |

**Top 5 Monotonic (Spearman) Feature Correlations:**
| Feature A | Feature B | Correlation |
| --- | --- | --- |
| Nacionality | International | 0.9999 |
| Curricular units 1st sem (enrolled) | Curricular units 2nd sem (enrolled) | 0.9618 |
| Curricular units 1st sem (credited) | Curricular units 2nd sem (credited) | 0.9143 |
| Curricular units 1st sem (approved) | Curricular units 2nd sem (approved) | 0.8917 |
| Curricular units 1st sem (grade) | Curricular units 2nd sem (grade) | 0.7624 |

**Interpretation:**
Both Pearson and Spearman heatmaps highlight strong collinearity among sequential academic progress metrics across the 1st and 2nd semesters (enrolled, evaluated, approved units, and grades), as well as between macro-level or demographic pairs such as `Nationality` and `International`. Comparing Figures 3 and 4 shows that rank correlations (Spearman) remain consistently high even where zero-inflated grades introduce non-linearity, justifying the use of non-linear tree-based classifiers.

---

## 4. Predictive Modeling & Evaluation

Data was partitioned using an **80/20 stratified train-test split** (`random_state=42`), yielding **3,539 training** samples and **885 test** samples. A depth-constrained `DecisionTreeClassifier(max_depth=8, random_state=42)` baseline was compared against a class-balanced `RandomForestClassifier(n_estimators=200, max_depth=15, class_weight='balanced', random_state=42, n_jobs=-1)`.

### 4.1 Model Comparison on Hold-Out Test Set
| Model | Accuracy | Macro F1 | Macro Precision | Macro Recall |
| --- | --- | --- | --- | --- |
| Decision Tree (max_depth=8) | 0.7288 | 0.6636 | 0.6735 | 0.6583 |
| Random Forest (n_estimators=200, max_depth=15, balanced) | 0.7514 | 0.7070 | 0.7122 | 0.7112 |

### 4.2 Random Forest Per-Class Performance & Confusion Matrix
| Class | Precision | Recall | F1-Score | Support |
| --- | --- | --- | --- | --- |
| Graduate | 0.8397 | 0.8416 | 0.8407 | 442 |
| Enrolled | 0.4608 | 0.5912 | 0.5179 | 159 |
| Dropout | 0.8361 | 0.7007 | 0.7625 | 284 |

**Test-Set Confusion Matrix (Random Forest):**
| Actual \ Predicted | Pred: Graduate | Pred: Enrolled | Pred: Dropout |
| --- | --- | --- | --- |
| Graduate | 372 | 57 | 13 |
| Enrolled | 39 | 94 | 26 |
| Dropout | 32 | 53 | 199 |

![Random Forest Confusion Matrix](../figures/rf_confusion_matrix.png)
*Figure 5: Confusion matrix for the balanced Random Forest classifier on the 20% stratified test set.*

### 4.3 Top 10 Feature Importances (Random Forest)
| Rank | Feature | Importance |
| --- | --- | --- |
| 1 | Curricular units 2nd sem (approved) | 0.1329 |
| 2 | Curricular units 2nd sem (grade) | 0.0948 |
| 3 | Curricular units 1st sem (approved) | 0.0711 |
| 4 | Curricular units 1st sem (grade) | 0.0640 |
| 5 | Curricular units 2nd sem (evaluations) | 0.0474 |
| 6 | Admission grade | 0.0433 |
| 7 | Tuition fees up to date | 0.0429 |
| 8 | Age at enrollment | 0.0425 |
| 9 | Curricular units 1st sem (evaluations) | 0.0409 |
| 10 | Previous qualification (grade) | 0.0397 |

![Random Forest Top 10 Feature Importances](../figures/rf_top10_feature_importances.png)
*Figure 6: Top 10 most influential features ranked by Gini importance in the balanced Random Forest model.*

**Interpretation:**
The balanced Random Forest achieves **0.7514 Accuracy**, **0.7070 Macro F1**, **0.7122 Macro Precision**, and **0.7112 Macro Recall**, delivering stronger overall and class-balanced generalization than the single Decision Tree. As reflected in Figure 5, `Graduate` and `Dropout` are separated with high precision and recall, whereas most residual misclassifications involve the transitional `Enrolled` class. Figure 6 confirms that early academic throughput dominates prediction: the top three drivers are **Curricular units 2nd sem (approved)** (0.1329), **Curricular units 2nd sem (grade)** (0.0948), **Curricular units 1st sem (approved)** (0.0711), complemented by financial compliance (`Tuition fees up to date`) and admission/age characteristics.

---

## 5. AI Decision Log

Total logged interactions recorded in `data/ai_interaction_log.json`: **8**.

The 4-row AI Decision Log summary below captures the first four documented entries:

| # | timestamp | task_type | context | prompt | response |
| --- | --- | --- | --- | --- | --- |
| 1 | 2026-11-27T22:27:16 | Code Generation | code for app.py | Write the starter Streamlit code for src/app.py that loads data/student_dropout.csv using st.cache_data.Display st.metric cards for rows, features, missing values, andduplicates, count students wit... | [{"type": "text", "text": "Below is the starter code for `src/app.py`:\n\n```python\nfrom pathlib import Path\nimport pandas as pd\nimport streamlit as st\n\nst.set_page_config(\n    page_title=\"S... |
| 2 | 2026-11-27T22:45:11 | Code Generation | CSV at data/student_dropout.csv; 4424 rows, 36 features + Target (Dropout, Enrolled, Graduate). Exact columns: Age at enrollment, Admission grade, Curricular units 1st sem (evaluations), Curricular... | Write the starter Streamlit code for src/app.py using @st.cache_data to load data/student_dropout.csv. Display st.metric cards for rows, features, missing values, and duplicates, count students wit... | Below is the starter code for `src/app.py`.  ```python from pathlib import Path import pandas as pd import streamlit as st  DATA_PATH = Path("data/student_dropout.csv") TARGET_COL = "Target" EVAL_C... |
| 3 | 2026-11-27T23:01:09 | Visualization | DataFrame df loaded from data/student_dropout.csv with Target (Graduate, Dropout, Enrolled) and numeric columns: Age at enrollment, Admission grade, Curricular units 1st sem (approved), Curricular ... | Write Streamlit and  Seaborn code for Tab 2 (EDA) that displays descriptive statistics, a df.groupby('Target') table (mean, median, std), a Target class distribution bar chart, and side-by-side box... | ### Recommended Chart Types  1. **Target Class Distribution — Vertical Bar Chart (`sns.countplot`):**      Ideal for comparing discrete categorical frequencies (`Graduate`, `Dropout`, `Enrolled`) a... |
| 4 | 2026-11-28T18:55:18 | Code Generation | Streamlit app src/app.py with df loaded from data/student_dropout.csv. Columns: Target (Graduate, Enrolled, Dropout), Curricular units 1st sem (grade), Admission grade, Age at enrollment, Curricula... | Write Tab 3 (Statistical Analysis & Hypothesis Testing) for my Streamlit app using scipy.stats and seaborn. Include: (1) a Kruskal-Wallis H-test comparing Curricular units 1st sem (grade) across Dr... | ### Assumptions 1. **Execution Directory:** `src/app.py` is run from the project root (e.g., `streamlit run src/app.py`), so `data/student_dropout.csv` and `figures/` resolve relative to the root d... |

---

## 6. Final Conclusions & Recommendations

1. **Academic Throughput Is the Primary Signal:** Curricular units approved and grades earned in the 1st and 2nd semesters are the strongest predictors of final student status. Monitoring students who record zero evaluations (`Curricular units 1st sem (evaluations) == 0`, 349 students) or fail to pass initial units enables proactive academic advising before formal dropout occurs.
2. **Financial Intervention Matters:** The strong Chi-Square association between `Tuition fees up to date` and `Target` ($V = 0.4315$) demonstrates that tuition arrears are tightly coupled with attrition. Integrating bursar alerts with student-success outreach can target at-risk students early.
3. **Ensemble Modeling Improves Minority-Class Reliability:** Using a class-balanced Random Forest significantly improves discrimination across all three outcomes compared to a single Decision Tree, making it suitable for ranking intervention priority.
4. **Operational Focus on `Enrolled` Students:** Because `Enrolled` represents an active, undecided cohort whose metrics overlap with both `Dropout` and `Graduate`, threshold tuning or probability-based risk tiers should be used when deploying alerts.

---

## 7. Dataset Limitations

- **Single-Institution Scope & External Validity:** The dataset reflects records from a single higher-education institution in Portugal; socio-economic, macroeconomic, and course codes may not generalize directly to other educational systems without recalibration.
- **Post-Enrollment Feature Leakage for Early Prediction:** Models using 2nd-semester evaluations and approved units achieve high accuracy because they incorporate end-of-year academic outcomes; a strictly at-admission or end-of-1st-semester early-warning model should restrict features to enrollment and 1st-semester variables.
- **Pre-Encoded Categorical Variables:** Many demographic and academic fields are integer-encoded codes (e.g., `Course`, `Previous qualification`, parent occupations), which require the original code dictionary for granular policy interpretation and should not be treated as continuous ordinal scales in linear models.
- **Ambiguity of the `Enrolled` Class:** `Enrolled` captures students still in progress at the time of data collection rather than a terminal outcome, introducing inherent label overlap with future graduates and dropouts.
- **Lack of Psychosocial & Attendance Logs:** Qualitative factors such as mental health, LMS engagement, and class attendance are absent, bounding the ceiling of achievable Macro F1.
