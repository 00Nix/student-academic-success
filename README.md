# student-academic-success

# Predicting Student Dropout and Academic Success

## Project Objective
Predict whether a student will **drop out, remain enrolled, or gradute** using enrollment information, first/second academic performance, socio-economic factors, so that insitutions can target tutoring and counseling at at-risk students early.

## Dataset
- **Name:** Predict Students' Dropout and Academic Success
- **Source:** https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success
- 4,424 students, 36 feature columns & 1 label(`Target`: Droput / Enrolled / Graduate); one Portuguese institution.

## Dashboard Overview
The Streamlit application (`src/app.py`) organizes the workflow into six tabs:
1. **Tab 1: Dataset Overview & Cleaning** - Dataset dimensions, missing/duplicate checks, zero-evaluation audit (`Curricular units 1st sem (evaluations)`), and a non-destructive 1.5 × IQR outlier summary table.
2. **Tab 2: Exploratory Data Analysis (EDA)** — Descriptive statistics, outcome-grouped summaries, target class distribution chart, and side-by-side 1st vs. 2nd semester grade boxplots.
3. **Tab 3: Statistical Analysis & Hypothesis Testing** — Kruskal-Wallis H-test (with $\eta^2$ effect size and 95% bootstrap CIs), Chi-Square test of independence on `Tuition fees up to date` (with Cramér's $V$), and Pearson/Spearman correlation heatmaps.
4. **Tab 4: Machine Learning Results** — 80/20 stratified train-test split comparing a baseline Decision Tree (`max_depth=8`) against a class-balanced Random Forest (`n_estimators=200`, `max_depth=15`, `class_weight="balanced"`), with Accuracy, Macro F1/Precision/Recall, confusion matrix, and top-10 feature importances.
5. **Tab 5: Final Conclusions** — Executive summary of findings across EDA, statistical tests, and modeling, along with key dataset limitations.
6. **Tab 6: AI-Assisted Analysis & Decision Log** — Interactive Gemini (`gemini-4-hydrogen`) assistant powered by LangChain, a structured AI Decision Log, and a viewer for `data/ai_interaction_log.json`.  

## Project structure
```
student-academic-success/
    data/
        student_dropout.csv
        ai_interaction_log.json
    figures/
        pearson_correlation_heatmap.png
        rf_confusion_matrix.png
        rf_top10_feature_importances.png
        semester_grades_boxplots.png
        spearman_correlation_heatmap.png
        target_class_distribution.png
    report/
        final_report.md
    src/
        ai_langchain.py
        app.py
        data_pipeline.py
        generate_report.py
    README.md
    requirements.txt 
```

## Running the code

### 1. Clone the Repository
```bash
git clone https://github.com/00Nix/student-academic-success.git 
cd student-academic-success
```

### 2. Create a Virtual Environment & Install Dependencies
```bash
python -m venv venv
# On Windows:
venv\Scripts\activate
# On macOS/Linux:
source venv/bin/activate

pip install -r requirements.txt
```

### 3. Configute the LLM API KEY
Create a `.env` file in the project root and add your API key:
```env
GOOGLE_API_KEY=your_api_key_here
# or if your using OpenAI:
# OPENAI_API_KEY=your_api_key_here
```

## 4. Launch the Streamlit Application
```bash
streamlit run src/app.py
```
## 5. Generate Final Report
```bash
python src/generate_report.py
