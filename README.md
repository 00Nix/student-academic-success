# student-academic-success

# Predicting Student Dropout and Academic Success

## Project Objective
Predict whether a student will **drop out, remain enrolled, or gradute** using enrollment information, first/second academic performance, socio-economic factors, so that insitutions can target tutoring and counseling at at-risk students early.

## Dataset
- **Name:** Predict Students' Dropout and Academic Success
- **Source:** https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success
- 4,424 students, 36 feature columns & 1 label(`Target`: Droput / Enrolled / Graduate); one Portuguese institution.

## Project structure
```
data/
src/
    app.py
figures/
report/ 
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
