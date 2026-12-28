# EdumentorAI

**AI-Based Smart Student Performance Prediction, Cohort Analytics, and Intelligent Mentoring System**

---

## Project Overview

EdumentorAI is an open-source, privacy-preserving educational analytics and student mentoring platform built on Python and Scikit-learn. It analyzes anonymized academic records to forecast final performance with uncertainty intervals, categorize academic support risk tiers, identify weak-area drivers, simulate actionable study-habit scenarios, and deliver offline, context-aware mentoring guidance and downloadable PDF summaries.

**Non-Diagnostic Advisory Scope:** All predictions, risk classifications, clustering profiles, and mentoring suggestions provided by EdumentorAI are intended strictly as academic support indicators for educators and students, not as formal psychological, medical, or clinical diagnoses.

---

## Key Capabilities

- **Automated Data Validation & Cleaning:** Ingests structured academic records with pre-upload schema auditing, range validation, duplicate detection, and automatic PII stripping using anonymized identifiers (`STU-XXXX`).
- **Predictive Modeling & Uncertainty Intervals:** Forecasts final percentage scores (`0–100%`) with estimator-based `± %` intervals and 3-tier academic risk classification (`On Track`, `Moderate Support`, `High Risk`) with class probabilities.
- **Cohort Analytics & Dynamic Filtering:** Multi-parameter cohort filtering, sudden-drop early warnings, K-Means learning profile segmentation, and checkpoint-based intervention tracking stored in local SQLite.
- **Privacy-Safe Peer Benchmarking & What-If Simulators:** Aggregate peer ranking without exposing peer identifiers, alongside Forward "What-If" sliders and Reverse Goal Path finding over realistic actionable study habits.
- **100% Offline AI Mentor Chatbot:** Local Scikit-learn NLP (`TfidfVectorizer` + `MultinomialNB` intent/tone classification and TF-IDF cosine similarity) paired with a faculty-managed guidance playbook and student metrics—requiring zero external APIs or network calls.
- **Automated PDF Reporting:** In-memory `FPDF2` generation with embedded Matplotlib charts for individual student reports, faculty student dossiers, and filtered cohort summaries.

---

## Tech Stack

All components run locally using 100% free, open-source tools:

- **Language & Runtime:** Python 3.x
- **Data Processing:** `pandas`, `numpy`
- **Visualization:** `matplotlib`, `seaborn`
- **Machine Learning & Offline NLP:** `scikit-learn`, `joblib`
- **Web Interface:** `streamlit`
- **Database:** Python standard library `sqlite3`
- **PDF Reporting:** `fpdf2`
- **Automated Testing:** `pytest`

---

## Setup & Run Commands (Fresh Clone)

Clone the repository, install dependencies in a virtual environment, and launch the Streamlit application:

```bash
pip install -r requirements.txt
streamlit run app.py
```

---

## Project Structure

```text
EdumentorAI/
├── .streamlit/
│   └── config.toml          # Minimalist light theme configuration
├── data/
│   ├── raw/                 # Official UCI dataset archive & license
│   └── processed/           # Sanitized canonical academic CSV
├── models/                  # Trained Scikit-learn pipelines & evaluation metrics
├── notebooks/               # Exploratory data analysis & model training notebook
├── src/                     # Core data pipeline, ML, analytics, mentor NLP & PDF modules
├── tests/                   # Automated pytest verification suite
├── views/                   # Role-gated Streamlit UI views
├── app.py                   # Streamlit web application entry point
├── requirements.txt         # Minimal open-source Python dependencies
└── README.md                # Project documentation and attribution
```

---

## Dataset Attribution

> Dataset: Student Performance by Paulo Cortez (2008), UCI Machine Learning Repository (https://doi.org/10.24432/C5TG7T), licensed under Creative Commons Attribution 4.0 International (CC BY 4.0, https://creativecommons.org/licenses/by/4.0/).
> Modifications: Sensitive personal/demographic attributes were removed; the UCI Portuguese language cohort (student-por.csv) was labeled as "Language (Portuguese)" for interface clarity; period grades (G1, G2, G3) were scaled from 0-20 to 0-100%; attendance_pct, engineered learning metrics, and academic risk tiers were derived for educational analytics.
