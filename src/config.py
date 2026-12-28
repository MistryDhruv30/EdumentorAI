"""Central configuration constants and relative paths for EdumentorAI."""

from pathlib import Path

# Anchored to repository root for clean-clone portability across environments.
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DATA_RAW_DIR: Path = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED_DIR: Path = PROJECT_ROOT / "data" / "processed"
DB_PATH: Path = PROJECT_ROOT / "data" / "student_analytics.db"
MODELS_DIR: Path = PROJECT_ROOT / "models"

APP_TITLE: str = "EdumentorAI"
APP_SUBTITLE: str = (
    "AI-Based Smart Student Performance Prediction, Cohort Analytics, "
    "and Intelligent Mentoring System"
)
RANDOM_STATE: int = 42

UCI_DATASET_URL: str = (
    "https://archive.ics.uci.edu/static/public/320/student+performance.zip"
)
UCI_RAW_ZIP_PATH: Path = DATA_RAW_DIR / "student+performance.zip"
UCI_LICENSE_PATH: Path = DATA_RAW_DIR / "LICENSE.txt"
UCI_CLEAN_CSV_PATH: Path = DATA_PROCESSED_DIR / "uci_student_clean.csv"

RAW_14_FEATURES: list[str] = [
    "course",
    "period1_score",
    "period2_score",
    "absences",
    "study_hours_band",
    "prior_backlogs",
    "school_support",
    "family_support",
    "paid_tutoring",
    "extracurricular_activities",
    "higher_edu_goal",
    "internet_access",
    "commute_time_band",
    "freetime_rating",
]

ENGINEERED_FEATURES: list[str] = [
    "attendance_pct",
    "internal_avg",
    "exam_trend_delta",
    "sudden_drop_flag",
    "study_efficiency_ratio",
    "burnout_efficiency_flag",
]

# Pre-final features only: excludes student_id, final_score, risk_tier, and cluster_label.
MODEL_FEATURE_COLS: list[str] = RAW_14_FEATURES + ENGINEERED_FEATURES

ALLOWED_COURSES: tuple[str, ...] = ("Mathematics", "Language (Portuguese)")

FEATURE_RANGES: dict[str, tuple[float | int | str, ...]] = {
    "course": ALLOWED_COURSES,
    "period1_score": (0.0, 100.0),
    "period2_score": (0.0, 100.0),
    "absences": (0, 93),
    "study_hours_band": (1, 4),
    "prior_backlogs": (0, 3),
    "school_support": (0, 1),
    "family_support": (0, 1),
    "paid_tutoring": (0, 1),
    "extracurricular_activities": (0, 1),
    "higher_edu_goal": (0, 1),
    "internet_access": (0, 1),
    "commute_time_band": (1, 4),
    "freetime_rating": (1, 5),
}

UCI_SENSITIVE_DEMOGRAPHIC_COLS: list[str] = [
    "school",
    "sex",
    "age",
    "address",
    "famsize",
    "Pstatus",
    "Medu",
    "Fedu",
    "Mjob",
    "Fjob",
    "reason",
    "guardian",
    "nursery",
    "romantic",
    "famrel",
    "goout",
    "Dalc",
    "Walc",
    "health",
]

ACCIDENTAL_PII_COLS: list[str] = [
    "name",
    "student_name",
    "full_name",
    "first_name",
    "last_name",
    "email",
    "email_address",
    "phone",
    "phone_number",
    "mobile",
    "dob",
    "date_of_birth",
    "ssn",
    "aadhaar",
    "home_address",
]

PROHIBITED_PII_COLS: list[str] = list(
    dict.fromkeys(UCI_SENSITIVE_DEMOGRAPHIC_COLS + ACCIDENTAL_PII_COLS)
)

UCI_BINARY_COLS: list[str] = [
    "schoolsup",
    "famsup",
    "paid",
    "activities",
    "higher",
    "internet",
]

RISK_THRESHOLDS: dict[str, float] = {
    "high_risk_max": 50.0,
    "moderate_max": 70.0,
    "on_track_min": 70.0,
}

STUDY_BAND_HOURS: dict[int, float] = {
    1: 1.5,
    2: 3.5,
    3: 7.5,
    4: 12.0,
}

TRIGGER_FACTORS: list[str] = [
    "low_attendance",
    "low_period2",
    "low_study_hours",
    "high_backlogs",
    "low_study_efficiency",
    "sudden_drop",
    "peer_ranking",
    "general_study",
]

UI_COLORS: dict[str, str] = {
    "primary": "#0F766E",
    "background": "#FFFFFF",
    "secondary_surface": "#F8FAFC",
    "text_primary": "#1E293B",
    "text_muted": "#64748B",
    "on_track": "#15803D",
    "moderate_support": "#D97706",
    "high_risk": "#DC2626",
    "course_math": "#0F766E",
    "course_por": "#334155",
}

DATASET_ATTRIBUTION_TEXT: str = (
    "Dataset: Student Performance by Paulo Cortez (2008), UCI Machine Learning Repository "
    "(https://doi.org/10.24432/C5TG7T), licensed under Creative Commons Attribution 4.0 "
    "International (CC BY 4.0, https://creativecommons.org/licenses/by/4.0/).\n"
    "Modifications: Sensitive personal/demographic attributes were removed; the UCI "
    'Portuguese language cohort (student-por.csv) was labeled as "Language (Portuguese)" '
    "for interface clarity; period grades (G1, G2, G3) were scaled from 0-20 to 0-100%; "
    "attendance_pct, engineered learning metrics, and academic risk tiers were derived for "
    "educational analytics."
)
