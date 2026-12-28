"""Data acquisition, sanitization, and summary statistics for EdumentorAI."""

from __future__ import annotations

import io
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import (
    ALLOWED_COURSES,
    DATA_PROCESSED_DIR,
    DATA_RAW_DIR,
    DATASET_ATTRIBUTION_TEXT,
    RAW_14_FEATURES,
    RISK_THRESHOLDS,
    UCI_BINARY_COLS,
    UCI_CLEAN_CSV_PATH,
    UCI_DATASET_URL,
    UCI_LICENSE_PATH,
    UCI_RAW_ZIP_PATH,
    UCI_SENSITIVE_DEMOGRAPHIC_COLS,
)


def classify_risk_tier(final_score: float) -> str:
    """Map a 0-100 percentage score to one of the three academic risk tiers."""
    score = float(final_score)
    if score < RISK_THRESHOLDS["high_risk_max"]:
        return "High Risk"
    if score < RISK_THRESHOLDS["moderate_max"]:
        return "Moderate Support"
    return "On Track"


def write_dataset_license(license_path: Path = UCI_LICENSE_PATH) -> Path:
    """Write the mandatory CC BY 4.0 attribution and modification note."""
    license_path.parent.mkdir(parents=True, exist_ok=True)
    license_content = (
        "UCI Machine Learning Repository — Student Performance Dataset (ID 320)\n"
        "=====================================================================\n\n"
        f"{DATASET_ATTRIBUTION_TEXT}\n"
    )
    license_path.write_text(license_content, encoding="utf-8")
    return license_path


def _extract_uci_course_frames(zip_path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read student-mat.csv and student-por.csv from outer or nested ZIP archive."""
    with zipfile.ZipFile(zip_path, "r") as outer_zip:
        outer_names = outer_zip.namelist()
        mat_bytes: bytes | None = None
        por_bytes: bytes | None = None

        for name in outer_names:
            lower = name.lower()
            if lower.endswith("student-mat.csv"):
                mat_bytes = outer_zip.read(name)
            elif lower.endswith("student-por.csv"):
                por_bytes = outer_zip.read(name)

        if mat_bytes is None or por_bytes is None:
            nested_zip_names = [n for n in outer_names if n.lower().endswith(".zip")]
            for nested_name in nested_zip_names:
                nested_bytes = outer_zip.read(nested_name)
                with zipfile.ZipFile(io.BytesIO(nested_bytes), "r") as inner_zip:
                    for inner_name in inner_zip.namelist():
                        inner_lower = inner_name.lower()
                        if inner_lower.endswith("student-mat.csv"):
                            mat_bytes = inner_zip.read(inner_name)
                        elif inner_lower.endswith("student-por.csv"):
                            por_bytes = inner_zip.read(inner_name)

        if mat_bytes is None or por_bytes is None:
            raise FileNotFoundError(
                "Could not locate student-mat.csv and student-por.csv inside UCI archive."
            )

    mat_df = pd.read_csv(io.BytesIO(mat_bytes), sep=";")
    por_df = pd.read_csv(io.BytesIO(por_bytes), sep=";")
    return mat_df, por_df


def _map_yes_no_series(series: pd.Series, col_name: str) -> pd.Series:
    """Strictly convert UCI 'yes'/'no' string flags to integer 1/0."""
    normalized = series.astype(str).str.strip().str.lower()
    unexpected = set(normalized.unique()) - {"yes", "no"}
    if unexpected:
        raise ValueError(
            f"Unexpected values in binary column '{col_name}': {sorted(unexpected)}"
        )
    return normalized.map({"yes": 1, "no": 0}).astype(int)


def download_and_prepare_uci_dataset(
    force: bool = False, force_download: bool = False
) -> pd.DataFrame:
    """Download, de-identify, scale, and persist the canonical UCI-320 dataset."""
    DATA_RAW_DIR.mkdir(parents=True, exist_ok=True)
    DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    write_dataset_license(UCI_LICENSE_PATH)

    if not force and UCI_CLEAN_CSV_PATH.exists():
        cached_df = pd.read_csv(UCI_CLEAN_CSV_PATH)
        expected_cols = ["student_id"] + RAW_14_FEATURES + ["final_score", "risk_tier"]
        if (
            list(cached_df.columns) == expected_cols
            and len(cached_df) == 1044
            and int(cached_df.isna().sum().sum()) == 0
            and set(cached_df["course"].unique()) == set(ALLOWED_COURSES)
        ):
            return cached_df

    if force_download or not UCI_RAW_ZIP_PATH.exists():
        request = urllib.request.Request(
            UCI_DATASET_URL,
            headers={"User-Agent": "EdumentorAI-DataFetcher/1.0"},
        )
        with urllib.request.urlopen(request, timeout=30) as response:
            UCI_RAW_ZIP_PATH.write_bytes(response.read())

    mat_df, por_df = _extract_uci_course_frames(UCI_RAW_ZIP_PATH)

    mat_df = mat_df.copy()
    mat_df["student_id"] = [f"STU-{1001 + i}" for i in range(len(mat_df))]
    mat_df["course"] = "Mathematics"

    por_df = por_df.copy()
    por_start = 1001 + len(mat_df)
    por_df["student_id"] = [f"STU-{por_start + i}" for i in range(len(por_df))]
    por_df["course"] = "Language (Portuguese)"

    combined_df = pd.concat([mat_df, por_df], ignore_index=True)

    # Immediately drop all 19 sensitive demographic attributes.
    combined_df = combined_df.drop(columns=UCI_SENSITIVE_DEMOGRAPHIC_COLS, errors="raise")

    for binary_col in UCI_BINARY_COLS:
        combined_df[binary_col] = _map_yes_no_series(combined_df[binary_col], binary_col)

    clean_df = pd.DataFrame(
        {
            "student_id": combined_df["student_id"].astype(str),
            "course": combined_df["course"].astype(str),
            "period1_score": np.round(combined_df["G1"].astype(float) * 5.0, 2),
            "period2_score": np.round(combined_df["G2"].astype(float) * 5.0, 2),
            "absences": combined_df["absences"].astype(int),
            "study_hours_band": combined_df["studytime"].astype(int),
            "prior_backlogs": combined_df["failures"].astype(int),
            "school_support": combined_df["schoolsup"].astype(int),
            "family_support": combined_df["famsup"].astype(int),
            "paid_tutoring": combined_df["paid"].astype(int),
            "extracurricular_activities": combined_df["activities"].astype(int),
            "higher_edu_goal": combined_df["higher"].astype(int),
            "internet_access": combined_df["internet"].astype(int),
            "commute_time_band": combined_df["traveltime"].astype(int),
            "freetime_rating": combined_df["freetime"].astype(int),
            "final_score": np.round(combined_df["G3"].astype(float) * 5.0, 2),
        }
    )
    clean_df["risk_tier"] = clean_df["final_score"].apply(classify_risk_tier)

    ordered_cols = ["student_id"] + RAW_14_FEATURES + ["final_score", "risk_tier"]
    clean_df = clean_df[ordered_cols]

    if int(clean_df.isna().sum().sum()) != 0:
        raise ValueError("Cleaned UCI dataset contains unexpected missing values.")

    clean_df.to_csv(UCI_CLEAN_CSV_PATH, index=False)
    return clean_df


def compute_summary_statistics(df: pd.DataFrame) -> dict:
    """Compute overall and course-wise descriptive statistics using Pandas and NumPy."""
    if df.empty:
        return {
            "total_students": 0,
            "missing_values": 0,
            "course_counts": {},
            "risk_tier_counts": {},
            "numeric_summary": pd.DataFrame(),
            "course_summary": pd.DataFrame(),
        }

    numeric_cols = [
        c
        for c in [
            "period1_score",
            "period2_score",
            "final_score",
            "absences",
            "study_hours_band",
            "prior_backlogs",
            "freetime_rating",
        ]
        if c in df.columns
    ]

    summary_rows: list[dict] = []
    for col in numeric_cols:
        arr = df[col].to_numpy(dtype=float)
        summary_rows.append(
            {
                "feature": col,
                "mean": round(float(np.mean(arr)), 2),
                "median": round(float(np.median(arr)), 2),
                "std": round(float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0, 2),
                "min": round(float(np.min(arr)), 2),
                "max": round(float(np.max(arr)), 2),
            }
        )
    numeric_summary_df = pd.DataFrame(summary_rows)

    course_rows: list[dict] = []
    if "course" in df.columns:
        for course_name, grp in df.groupby("course", sort=True):
            row = {
                "course": str(course_name),
                "student_count": int(len(grp)),
                "mean_period1": round(float(grp["period1_score"].mean()), 2),
                "mean_period2": round(float(grp["period2_score"].mean()), 2),
                "mean_final_score": round(float(grp["final_score"].mean()), 2),
                "median_final_score": round(float(grp["final_score"].median()), 2),
                "mean_absences": round(float(grp["absences"].mean()), 2),
            }
            if "risk_tier" in grp.columns:
                high_count = int((grp["risk_tier"] == "High Risk").sum())
                row["high_risk_count"] = high_count
                row["high_risk_pct"] = round(100.0 * high_count / len(grp), 1)
            course_rows.append(row)
    course_summary_df = pd.DataFrame(course_rows)

    course_counts = (
        {str(k): int(v) for k, v in df["course"].value_counts().to_dict().items()}
        if "course" in df.columns
        else {}
    )
    risk_counts = (
        {str(k): int(v) for k, v in df["risk_tier"].value_counts().to_dict().items()}
        if "risk_tier" in df.columns
        else {}
    )

    return {
        "total_students": int(len(df)),
        "missing_values": int(df.isna().sum().sum()),
        "course_counts": course_counts,
        "risk_tier_counts": risk_counts,
        "numeric_summary": numeric_summary_df,
        "course_summary": course_summary_df,
    }
