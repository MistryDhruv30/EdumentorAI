"""Week 1 verification suite for configuration, UCI-320 ingestion, stats, charts, and app."""

from __future__ import annotations

import io
import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from streamlit.testing.v1 import AppTest

from src import config
from src.charts import (
    plot_course_risk_breakdown,
    plot_course_score_comparison,
    plot_risk_tier_breakdown,
)
from src.data_pipeline import (
    _extract_uci_course_frames,
    _map_yes_no_series,
    classify_risk_tier,
    compute_summary_statistics,
    download_and_prepare_uci_dataset,
)


def test_config_exports_and_relative_paths() -> None:
    """Verify required config exports and relative path anchoring."""
    assert config.PROJECT_ROOT.is_dir()
    assert (config.PROJECT_ROOT / "app.py").is_file()
    assert config.DATA_RAW_DIR == config.PROJECT_ROOT / "data" / "raw"
    assert config.DATA_PROCESSED_DIR == config.PROJECT_ROOT / "data" / "processed"
    assert config.DB_PATH == config.PROJECT_ROOT / "data" / "student_analytics.db"
    assert config.MODELS_DIR == config.PROJECT_ROOT / "models"

    assert config.ALLOWED_COURSES == ("Mathematics", "Language (Portuguese)")
    assert len(config.RAW_14_FEATURES) == 14
    assert len(config.ENGINEERED_FEATURES) == 6
    assert len(config.MODEL_FEATURE_COLS) == 20
    assert len(config.UCI_SENSITIVE_DEMOGRAPHIC_COLS) == 19

    for forbidden_col in ("student_id", "final_score", "risk_tier", "cluster_label"):
        assert forbidden_col not in config.MODEL_FEATURE_COLS


def test_uci_dataset_integrity_and_zero_pii() -> None:
    """Verify UCI-320 cleaned CSV holds 1,044 real rows with zero PII or missing values."""
    df = download_and_prepare_uci_dataset(force=False)
    assert len(df) == 1044
    assert int(df.isna().sum().sum()) == 0

    expected_cols = ["student_id"] + config.RAW_14_FEATURES + ["final_score", "risk_tier"]
    assert list(df.columns) == expected_cols

    # Verify deterministic anonymized student IDs and course counts.
    assert df["student_id"].iloc[0] == "STU-1001"
    assert df["student_id"].iloc[394] == "STU-1395"
    assert df["student_id"].iloc[395] == "STU-1396"
    assert df["student_id"].iloc[-1] == "STU-2044"
    assert df["student_id"].is_unique
    assert (df["course"] == "Mathematics").sum() == 395
    assert (df["course"] == "Language (Portuguese)").sum() == 649
    assert (df["course"] == "Portuguese").sum() == 0
    assert set(df["course"].unique()) == {"Mathematics", "Language (Portuguese)"}

    # Ensure none of the 19 sensitive demographic columns survive.
    leaked_cols = set(config.UCI_SENSITIVE_DEMOGRAPHIC_COLS).intersection(df.columns)
    assert not leaked_cols

    # Validate feature ranges.
    for col, bounds in config.FEATURE_RANGES.items():
        if col == "course":
            assert set(df[col].unique()) == set(bounds)
        else:
            low, high = bounds
            assert df[col].min() >= low
            assert df[col].max() <= high

    assert df["final_score"].min() >= 0.0
    assert df["final_score"].max() <= 100.0
    assert set(df["risk_tier"].unique()) == {"High Risk", "Moderate Support", "On Track"}


def test_nested_uci_zip_extraction_offline() -> None:
    """Verify raw archive extracts both course CSVs offline without network calls."""
    assert config.UCI_RAW_ZIP_PATH.is_file()
    mat_df, por_df = _extract_uci_course_frames(config.UCI_RAW_ZIP_PATH)
    assert len(mat_df) == 395
    assert len(por_df) == 649


def test_cc_by_attribution_files() -> None:
    """Verify CC BY 4.0 attribution exists verbatim in LICENSE.txt and README.md."""
    assert config.UCI_LICENSE_PATH.is_file()
    license_text = config.UCI_LICENSE_PATH.read_text(encoding="utf-8")
    readme_text = (config.PROJECT_ROOT / "README.md").read_text(encoding="utf-8")

    expected_mod_fragment = (
        'the UCI Portuguese language cohort (student-por.csv) was labeled as '
        '"Language (Portuguese)" for interface clarity'
    )
    assert expected_mod_fragment in config.DATASET_ATTRIBUTION_TEXT

    for text in (license_text, readme_text):
        normalized = text.replace("\r\n", "\n").replace("\n> ", "\n")
        for line in config.DATASET_ATTRIBUTION_TEXT.splitlines():
            assert line in normalized
        assert expected_mod_fragment in normalized


def test_risk_tier_boundaries_and_binary_validation() -> None:
    """Verify risk tier cutoffs and strict binary flag error handling."""
    assert classify_risk_tier(0.0) == "High Risk"
    assert classify_risk_tier(49.99) == "High Risk"
    assert classify_risk_tier(50.0) == "Moderate Support"
    assert classify_risk_tier(69.99) == "Moderate Support"
    assert classify_risk_tier(70.0) == "On Track"
    assert classify_risk_tier(100.0) == "On Track"

    mapped = _map_yes_no_series(pd.Series(["yes", "no", "YES"]), "schoolsup")
    assert mapped.tolist() == [1, 0, 1]

    with pytest.raises(ValueError):
        _map_yes_no_series(pd.Series(["yes", "maybe"]), "schoolsup")


def test_summary_statistics_normal_and_empty() -> None:
    """Verify summary statistics computation on full and empty DataFrames."""
    df = download_and_prepare_uci_dataset(force=False)
    stats = compute_summary_statistics(df)
    assert stats["total_students"] == 1044
    assert stats["missing_values"] == 0
    assert stats["course_counts"] == {"Language (Portuguese)": 649, "Mathematics": 395}
    assert sum(stats["risk_tier_counts"].values()) == 1044
    assert len(stats["numeric_summary"]) == 7
    assert len(stats["course_summary"]) == 2

    empty_stats = compute_summary_statistics(df.iloc[0:0])
    assert empty_stats["total_students"] == 0
    assert empty_stats["course_counts"] == {}
    assert empty_stats["numeric_summary"].empty
    assert empty_stats["course_summary"].empty


def test_course_charts_render_and_leave_clean_pyplot_state() -> None:
    """Verify all Week 1 charts render valid PNG bytes without leaking pyplot figures."""
    df = download_and_prepare_uci_dataset(force=False)
    empty_df = df.iloc[0:0]

    for chart_fn in (
        plot_course_score_comparison,
        plot_course_risk_breakdown,
        plot_risk_tier_breakdown,
    ):
        for sample_df in (df, empty_df):
            fig = chart_fn(sample_df)
            assert isinstance(fig, Figure)
            FigureCanvasAgg(fig).draw()
            buf = io.BytesIO()
            fig.savefig(buf, format="png")
            assert len(buf.getvalue()) > 2000

    # Verify "Language (Portuguese)" labels fit cleanly without clipping or overlap.
    score_fig = plot_course_score_comparison(df)
    risk_fig = plot_course_risk_breakdown(df)
    for fig in (score_fig, risk_fig):
        FigureCanvasAgg(fig).draw()
        renderer = fig.canvas.get_renderer()
        assert fig.axes[0].title.get_window_extent(renderer).y1 <= fig.bbox.y1
    ticks = risk_fig.axes[0].get_xticklabels()
    risk_renderer = risk_fig.canvas.get_renderer()
    b0, b1 = [t.get_window_extent(renderer=risk_renderer) for t in ticks]
    assert not b0.overlaps(b1)
    assert b0.x0 >= risk_fig.bbox.x0 and b1.x1 <= risk_fig.bbox.x1

    assert len(plt.get_fignums()) == 0


def test_streamlit_app_smoke_and_course_filter() -> None:
    """Verify app.py starts cleanly and handles course filter switching."""
    app_test = AppTest.from_file(str(config.PROJECT_ROOT / "app.py"))
    app_test.run(timeout=20)
    assert not app_test.exception
    assert len(app_test.metric) == 4
    assert app_test.metric[0].value == "1,044"

    app_test.selectbox[0].select("Mathematics").run(timeout=20)
    assert not app_test.exception
    assert app_test.metric[0].value == "395"

    app_test.selectbox[0].select("Language (Portuguese)").run(timeout=20)
    assert not app_test.exception
    assert app_test.metric[0].value == "649"


def test_notebook_structure_and_execution() -> None:
    """Verify Part 1 Jupyter notebook is valid nbformat 4 and executes cleanly."""
    nb_path = config.PROJECT_ROOT / "notebooks" / "01_eda_and_model_training.ipynb"
    assert nb_path.is_file()
    nb_data = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb_data["nbformat"] == 4
    code_cells = [c for c in nb_data["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) >= 4

    namespace: dict = {"display": lambda obj: None}
    for cell in code_cells:
        exec("".join(cell["source"]), namespace)
    assert "df" in namespace and len(namespace["df"]) == 1044


def test_tracked_files_clean_of_local_paths_and_ai_mentions() -> None:
    """Verify tracked repository files contain no local absolute paths or AI-build terms."""
    tracked_candidates: list[Path] = [
        config.PROJECT_ROOT / "app.py",
        config.PROJECT_ROOT / "README.md",
        config.PROJECT_ROOT / "requirements.txt",
        config.PROJECT_ROOT / ".streamlit" / "config.toml",
        config.PROJECT_ROOT / "notebooks" / "01_eda_and_model_training.ipynb",
    ]
    for folder in ("src", "views", "tests"):
        tracked_candidates.extend((config.PROJECT_ROOT / folder).glob("*.py"))

    forbidden_patterns = [
        r"(?i)" + "anti" + "gravity",
        r"\." + "ai_" + "local",
        r"(?i)C:\\\\" + "Users" + r"\\\\",
        r"(?i)E:\\\\" + "8th" + " sem",
        r"(?i)ai[-_ ]prompt",
    ]
    for file_path in tracked_candidates:
        content = file_path.read_text(encoding="utf-8")
        for pattern in forbidden_patterns:
            assert not re.search(pattern, content), (
                f"Forbidden pattern '{pattern}' found in {file_path.name}"
            )
