"""Main Streamlit entry point for EdumentorAI."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.charts import (
    plot_course_risk_breakdown,
    plot_course_score_comparison,
    plot_risk_tier_breakdown,
)
from src.config import APP_SUBTITLE, APP_TITLE, DATASET_ATTRIBUTION_TEXT, UI_COLORS
from src.data_pipeline import (
    compute_summary_statistics,
    download_and_prepare_uci_dataset,
)


@st.cache_data(show_spinner="Loading sanitized UCI-320 student dataset...")
def load_canonical_dataset():
    """Load and cache the de-identified UCI-320 student dataset."""
    return download_and_prepare_uci_dataset(force=False)


def main() -> None:
    """Render the EdumentorAI cohort overview dashboard."""
    st.set_page_config(
        page_title=APP_TITLE,
        layout="wide",
        initial_sidebar_state="collapsed",
    )

    st.markdown(
        f"""
        <div style="border-bottom: 1px solid #E2E8F0; padding-bottom: 0.75rem; margin-bottom: 1.25rem;">
            <h1 style="margin: 0; color: {UI_COLORS['text_primary']}; font-size: 1.85rem;">{APP_TITLE}</h1>
            <p style="margin: 0.25rem 0 0 0; color: {UI_COLORS['text_muted']}; font-size: 0.98rem;">
                {APP_SUBTITLE}
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    df = load_canonical_dataset()

    filter_col, _ = st.columns([1, 3])
    with filter_col:
        selected_course = st.selectbox(
            "Filter Course View",
            options=["All Courses", "Mathematics", "Language (Portuguese)"],
            index=0,
        )

    filtered_df = (
        df if selected_course == "All Courses" else df[df["course"] == selected_course].copy()
    )
    stats = compute_summary_statistics(filtered_df)

    # Maximum 4 KPI metrics per row for uncluttered readability.
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total Students", f"{stats['total_students']:,}")
    k2.metric("Mathematics Cohort", f"{stats['course_counts'].get('Mathematics', 0):,}")
    k3.metric(
        "Language (Portuguese)",
        f"{stats['course_counts'].get('Language (Portuguese)', 0):,}",
    )
    mean_final = (
        float(filtered_df["final_score"].mean()) if not filtered_df.empty else 0.0
    )
    k4.metric("Mean Final Score", f"{mean_final:.1f}%")

    st.subheader("Course-Wise Performance & Risk Overview")
    chart_left, chart_right = st.columns(2)
    with chart_left:
        st.pyplot(plot_course_score_comparison(filtered_df), width="stretch")
    with chart_right:
        if selected_course == "All Courses":
            st.pyplot(plot_course_risk_breakdown(filtered_df), width="stretch")
        else:
            st.pyplot(plot_risk_tier_breakdown(filtered_df), width="stretch")

    st.subheader("Summary Statistics")
    tab_course, tab_numeric, tab_sample = st.tabs(
        ["Course Summary", "Feature Summary", "Anonymized Records Preview"]
    )
    with tab_course:
        st.dataframe(stats["course_summary"], width="stretch", hide_index=True)
    with tab_numeric:
        st.dataframe(stats["numeric_summary"], width="stretch", hide_index=True)
    with tab_sample:
        st.caption(
            "Displaying anonymized student identifiers (`STU-XXXX`) and the 14 authentic "
            "academic features (all sensitive demographic attributes removed)."
        )
        st.dataframe(filtered_df.head(20), width="stretch", hide_index=True)

    st.divider()
    st.caption(
        "Advisory Scope: Academic indicators are intended for educational support only "
        "and are not diagnostic assessments."
    )
    st.caption(DATASET_ATTRIBUTION_TEXT)


if __name__ == "__main__":
    main()
