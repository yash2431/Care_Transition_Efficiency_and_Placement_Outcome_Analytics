import os
import streamlit as st
import pandas as pd


from components.pipeline_visualization import (
    render_pipeline_visualization
)

from components.efficiency_panels import (
    render_efficiency_panels
)

from components.bottleneck_charts import (
    render_bottleneck_charts
)

from components.outcome_trends import (
    render_outcome_trends
)


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------
st.set_page_config(
    page_title="Care Transition Analytics",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)


# --------------------------------------------------
# PROJECT CONFIGURATION
# --------------------------------------------------
PROCESSED_DIR = "venv/data/processed"
REPORT_DIR = "venv/outputs/reports"

FILES = {
    "cleaned": os.path.join(
        PROCESSED_DIR,
        "cleaned_data.csv"
    ),
    "metrics": os.path.join(
        PROCESSED_DIR,
        "metrics_data.csv"
    ),
    "features": os.path.join(
        PROCESSED_DIR,
        "engineered_features.csv"
    ),
    "anomalies": os.path.join(
        PROCESSED_DIR,
        "anomaly_detection_results.csv"
    ),
    "prediction": os.path.join(
        REPORT_DIR,
        "next_observation_prediction.csv"
    )
}


# --------------------------------------------------
# CUSTOM CSS
# --------------------------------------------------
def load_custom_css():

    st.markdown(
        """
        <style>

        .main-title {
            font-size: 32px;
            font-weight: 700;
            margin-bottom: 5px;
        }

        .subtitle {
            color: #808495;
            font-size: 15px;
            margin-bottom: 25px;
        }

        .section-title {
            font-size: 22px;
            font-weight: 650;
            margin-top: 25px;
            margin-bottom: 10px;
        }

        div[data-testid="stMetric"] {
            background-color: rgba(128, 128, 128, 0.08);
            padding: 16px;
            border-radius: 12px;
            border: 1px solid rgba(128, 128, 128, 0.15);
        }

        </style>
        """,
        unsafe_allow_html=True
    )


# --------------------------------------------------
# DATA LOADING
# --------------------------------------------------
@st.cache_data
def load_csv(file_path):

    if not os.path.exists(file_path):
        return None

    return pd.read_csv(file_path)


def load_dashboard_data():

    data = {}

    missing_files = []

    for name, path in FILES.items():

        df = load_csv(path)

        data[name] = df

        if df is None:
            missing_files.append(path)

    return data, missing_files


# --------------------------------------------------
# DATE PROCESSING
# --------------------------------------------------
def prepare_dates(data):

    for name, df in data.items():

        if df is not None and "date" in df.columns:

            df["date"] = pd.to_datetime(
                df["date"],
                errors="coerce"
            )

            data[name] = df.dropna(
                subset=["date"]
            ).sort_values(
                "date"
            ).reset_index(drop=True)

    return data


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------
def render_sidebar(data):

    st.sidebar.title("Care Transition")
    st.sidebar.caption("Efficiency & Placement Analytics")

    st.sidebar.divider()

    st.sidebar.subheader("Date Range")

    base_data = data["cleaned"]

    if base_data is None or base_data.empty:
        st.sidebar.warning(
            "Cleaned dataset is unavailable."
        )
        return None

    min_date = base_data["date"].min().date()
    max_date = base_data["date"].max().date()

    selected_dates = st.sidebar.date_input(
        "Select reporting period",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date
    )

    if not isinstance(selected_dates, (tuple, list)):
        return None

    if len(selected_dates) != 2:
        return None

    start_date, end_date = selected_dates

    if start_date > end_date:
        st.sidebar.error(
            "Start date cannot be after end date."
        )
        return None

    st.sidebar.divider()

    st.sidebar.caption(
        "Please select the date | Default date range data is showed according to dataset"
    )

    return start_date, end_date


# --------------------------------------------------
# FILTER DATA
# --------------------------------------------------
def filter_data(data, selected_dates):

    if selected_dates is None:
        return data

    start_date, end_date = selected_dates

    filtered_data = {}

    for name, df in data.items():

        if df is None:
            filtered_data[name] = None
            continue

        if "date" not in df.columns:
            filtered_data[name] = df
            continue

        mask = (
            (df["date"].dt.date >= start_date)
            &
            (df["date"].dt.date <= end_date)
        )

        filtered_data[name] = df.loc[
            mask
        ].copy()

    return filtered_data


# --------------------------------------------------
# DASHBOARD HEADER
# --------------------------------------------------
def render_header():

    st.markdown(
        '<div class="main-title">'
        'Care Transition Efficiency & Placement '
        'Outcome Analytics'
        '</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">'
        'Monitor care pipeline movement, transfer '
        'efficiency, discharge performance and '
        'operational trends.'
        '</div>',
        unsafe_allow_html=True
    )


# --------------------------------------------------
# OVERVIEW METRICS
# --------------------------------------------------
def render_overview(data):

    st.markdown(
        '<div class="section-title">'
        'Pipeline Overview'
        '</div>',
        unsafe_allow_html=True
    )

    cleaned = data["cleaned"]

    if cleaned is None or cleaned.empty:

        st.warning(
            "No data available for the selected date range."
        )

        return

    latest = cleaned.iloc[-1]

    col1, col2, col3, col4, col5 = st.columns(5)

    col1.metric(
        "Children Apprehended",
        f"{latest['children_apprehended']:,.0f}"
    )

    col2.metric(
        "CBP Custody",
        f"{int(latest['cbp_custody']):,}"
    )

    col3.metric(
        "HHS Care",
        f"{int(latest['hhs_care']):,}"
    )

    col4.metric(
        "Children Transferred",
        f"{int(latest['children_transferred']):,}"
    )

    col5.metric(
        "Children Discharged",
        f"{int(latest['children_discharged']):,}"
    )

    st.caption(
        f"Latest reporting observation in selected period: "
        f"{latest['date'].strftime('%d %B %Y')}"
    )


# --------------------------------------------------
# DASHBOARD MODULE PLACEHOLDERS
# --------------------------------------------------
def render_dashboard_modules(data):

    st.markdown("---")

    st.markdown(
        '<div class="section-title">'
        'Care Transition Analytics Modules'
        '</div>',
        unsafe_allow_html=True
    )

    tabs = st.tabs([
        "Pipeline Flow",
        "Efficiency Panels",
        "Bottleneck Detection",
        "Outcome Trends"
    ])

    with tabs[0]:

        render_pipeline_visualization(data)

    with tabs[1]:

        render_efficiency_panels(data)

    with tabs[2]:

       render_bottleneck_charts(data)

    with tabs[3]:

         render_outcome_trends(data)


# --------------------------------------------------
# MAIN APPLICATION
# --------------------------------------------------
def main():

    load_custom_css()

    render_header()

    data, missing_files = load_dashboard_data()

    data = prepare_dates(data)

    # Show missing files without crashing the app.
    if missing_files:

        st.warning(
            "Some project files are missing. "
            "Please generate them using the earlier phases."
        )

        for file in missing_files:
            st.write(f"- {file}")

    selected_dates = render_sidebar(data)

    if selected_dates is None:

        st.info(
            "Please select a valid date range."
        )

        return

    filtered_data = filter_data(
        data,
        selected_dates
    )

    render_overview(filtered_data)

    render_dashboard_modules(filtered_data)

    st.markdown("---")

    st.caption(
        "Care Transition Analytics | "
        "Machine Learning Project"
    )


if __name__ == "__main__":
    main()
