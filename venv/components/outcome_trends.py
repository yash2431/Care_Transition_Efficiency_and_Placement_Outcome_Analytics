import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


def render_outcome_trends(data):

    st.subheader("Outcome Trend Analysis")

    # Load datasets
    cleaned = data.get("cleaned")
    metrics = data.get("metrics")

    if cleaned is None or cleaned.empty:
        st.warning("Cleaned dataset is not available.")
        return

    if metrics is None or metrics.empty:
        st.warning("KPI metrics dataset is not available.")
        return

    cleaned = cleaned.copy()
    metrics = metrics.copy()

    # --------------------------------------------------
    # DATA PREPARATION
    # --------------------------------------------------
    cleaned["date"] = pd.to_datetime(
        cleaned["date"], errors="coerce"
    )

    metrics["date"] = pd.to_datetime(
        metrics["date"], errors="coerce"
    )

    cleaned["children_discharged"] = pd.to_numeric(
        cleaned["children_discharged"], errors="coerce"
    )

    metrics["discharge_effectiveness_index"] = pd.to_numeric(
        metrics["discharge_effectiveness_index"], errors="coerce"
    )

    metrics["outcome_stability_score"] = pd.to_numeric(
        metrics["outcome_stability_score"], errors="coerce"
    )

    cleaned = cleaned.dropna(
        subset=["date", "children_discharged"]
    ).sort_values("date")

    metrics = metrics.dropna(
        subset=["date"]
    ).sort_values("date")

    if cleaned.empty:
        st.warning("No valid discharge observations found.")
        return

    # --------------------------------------------------
    # LATEST OBSERVATION
    # --------------------------------------------------
    latest = cleaned.iloc[-1]

    latest_date = latest["date"].strftime("%d %B %Y")

    st.markdown("### Discharge Overview")

    col1, col2 = st.columns(2)

    col1.metric(
        "Latest Children Discharged",
        f"{latest['children_discharged']:,.0f}"
    )

    col2.metric(
        "Latest Reporting Date",
        latest_date
    )

    st.caption(
        "These values represent the latest available observation "
        "within the selected reporting period."
    )

    st.markdown("---")

    # --------------------------------------------------
    # CHILDREN DISCHARGED TREND
    # --------------------------------------------------
    st.markdown("### 1. Children Discharged Trend")

    fig = px.line(
        cleaned,
        x="date",
        y="children_discharged",
        markers=True,
        title="Children Discharged Over Time",
        labels={
            "date": "Reporting Date",
            "children_discharged": "Children Discharged"
        }
    )

    fig.update_layout(
        height=400,
        hovermode="x unified"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.markdown("---")

    # --------------------------------------------------
    # ROLLING DISCHARGE TREND
    # --------------------------------------------------
    st.markdown("### 2. Rolling Discharge Trend")

    rolling_data = cleaned[
        ["date", "children_discharged"]
    ].copy()

    rolling_data["7_Observation_Average"] = (
        rolling_data["children_discharged"]
        .rolling(window=7, min_periods=3)
        .mean()
    )

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=rolling_data["date"],
            y=rolling_data["children_discharged"],
            mode="lines",
            name="Actual Discharges"
        )
    )

    fig.add_trace(
        go.Scatter(
            x=rolling_data["date"],
            y=rolling_data["7_Observation_Average"],
            mode="lines",
            name="7-Observation Average"
        )
    )

    fig.update_layout(
        title="Actual vs Rolling Average Discharges",
        xaxis_title="Reporting Date",
        yaxis_title="Children Discharged",
        hovermode="x unified",
        height=400
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.caption(
        "The rolling average uses seven reporting observations, "
        "not seven calendar days."
    )

    st.markdown("---")

    # --------------------------------------------------
    # DISCHARGE EFFECTIVENESS TREND
    # --------------------------------------------------
    st.markdown("### 3. Discharge Effectiveness Trend")

    effectiveness = metrics[
        ["date", "discharge_effectiveness_index"]
    ].dropna()

    if not effectiveness.empty:

        fig = px.line(
            effectiveness,
            x="date",
            y="discharge_effectiveness_index",
            markers=True,
            title="Discharge Effectiveness Index Over Time",
            labels={
                "date": "Reporting Date",
                "discharge_effectiveness_index": "Effectiveness (%)"
            }
        )

        fig.update_layout(
            height=400,
            hovermode="x unified"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    else:
        st.info(
            "Discharge effectiveness data is unavailable."
        )

    st.markdown("---")

    # --------------------------------------------------
    # MONTHLY DISCHARGE ANALYSIS
    # --------------------------------------------------
    st.markdown("### 4. Monthly Discharge Analysis")

    monthly_data = cleaned.copy()

    monthly_data["month"] = (
        monthly_data["date"].dt.to_period("M").dt.to_timestamp()
    )

    monthly_summary = (
        monthly_data.groupby("month")
        .agg(
            Total_Recorded_Discharges=(
                "children_discharged",
                lambda values: values.sum(min_count=1)
            ),
            Average_Recorded_Discharges=(
                "children_discharged",
                "mean"
            ),
            Reporting_Observations=(
                "children_discharged",
                "count"
            )
        )
        .reset_index()
    )

    if not monthly_summary.empty:

        fig = px.bar(
            monthly_summary,
            x="month",
            y="Total_Recorded_Discharges",
            title="Monthly Sum of Recorded Discharges",
            labels={
                "month": "Month",
                "Total_Recorded_Discharges": "Recorded Discharges"
            }
        )

        fig.update_layout(height=400)

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.dataframe(
            monthly_summary,
            use_container_width=True,
            hide_index=True
        )

    st.caption(
        "Monthly totals are sums of recorded reporting observations. "
        "Because reporting dates are not consecutive, these are not "
        "necessarily complete calendar-month totals."
    )

    st.markdown("---")

    # --------------------------------------------------
    # OUTCOME STABILITY TREND
    # --------------------------------------------------
    st.markdown("### 5. Outcome Stability Trend")

    stability = metrics[
        ["date", "outcome_stability_score"]
    ].dropna()

    if not stability.empty:

        fig = px.line(
            stability,
            x="date",
            y="outcome_stability_score",
            markers=True,
            title="Outcome Stability Score Over Time",
            labels={
                "date": "Reporting Date",
                "outcome_stability_score": "Stability Score"
            }
        )

        fig.update_layout(
            height=400,
            hovermode="x unified"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    else:
        st.info(
            "Outcome stability data is unavailable."
        )

    st.markdown("---")

    # --------------------------------------------------
    # INTERPRETATION
    # --------------------------------------------------
    st.markdown("### Outcome Trend Interpretation")

    st.info(
        """
        - **Discharge Trend:** Shows the recorded number of children
          discharged at each reporting observation.
        - **Rolling Average:** Helps identify broader discharge
          patterns by reducing short-term fluctuations.
        - **Discharge Effectiveness:** Tracks the discharge-to-HHS-care
          ratio over time.
        - **Monthly Analysis:** Compares sums of recorded discharge
          observations for each month.
        - **Outcome Stability:** Shows the variation-based stability
          index calculated during feature engineering.

        These aggregate trends do not establish individual placement
        success, sponsor reunification quality, or individual waiting time.
        """
    )
