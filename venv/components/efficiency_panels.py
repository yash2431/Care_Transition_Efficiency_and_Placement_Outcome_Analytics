import streamlit as st
import pandas as pd
import plotly.express as px


def render_efficiency_panels(data):

    st.subheader("Transfer & Discharge Efficiency Panels")

    # Load KPI dataset
    df = data.get("metrics")

    if df is None or df.empty:
        st.warning("KPI metrics data is not available.")
        return

    required_columns = [
        "date",
        "transfer_efficiency_ratio",
        "discharge_effectiveness_index",
        "pipeline_throughput_rate",
        "backlog_accumulation_rate",
        "outcome_stability_score"
    ]

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        st.error(
            f"Missing KPI columns: {', '.join(missing_columns)}"
        )
        return

    # Prepare data
    df = df.copy()

    df["date"] = pd.to_datetime(
        df["date"], errors="coerce"
    )

    numeric_columns = required_columns[1:]

    for col in numeric_columns:
        df[col] = pd.to_numeric(
            df[col], errors="coerce"
        )

    df = df.dropna(subset=["date"])
    df = df.sort_values("date")

    if df.empty:
        st.warning("No valid KPI records found.")
        return

    latest = df.iloc[-1]

    # --------------------------------------------------
    # KPI SUMMARY CARDS
    # --------------------------------------------------
    st.markdown("### Latest Efficiency Indicators")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Transfer Efficiency",
        f"{latest['transfer_efficiency_ratio']:.2f}%"
        if pd.notna(latest["transfer_efficiency_ratio"])
        else "N/A"
    )

    col2.metric(
        "Discharge Effectiveness",
        f"{latest['discharge_effectiveness_index']:.2f}%"
        if pd.notna(latest["discharge_effectiveness_index"])
        else "N/A"
    )

    col3.metric(
        "Pipeline Throughput",
        f"{latest['pipeline_throughput_rate']:.2f}%"
        if pd.notna(latest["pipeline_throughput_rate"])
        else "N/A"
    )

    col4, col5 = st.columns(2)

    col4.metric(
        "Backlog Accumulation",
        f"{latest['backlog_accumulation_rate']:.2f}%"
        if pd.notna(latest["backlog_accumulation_rate"])
        else "N/A"
    )

    col5.metric(
        "Outcome Stability",
        f"{latest['outcome_stability_score']:.2f}"
        if pd.notna(latest["outcome_stability_score"])
        else "N/A"
    )

    st.caption(
        "Values represent the latest available reporting observation "
        "within the selected date range."
    )

    st.markdown("---")

    # --------------------------------------------------
    # RATIO-BASED METRIC TOGGLES
    # --------------------------------------------------
    st.markdown("### Ratio-Based Metric Analysis")

    ratio_metrics = {
        "Transfer Efficiency Ratio":
            "transfer_efficiency_ratio",

        "Discharge Effectiveness Index":
            "discharge_effectiveness_index",

        "Pipeline Throughput Rate":
            "pipeline_throughput_rate"
    }

    selected_metrics = st.multiselect(
        "Select ratio metrics to display",
        options=list(ratio_metrics.keys()),
        default=list(ratio_metrics.keys())
    )

    if selected_metrics:

        chart_data = df[
            ["date"] + [
                ratio_metrics[name]
                for name in selected_metrics
            ]
        ].copy()

        # Rename columns for readable chart labels
        chart_data = chart_data.rename(
            columns={
                ratio_metrics[name]: name
                for name in selected_metrics
            }
        )

        chart_data = chart_data.melt(
            id_vars="date",
            var_name="Metric",
            value_name="Percentage"
        )

        chart_data = chart_data.dropna(
            subset=["Percentage"]
        )

        if not chart_data.empty:

            fig = px.line(
                chart_data,
                x="date",
                y="Percentage",
                color="Metric",
                markers=True,
                title="Efficiency KPI Trends",
                labels={
                    "date": "Reporting Date",
                    "Percentage": "Percentage (%)",
                    "Metric": "KPI"
                }
            )

            fig.update_layout(
                hovermode="x unified",
                legend_title="Efficiency Metrics",
                height=450
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        else:
            st.info(
                "No valid values available for the selected metrics."
            )

    else:
        st.info(
            "Select at least one ratio metric to display its trend."
        )

    st.markdown("---")

    # --------------------------------------------------
    # BACKLOG ACCUMULATION TREND
    # --------------------------------------------------
    st.markdown("### Backlog Accumulation Trend")

    backlog_data = df[
        ["date", "backlog_accumulation_rate"]
    ].dropna()

    if not backlog_data.empty:

        fig = px.line(
            backlog_data,
            x="date",
            y="backlog_accumulation_rate",
            markers=True,
            title="Backlog Accumulation Rate Over Time",
            labels={
                "date": "Reporting Date",
                "backlog_accumulation_rate": "Change (%)"
            }
        )

        fig.add_hline(
            y=0,
            line_dash="dash",
            line_color="gray"
        )

        fig.update_layout(height=350)

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    else:
        st.info("No backlog accumulation data is available.")

    # --------------------------------------------------
    # OUTCOME STABILITY TREND
    # --------------------------------------------------
    st.markdown("### Outcome Stability Trend")

    stability_data = df[
        ["date", "outcome_stability_score"]
    ].dropna()

    if not stability_data.empty:

        fig = px.line(
            stability_data,
            x="date",
            y="outcome_stability_score",
            markers=True,
            title="Outcome Stability Score Over Time",
            labels={
                "date": "Reporting Date",
                "outcome_stability_score": "Stability Score"
            }
        )

        fig.update_layout(height=350)

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    else:
        st.info("No outcome stability data is available.")

    # --------------------------------------------------
    # INTERPRETATION
    # --------------------------------------------------
    st.markdown("---")
    st.markdown("### KPI Interpretation")

    st.info(
        """
        - **Transfer Efficiency Ratio:** Compares children transferred
          out of CBP custody with children apprehended on the same
          reporting date.
        - **Discharge Effectiveness Index:** Compares children discharged
          with the HHS care count on the same reporting date.
        - **Pipeline Throughput Rate:** Relates transfers and discharges
          to the combined CBP and HHS custody count.
        - **Backlog Accumulation Rate:** Shows the percentage change
          in the combined custody proxy from the previous observation.
        - **Outcome Stability Score:** An index based on the rolling
          variability of the discharge effectiveness index.

        These are aggregate indicators, not individual-level outcomes
        or measurements of how long a child waited.
        """
    )
