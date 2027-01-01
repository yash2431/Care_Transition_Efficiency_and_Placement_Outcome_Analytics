import streamlit as st
import pandas as pd
import plotly.graph_objects as go


def render_pipeline_visualization(data):

    st.subheader("Care Pipeline Flow Visualization")

    df = data.get("cleaned")

    if df is None or df.empty:
        st.warning(
            "No pipeline data available for the selected date range."
        )
        return

    required_columns = [
        "date",
        "cbp_custody",
        "children_transferred",
        "hhs_care",
        "children_discharged"
    ]

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        st.error(
            "Missing required columns: "
            + ", ".join(missing_columns)
        )
        return

    df = df.copy()

    numeric_columns = [
        "cbp_custody",
        "children_transferred",
        "hhs_care",
        "children_discharged"
    ]

    for col in numeric_columns:
        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        )

    df = df.dropna(
        subset=["date"]
    ).sort_values("date")

    if df.empty:
        st.warning("No valid observations found.")
        return

    # Latest stock values in the selected period
    latest = df.iloc[-1]

    cbp_custody = latest["cbp_custody"]
    hhs_care = latest["hhs_care"]

    # Activity totals across observed reporting dates
    total_transferred = df[
        "children_transferred"
    ].sum()

    total_discharged = df[
        "children_discharged"
    ].sum()

    # ---------------------------------------------
    # REPORTING PERIOD
    # ---------------------------------------------
    start_date = df["date"].min().strftime("%d %b %Y")
    end_date = df["date"].max().strftime("%d %b %Y")

    st.caption(
        f"Reporting period: {start_date} – {end_date}"
    )

    st.markdown("### Pipeline stages")

    # ---------------------------------------------
    # PIPELINE VISUALIZATION
    # ---------------------------------------------
    col1, col2, col3, col4, col5 = st.columns(
        [2, 1, 2, 1, 2]
    )

    with col1:
        st.metric(
            label="CBP Custody",
            value=(
                f"{int(cbp_custody):,}"
                if pd.notna(cbp_custody)
                else "N/A"
            )
        )

        st.caption("Latest reported stock")

    with col2:
        st.markdown(
            "<div style='text-align:center; padding-top:25px;'>"
            "<div style='font-size:30px;'>→</div>"
            "<div style='font-size:12px;'>Transfers</div>"
            "</div>",
            unsafe_allow_html=True
        )

    with col3:
        st.metric(
            label="HHS Care",
            value=(
                f"{int(hhs_care):,}"
                if pd.notna(hhs_care)
                else "N/A"
            )
        )

        st.caption("Latest reported stock")

    with col4:
        st.markdown(
            "<div style='text-align:center; padding-top:25px;'>"
            "<div style='font-size:30px;'>→</div>"
            "<div style='font-size:12px;'>Discharges</div>"
            "</div>",
            unsafe_allow_html=True
        )

    with col5:
        st.metric(
            label="Children Discharged",
            value=f"{int(total_discharged):,}"
        )

        st.caption("Total observed activity")

    st.markdown("---")

    # ---------------------------------------------
    # TRANSITION ACTIVITY
    # ---------------------------------------------

    st.markdown("### Transition activity")

    activity_df = pd.DataFrame({
        "Transition": [
            "CBP → HHS transfers",
            "HHS → Sponsor discharges"
        ],
        "Children": [
            total_transferred,
            total_discharged
        ]
    })

    fig = go.Figure()

    fig.add_trace(
        go.Bar(
            x=activity_df["Transition"],
            y=activity_df["Children"],
            text=activity_df["Children"].round(0).astype(int),
            textposition="outside",
            marker=dict(
                color=["#3B82F6", "#10B981"]
            )
        )
    )

    fig.update_layout(
        title="Observed Pipeline Transition Activity",
        xaxis_title="Transition",
        yaxis_title="Number of children",
        template="plotly_white",
        height=400,
        showlegend=False,
        margin=dict(t=60, b=60)
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    # ---------------------------------------------
    # INTERPRETATION
    # ---------------------------------------------
    st.info(
        """
        **How to interpret this visualization**

        - CBP Custody and HHS Care show the latest
          available stock counts in the selected period.
        - Transfers and discharges show the sum of
          recorded activity across the selected period.
        - Transfers represent movement out of CBP custody.
        - Discharges represent exits from HHS care.

        These values are not necessarily the same cohort
        of children. Therefore, they should not be interpreted
        as a reconciled end-to-end flow or used to calculate
        individual waiting times.
        """
    )
