import streamlit as st
import pandas as pd
import plotly.express as px


def get_anomaly_mask(df):

    # Support common anomaly-label column names.
    flag_columns = [
        "is_anomaly",
        "anomaly",
        "anomaly_label",
        "anomaly_status",
        "anomaly_prediction"
    ]

    for col in flag_columns:

        if col not in df.columns:
            continue

        values = df[col]

        if pd.api.types.is_bool_dtype(values):
            return values.fillna(False).astype(bool)

        if pd.api.types.is_numeric_dtype(values):

            # is_anomaly commonly uses 1 = anomaly.
            if col == "is_anomaly":
                return values.eq(1)

            # Isolation Forest prediction convention:
            # -1 = anomaly, 1 = normal.
            if values.dropna().isin([-1, 1]).all():
                return values.eq(-1)

            return values.eq(1)

        return (
            values.astype(str)
            .str.strip()
            .str.lower()
            .isin(["anomaly", "outlier", "true", "yes", "-1"])
        )

    # Fallback: positive anomaly scores indicate unusual records
    # in this project's existing score convention.
    if "anomaly_score" in df.columns:
        return pd.to_numeric(
            df["anomaly_score"], errors="coerce"
        ).gt(0)

    return None


def render_bottleneck_charts(data):

    st.subheader("Bottleneck Detection Charts")

    df = data.get("anomalies")

    if df is None or df.empty:
        st.warning("Anomaly detection data is not available.")
        return

    df = df.copy()

    if "date" not in df.columns:
        st.error("The anomaly dataset does not contain a date column.")
        return

    df["date"] = pd.to_datetime(
        df["date"], errors="coerce"
    )

    df = df.dropna(subset=["date"]).sort_values("date")

    if df.empty:
        st.warning("No valid anomaly records are available.")
        return

    if "anomaly_score" in df.columns:
        df["anomaly_score"] = pd.to_numeric(
            df["anomaly_score"], errors="coerce"
        )

    anomaly_mask = get_anomaly_mask(df)

    if anomaly_mask is None:
        st.error(
            "Could not identify anomaly labels. "
            "Expected an anomaly flag or anomaly_score column."
        )
        st.write("Available columns:", list(df.columns))
        return

    df["detection_status"] = anomaly_mask.map({
        True: "Anomaly",
        False: "Normal"
    })

    anomalies = df[df["detection_status"] == "Anomaly"].copy()
    normal = df[df["detection_status"] == "Normal"].copy()

    # --------------------------------------------------
    # 1. ANOMALY SUMMARY
    # --------------------------------------------------
    st.markdown("### Anomaly Summary")

    total = len(df)
    anomaly_count = len(anomalies)
    normal_count = len(normal)

    anomaly_percentage = (
        anomaly_count / total * 100 if total else 0
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Total Observations", f"{total:,}")
    c2.metric("Normal Observations", f"{normal_count:,}")
    c3.metric("Detected Anomalies", f"{anomaly_count:,}")
    c4.metric("Anomaly Percentage", f"{anomaly_percentage:.2f}%")

    st.caption(
        "These counts reflect the currently selected reporting period."
    )

    st.markdown("---")

    # --------------------------------------------------
    # 2. ANOMALY TIMELINE
    # --------------------------------------------------
    st.markdown("### Anomaly Timeline")

    if "anomaly_score" in df.columns:

        timeline_data = df.dropna(
            subset=["anomaly_score"]
        )

        if not timeline_data.empty:

            fig = px.scatter(
                timeline_data,
                x="date",
                y="anomaly_score",
                color="detection_status",
                color_discrete_map={
                    "Normal": "#3498db",
                    "Anomaly": "#e74c3c"
                },
                hover_data=["date"],
                title="Anomaly Scores Over Reporting Dates",
                labels={
                    "date": "Reporting Date",
                    "anomaly_score": "Anomaly Score",
                    "detection_status": "Record Type"
                }
            )

            fig.update_layout(height=400)

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        else:
            st.info("No anomaly scores are available.")

    else:
        st.info("The dataset does not contain anomaly_score.")

    # --------------------------------------------------
    # 3. ANOMALY SCORE DISTRIBUTION
    # --------------------------------------------------
    st.markdown("### Anomaly Score Distribution")

    if "anomaly_score" in df.columns:

        score_data = df.dropna(
            subset=["anomaly_score"]
        )

        if not score_data.empty:

            fig = px.histogram(
                score_data,
                x="anomaly_score",
                color="detection_status",
                nbins=30,
                barmode="overlay",
                opacity=0.7,
                color_discrete_map={
                    "Normal": "#3498db",
                    "Anomaly": "#e74c3c"
                },
                title="Distribution of Anomaly Scores"
            )

            fig.update_layout(height=400)

            st.plotly_chart(
                fig,
                use_container_width=True
            )

    # --------------------------------------------------
    # 4. ANOMALY FEATURE PROFILE
    # --------------------------------------------------
    st.markdown("### Anomaly Feature Profile")

    feature_columns = [
        "children_apprehended",
        "cbp_custody",
        "children_transferred",
        "hhs_care",
        "children_discharged",
        "transfer_efficiency_ratio",
        "discharge_effectiveness_index",
        "pipeline_throughput_rate",
        "backlog_accumulation_rate",
        "outcome_stability_score"
    ]

    available_features = [
        col for col in feature_columns
        if col in df.columns
    ]

    if not anomalies.empty and not normal.empty and available_features:

        profile_data = []

        for feature in available_features:

            values = pd.to_numeric(
                df[feature], errors="coerce"
            )

            mean_value = values.mean()
            std_value = values.std()

            if pd.isna(std_value) or std_value == 0:
                continue

            standardized = (
                (values - mean_value) / std_value
            )

            temp = pd.DataFrame({
                "Feature": df["detection_status"],
                "Value": standardized
            })

            temp["Metric"] = feature

            grouped = (
                temp.groupby(["Metric", "Feature"])["Value"]
                .mean()
                .reset_index()
            )

            profile_data.append(grouped)

        if profile_data:

            profile_df = pd.concat(
                profile_data,
                ignore_index=True
            )

            fig = px.bar(
                profile_df,
                x="Metric",
                y="Value",
                color="Feature",
                barmode="group",
                title="Average Standardized Feature Profile",
                labels={
                    "Value": "Mean Standardized Value",
                    "Metric": "Feature",
                    "Feature": "Record Type"
                }
            )

            fig.update_layout(
                height=500,
                xaxis_tickangle=-35
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

            st.caption(
                "Values are standardized within the selected period. "
                "They show relative differences, not operational severity."
            )

    else:
        st.info(
            "Feature comparison requires both normal and anomalous records."
        )

    # --------------------------------------------------
    # 5. THRESHOLD-BASED VISUAL ALERTS
    # --------------------------------------------------
    st.markdown("---")
    st.markdown("### Threshold-Based Visual Alerts")

    if "anomaly_score" not in df.columns:

        st.info(
            "Anomaly scores are required for score-threshold alerts."
        )

    else:

        score_data = df.dropna(
            subset=["anomaly_score"]
        )

        if not score_data.empty:

            minimum = float(score_data["anomaly_score"].min())
            maximum = float(score_data["anomaly_score"].max())

            if minimum < maximum:

                threshold = st.slider(
                    "Anomaly score alert threshold",
                    min_value=minimum,
                    max_value=maximum,
                    value=0.0 if minimum <= 0 <= maximum else minimum,
                    help=(
                        "Records with scores at or above this value "
                        "will be highlighted for review."
                    )
                )

            else:
                threshold = minimum
                st.write(
                    f"All available scores equal {threshold:.5f}."
                )

            alerts = score_data[
                score_data["anomaly_score"] >= threshold
            ].copy()

            if not alerts.empty:

                st.warning(
                    f"{len(alerts)} observation(s) meet or exceed "
                    f"the selected score threshold."
                )

                display_columns = [
                    col for col in [
                        "date",
                        "anomaly_score",
                        "children_apprehended",
                        "cbp_custody",
                        "children_transferred",
                        "hhs_care",
                        "children_discharged"
                    ]
                    if col in alerts.columns
                ]

                st.dataframe(
                    alerts[display_columns].sort_values(
                        "anomaly_score",
                        ascending=False
                    ),
                    use_container_width=True,
                    hide_index=True
                )

            else:
                st.success(
                    "No observations meet the selected score threshold."
                )

    # --------------------------------------------------
    # 6. ANOMALY RECORDS
    # --------------------------------------------------
    st.markdown("---")
    st.markdown("### Detected Anomaly Records")

    if anomalies.empty:

        st.info("No anomalies were detected in this reporting period.")

    else:

        st.dataframe(
            anomalies.sort_values(
                "date", ascending=False
            ),
            use_container_width=True,
            hide_index=True
        )

    st.info(
        """
        **Interpretation:** Anomalies are observations that differ from
        patterns learned by Isolation Forest. They may indicate unusual
        operational conditions or data patterns and should be reviewed
        with supporting context. They do not automatically prove a
        bottleneck, delay, or data error.
        """
    )
