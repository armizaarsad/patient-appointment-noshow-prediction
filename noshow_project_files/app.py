import streamlit as st
import pandas as pd
import joblib
import altair as alt
import hashlib
import random
from pathlib import Path

# Page configuration
st.set_page_config(
    page_title="Appointment No-Show Predictor",
    page_icon="🏥",
    layout="wide"
)

BASE_DIR = Path(__file__).parent

# Load model
@st.cache_resource
def load_model():
    return joblib.load(BASE_DIR / "noshow_model.joblib")

bundle = load_model()
model = bundle["model"]
threshold = bundle["threshold"]

# Header
st.title("🏥 Patient Appointment No-Show Prediction")

st.write(
    "A machine learning-based decision support application "
    "for outpatient appointment management."
)

with st.sidebar:

    st.title("🏥 No-Show Predictor")

    page = st.radio(
        "Navigation",
        [
            "Appointment Prediction",
        "Batch Appointment Prediction",
        "Model Performance"
        ]
    )

    st.divider()

    st.caption("MAXD5213 | Individual Project")
    st.caption("Norarmiza binti Arsad")


# ==========================================
# TAB 1: APPOINTMENT PREDICTION
# ==========================================

if page == "Appointment Prediction":

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("Appointment Information")

        with st.form("prediction_form"):

            age = st.number_input(
                "Patient Age",
                min_value=0,
                max_value=120,
                value=40
            )

            waiting_days = st.number_input(
                "Waiting Days",
                min_value=0,
                value=7
            )

            weekdays = [
                "Monday", "Tuesday", "Wednesday",
                "Thursday", "Friday", "Saturday", "Sunday"
            ]

            weekday = st.selectbox(
                "Appointment Weekday",
                weekdays
            )

            submitted = st.form_submit_button(
                "Predict No-Show Risk",
                type="primary"
            )

    with col2:

        st.subheader("Prediction Result")

        if submitted:

            input_data = pd.DataFrame([{
                "Age": age,
                "WaitingDays": waiting_days,
                "AppointmentWeekday": weekdays.index(weekday)
            }])[bundle["features"]]

            positive_index = list(model.classes_).index(1)

            probability = model.predict_proba(
                input_data
            )[0, positive_index]

            st.metric(
                "Estimated No-Show Probability",
                f"{probability:.2%}"
            )

            st.progress(float(probability))

            if probability >= threshold:

                st.warning("Priority Follow-Up Recommended")

                st.write(
                    "Consider contacting the patient "
                    "to confirm appointment attendance."
                )

            else:

                st.success("Standard Follow-Up")

                st.write(
                    "Continue existing appointment procedures."
                )

            st.caption(
                f"Model decision threshold: {threshold:.0%}"
            )

        else:

            st.info(
                "Enter appointment information and "
                "click Predict No-Show Risk."
            )

# ==========================================
# TAB 2: MODEL PERFORMANCE
# ==========================================


# ==========================================
# BATCH APPOINTMENT PREDICTION
# ==========================================

elif page == "Batch Appointment Prediction":

    st.subheader("Batch Appointment Prediction")

    st.write(
        "Assess multiple appointments simultaneously "
        "and generate a prioritised follow-up worklist."
    )

    features = bundle["features"]

    template = pd.DataFrame(
        columns=["AppointmentRef"] + features
    )

    rng = random.Random(42)

    sample = pd.DataFrame({
        "AppointmentRef": [
            f"APT{i+1:03d}" for i in range(100)
        ],
        "Age": [
            rng.randint(5, 85) for _ in range(100)
        ],
        "WaitingDays": [
            rng.choice([0, 1, 3, 7, 14, 21, 30, 45, 60])
            for _ in range(100)
        ],
        "AppointmentWeekday": [
            rng.randint(0, 4) for _ in range(100)
        ]
    })

    col1, col2 = st.columns(2)

    with col1:
        st.download_button(
            "Download CSV Template",
            data=template.to_csv(index=False),
            file_name="appointment_input_template.csv",
            mime="text/csv"
        )

    with col2:
        st.download_button(
            "Download Sample Data (100 Records)",
            data=sample.to_csv(index=False),
            file_name="appointment_sample_100.csv",
            mime="text/csv"
        )

    with st.expander("CSV Input Instructions"):

        st.write("**Required fields:**")
        st.write("- Age: Patient age in years")
        st.write("- WaitingDays: Days between booking and appointment")
        st.write("- AppointmentWeekday: Integer from 0 to 6")
        st.write("- AppointmentRef: Optional synthetic reference")

        st.write(
            "Monday = 0, Tuesday = 1, Wednesday = 2, "
            "Thursday = 3, Friday = 4, Saturday = 5, Sunday = 6"
        )

        st.warning(
            "For this public proof of concept, "
            "upload synthetic appointment data only. "
            "Do not upload identifiable patient information."
        )

    st.divider()

    uploaded_file = st.file_uploader(
        "Upload Appointment CSV",
        type=["csv"]
    )

    if uploaded_file is not None:

        # Reset old results when the uploaded file changes
        signature = hashlib.sha256(
            uploaded_file.getvalue()
        ).hexdigest()

        if st.session_state.get("batch_signature") != signature:
            st.session_state["batch_signature"] = signature
            st.session_state.pop("batch_results", None)

        try:
            uploaded_file.seek(0)
            df = pd.read_csv(uploaded_file, dtype=str)
        except Exception:
            st.error("Unable to read the CSV file.")
            st.stop()

        # Validate column names
        missing_cols = [
            col for col in features
            if col not in df.columns
        ]

        extra_cols = [
            col for col in df.columns
            if col not in features + ["AppointmentRef"]
        ]

        if missing_cols:
            st.error(f"Missing columns: {missing_cols}")
            st.stop()

        if extra_cols:
            st.error(f"Unexpected columns: {extra_cols}")
            st.stop()

        if df.empty:
            st.error("The uploaded CSV contains no records.")
            st.stop()

        # Validate numeric input
        inputs = df[features].apply(
            pd.to_numeric, errors="coerce"
        )

        invalid = (
            inputs.isna().any(axis=1)
            | inputs.mod(1).ne(0).any(axis=1)
            | ~inputs["Age"].between(0, 120)
            | (inputs["WaitingDays"] < 0)
            | ~inputs["AppointmentWeekday"].between(0, 6)
        )

        if invalid.any():
            st.error(
                f"Invalid input detected in "
                f"{invalid.sum()} record(s). "
                "Please correct the CSV file."
            )
            st.stop()

        # Appointment references
        if "AppointmentRef" in df.columns:
            refs = df["AppointmentRef"].fillna("").str.strip()

            if refs.eq("").any() or refs.duplicated().any():
                st.error(
                    "Appointment references must be "
                    "non-empty and unique."
                )
                st.stop()
        else:
            refs = [
                f"APT{i+1:03d}"
                for i in range(len(df))
            ]

        inputs.insert(0, "AppointmentRef", refs)

        st.success(
            f"Successfully validated {len(inputs)} appointment(s)."
        )

        st.subheader("Uploaded Appointment Data")
        st.dataframe(inputs, use_container_width=True)

        if st.button(
            "Run Batch Prediction",
            type="primary"
        ):

            positive_index = list(model.classes_).index(1)

            try:
                probabilities = model.predict_proba(
                    inputs[features]
                )[:, positive_index]
            except Exception:
                st.error("Prediction failed. Check input values.")
                st.stop()

            results = inputs.copy()

            results["NoShowScore"] = probabilities

            results["FollowUpPriority"] = [
                "Priority" if p >= threshold else "Standard"
                for p in probabilities
            ]

            results = results.sort_values(
                "NoShowScore",
                ascending=False,
                kind="stable"
            ).reset_index(drop=True)

            st.session_state["batch_results"] = results
        if "batch_results" in st.session_state:

            results = st.session_state["batch_results"].copy()

            st.subheader("Interactive Threshold Simulator")

            scenario_pct = st.slider(
                "Scenario Decision Threshold (%)",
                min_value=10,
                max_value=50,
                value=25,
                step=5,
                key="batch_threshold_pct"
            )

            scenario_threshold = scenario_pct / 100

            results["FollowUpPriority"] = [
                "Priority" if p >= scenario_threshold
                else "Standard"
                for p in results["NoShowScore"]
            ]

            results["ScenarioThresholdPct"] = scenario_pct

            st.caption(
                f"Scenario threshold: {scenario_pct}%. "
                "Model probabilities remain unchanged."
            )

            total = len(results)

            priority = (
                results["FollowUpPriority"] == "Priority"
            ).sum()

            standard = total - priority

            st.divider()

            st.subheader("Appointment Risk Summary")

            c1, c2, c3 = st.columns(3)

            c1.metric("Total Appointments", total)
            c2.metric("Priority Follow-Up", int(priority))
            c3.metric("Standard Follow-Up", int(standard))

            st.caption(
                f"{priority / total:.1%} of appointments "
                "require consideration for additional follow-up."
            )

            st.subheader("Prioritised Follow-Up Worklist")

            display_results = results.copy()

            display_results["NoShowScore"] = (
                display_results["NoShowScore"]
                .map(lambda x: f"{x:.2%}")
            )

            st.dataframe(
                display_results,
                use_container_width=True
            )

            export_results = results.rename(
                columns={"NoShowScore": "NoShowScorePct"}
            ).copy()

            export_results["NoShowScorePct"] = (
                export_results["NoShowScorePct"] * 100
            ).round(2)

            st.download_button(
                "Download Prediction Results",
                data=export_results.to_csv(index=False),
                file_name="appointment_prediction_results.csv",
                mime="text/csv"
            )

            st.info(
                "Use the worklist to support appointment "
                "confirmation based on available staff capacity. "
                "Do not automatically cancel appointments "
                "based on model predictions."
            )

elif page == "Model Performance":

    st.subheader("Decision Tree Model Evaluation")

    metrics = pd.read_csv(BASE_DIR / "model_metrics.csv")
    metrics = metrics.set_index("Metric")["Value"]

    cols = st.columns(5)

    for col, metric in zip(
        cols,
        ["Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC"]
    ):
        value = metrics[metric]

        display_value = (
            f"{value:.4f}" if metric == "ROC-AUC"
            else f"{value:.2%}"
        )

        col.metric(metric, display_value)

    st.caption(
        "Evaluation based on 22,080 held-out test appointments."
    )

    st.divider()

    left, right = st.columns(2)

    # Feature importance
    with left:

        st.subheader("Feature Importance")

        fi = pd.read_csv(
            BASE_DIR / "feature_importance.csv"
        )
        fi["Feature"] = fi["Feature"].replace({
    "WaitingDays": "Waiting Days",
    "Age": "Age",
    "AppointmentWeekday": "Weekday"
})

        chart = alt.Chart(fi).mark_bar(
            color="#168e82"
        ).encode(
            x=alt.X(
                "Importance:Q",
                axis=alt.Axis(format="%")
            ),
            y=alt.Y(
    "Feature:N",
    sort="-x",
    axis=alt.Axis(labelLimit=200)
),
            
        )

        st.altair_chart(chart, use_container_width=True)

        st.caption(
            "Waiting days is the dominant predictor "
            "within the fitted Decision Tree."
        )

    # Confusion matrix
    with right:

        st.subheader("Confusion Matrix")

        cm = pd.read_csv(
            BASE_DIR / "confusion_matrix.csv"
        )

        matrix = cm.pivot(
            index="Actual",
            columns="Predicted",
            values="Count"
        )

        st.dataframe(
            matrix.style.background_gradient(cmap="Blues"),
            use_container_width=True
        )

        st.caption(
            "Classification results at the 25% decision threshold."
        )

    st.divider()

    # ROC curve
    st.subheader("ROC Curve")

    roc = pd.read_csv(BASE_DIR / "roc_curve.csv")

    roc["Step"] = range(len(roc))

    roc = roc.melt(
        id_vars=["FPR", "Step"],
        value_vars=["TPR", "RandomBaseline"],
        var_name="Series",
        value_name="Rate"
    )

    roc_chart = alt.Chart(roc).mark_line(
        strokeWidth=3
    ).encode(
        x=alt.X(
            "FPR:Q",
            title="False Positive Rate",
            scale=alt.Scale(domain=[0, 1])
        ),
        y=alt.Y(
            "Rate:Q",
            title="True Positive Rate",
            scale=alt.Scale(domain=[0, 1])
        ),
        color="Series:N",
        order="Step:Q",
        tooltip=["Series", "FPR", "Rate"]
    ).properties(height=350)

    st.altair_chart(
        roc_chart,
        use_container_width=True
    )

    st.info(
        "The model achieved a ROC-AUC of 0.7211, "
        "indicating modest discrimination between "
        "attended and missed appointments."
    )

    st.divider()

    # Model information
    st.subheader("Threshold Sensitivity Analysis")

    threshold_data = pd.read_csv(
        BASE_DIR / "threshold_sensitivity.csv"
    )

    chart_data = threshold_data.melt(
        id_vars=["Threshold"],
        value_vars=["Recall", "FlaggedRate"],
        var_name="Metric",
        value_name="Rate"
    )

    chart_data["Metric"] = chart_data["Metric"].replace({
        "FlaggedRate": "Follow-Up Workload"
    })

    sensitivity_chart = alt.Chart(chart_data).mark_line(
        point=True,
        strokeWidth=3
    ).encode(
        x=alt.X(
            "Threshold:Q",
            title="Decision Threshold",
            axis=alt.Axis(format="%")
        ),
        y=alt.Y(
            "Rate:Q",
            title="Percentage",
            scale=alt.Scale(domain=[0, 1]),
            axis=alt.Axis(format="%")
        ),
        color="Metric:N",
        tooltip=[
            alt.Tooltip("Threshold:Q", format=".0%"),
            "Metric",
            alt.Tooltip("Rate:Q", format=".2%")
        ]
    ).properties(height=350)

    threshold_line = alt.Chart(
        pd.DataFrame({"Threshold": [threshold]})
    ).mark_rule(
        color="gray",
        strokeDash=[5, 5]
    ).encode(x="Threshold:Q")

    st.altair_chart(
        sensitivity_chart + threshold_line,
        use_container_width=True
    )

    st.caption(
        "Evaluation based on the original held-out "
        "test dataset. The dashed line indicates the "
        "current 25% demonstration threshold."
    )

    st.info(
        "Lower thresholds identify more potential no-shows "
        "but increase follow-up workload. Higher thresholds "
        "reduce workload but may miss more no-show cases. "
        "Operational threshold selection requires further validation."
    )

    st.divider()
    st.subheader("Model Information")

    st.write("**Algorithm:** Decision Tree Classifier")
    st.write("**Maximum Depth:** 5")
    st.write("**Minimum Samples per Leaf:** 100")
    st.write("**Decision Threshold:** 25%")
    st.write("**Training Records:** 88,441 appointments")
    st.write("**Testing Records:** 22,080 appointments")

    st.warning(
        "Model performance requires further local validation "
        "before operational deployment."
    )

# Footer
st.divider()

st.caption(
    "Academic proof of concept using historical Brazilian "
    "appointment data. Model probabilities are uncalibrated. "
    "Not validated for Malaysian hospital deployment or "
    "automatic appointment cancellation."
)

st.caption(
    "Developed by Norarmiza binti Arsad | M152520006 "
    "| MAXD5213 | Universiti Teknikal Malaysia Melaka"
)