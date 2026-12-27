import streamlit as st
import pandas as pd
import joblib
import altair as alt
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