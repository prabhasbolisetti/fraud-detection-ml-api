import streamlit as st
import requests

API_BASE_URL = "http://127.0.0.1:8000"

st.set_page_config(page_title="Fraud Detection Dashboard", layout="wide")

st.title("🚨 Fraud Detection Monitoring Dashboard")
st.markdown("A lightweight dashboard for fraud prediction, monitoring, and drift detection.")

# -----------------------------
# Sidebar - Model Info
# -----------------------------
st.sidebar.header("⚙️ Model Configuration")
st.sidebar.write("**Final Selected Model:** XGBoost")
st.sidebar.write("**Approve Threshold:** < 0.20")
st.sidebar.write("**Review Threshold:** 0.20 – 0.70")
st.sidebar.write("**Block Threshold:** ≥ 0.70")

# -----------------------------
# Section 1 - Fraud Prediction
# -----------------------------
st.header("🔍 Fraud Prediction Tester")

with st.expander("Enter Transaction Features", expanded=False):
    sample_input = {
        "Time": 0.0,
        "Amount": 149.62,
        "V1": -1.3598071336738,
        "V2": -0.0727811733098497,
        "V3": 2.53634673796914,
        "V4": 1.37815522427443,
        "V5": -0.338320769942518,
        "V6": 0.462387777762292,
        "V7": 0.239598554061257,
        "V8": 0.0986979012610507,
        "V9": 0.363786969611213,
        "V10": 0.0907941719789316,
        "V11": -0.551599533260813,
        "V12": -0.617800855762348,
        "V13": -0.991389847235408,
        "V14": -0.311169353699879,
        "V15": 1.46817697209427,
        "V16": -0.470400525259478,
        "V17": 0.207971241929242,
        "V18": 0.0257905801985591,
        "V19": 0.403992960255733,
        "V20": 0.251412098239705,
        "V21": -0.018306777944153,
        "V22": 0.277837575558899,
        "V23": -0.110473910188767,
        "V24": 0.0669280749146731,
        "V25": 0.128539358273528,
        "V26": -0.189114843888824,
        "V27": 0.133558376740387,
        "V28": -0.0210530534538215
    }

    transaction_data = {}

    col1, col2, col3 = st.columns(3)

    keys = list(sample_input.keys())
    for i, key in enumerate(keys):
        col = [col1, col2, col3][i % 3]
        transaction_data[key] = col.number_input(
            key,
            value=float(sample_input[key]),
            format="%.6f"
        )

if st.button("Predict Fraud", use_container_width=True):
    try:
        response = requests.post(f"{API_BASE_URL}/predict", json=transaction_data)

        if response.status_code == 200:
            result = response.json()

            st.subheader("📌 Prediction Result")
            c1, c2, c3 = st.columns(3)

            c1.metric("Fraud Probability", f"{result['fraud_probability']:.4f}")
            c2.metric("Risk Level", result["risk_level"].upper())
            c3.metric("Decision", result["decision"].upper())

            st.success(result["message"])
            st.write("**Triggered Rules:**")
            for rule in result["triggered_rules"]:
                st.write(f"- {rule}")
        else:
            st.error(f"Prediction failed: {response.text}")

    except Exception as e:
        st.error(f"Error connecting to API: {e}")

# -----------------------------
# Section 2 - Monitoring Summary
# -----------------------------
st.header("📊 Monitoring Summary")

try:
    summary_response = requests.get(f"{API_BASE_URL}/monitoring/summary")
    if summary_response.status_code == 200:
        summary = summary_response.json()

        c1, c2, c3 = st.columns(3)
        c1.metric("Total Predictions", summary["total_predictions"])
        c2.metric("Avg Fraud Probability", summary["avg_fraud_probability"])
        c3.metric("Avg Amount", summary["avg_amount"])

        c4, c5, c6 = st.columns(3)
        c4.metric("Approve Rate", summary["approve_rate"])
        c5.metric("Review Rate", summary["review_rate"])
        c6.metric("Block Rate", summary["block_rate"])
    else:
        st.warning("Could not fetch monitoring summary.")
except Exception as e:
    st.error(f"Monitoring Summary Error: {e}")

# -----------------------------
# Section 3 - Drift Detection
# -----------------------------
st.header("🧭 Drift Detection")

try:
    drift_response = requests.get(f"{API_BASE_URL}/monitoring/drift")
    if drift_response.status_code == 200:
        drift = drift_response.json()

        c1, c2, c3 = st.columns(3)
        c1.metric("Drift Detected", str(drift["drift_detected"]))
        c2.metric("Amount Drift", str(drift["amount_drift"]))
        c3.metric("Prediction Drift", str(drift["prediction_drift"]))

        st.write("**Current Avg Amount:**", drift["current_avg_amount"])
        st.write("**Current Avg Fraud Probability:**", drift["current_avg_fraud_probability"])
        st.write("**Baseline Avg Amount:**", drift["baseline_avg_amount"])
        st.write("**Baseline Avg Fraud Probability:**", drift["baseline_avg_fraud_probability"])

        st.write("**Alerts:**")
        for alert in drift["alerts"]:
            st.write(f"- {alert}")
    else:
        st.warning("Could not fetch drift detection status.")
except Exception as e:
    st.error(f"Drift Detection Error: {e}")