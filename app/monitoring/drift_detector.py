import json
import os

from app.monitoring.metrics_logger import get_recent_logs

REFERENCE_STATS_PATH = "artifacts/reference_stats.json"

# Drift thresholds
AMOUNT_DRIFT_THRESHOLD = 2.0      # 2x change
FRAUD_PROB_DRIFT_THRESHOLD = 3.0  # 3x change


def load_reference_stats():
    if not os.path.exists(REFERENCE_STATS_PATH):
        return {
            "avg_amount": 100.0,
            "avg_fraud_probability": 0.02
        }

    with open(REFERENCE_STATS_PATH, "r") as f:
        return json.load(f)


def detect_drift(limit: int = 100):
    logs = get_recent_logs(limit=limit)
    reference_stats = load_reference_stats()

    baseline_avg_amount = reference_stats["avg_amount"]
    baseline_avg_fraud_prob = reference_stats["avg_fraud_probability"]

    if not logs:
        return {
            "drift_detected": False,
            "amount_drift": False,
            "prediction_drift": False,
            "current_avg_amount": 0.0,
            "current_avg_fraud_probability": 0.0,
            "baseline_avg_amount": baseline_avg_amount,
            "baseline_avg_fraud_probability": baseline_avg_fraud_prob,
            "alerts": ["No prediction data available yet"]
        }

    amounts = [log["amount"] for log in logs if log["amount"] is not None]
    fraud_probs = [log["fraud_probability"] for log in logs]

    current_avg_amount = sum(amounts) / len(amounts) if amounts else 0.0
    current_avg_fraud_prob = sum(fraud_probs) / len(fraud_probs) if fraud_probs else 0.0

    amount_drift = (
        current_avg_amount > baseline_avg_amount * AMOUNT_DRIFT_THRESHOLD
        or current_avg_amount < baseline_avg_amount / AMOUNT_DRIFT_THRESHOLD
    )

    prediction_drift = (
        current_avg_fraud_prob > baseline_avg_fraud_prob * FRAUD_PROB_DRIFT_THRESHOLD
    )

    alerts = []

    if amount_drift:
        alerts.append("Transaction amount distribution has drifted significantly")

    if prediction_drift:
        alerts.append("Average fraud probability has drifted significantly")

    drift_detected = amount_drift or prediction_drift

    if not drift_detected:
        alerts.append("No significant drift detected")

    return {
        "drift_detected": drift_detected,
        "amount_drift": amount_drift,
        "prediction_drift": prediction_drift,
        "current_avg_amount": round(current_avg_amount, 2),
        "current_avg_fraud_probability": round(current_avg_fraud_prob, 4),
        "baseline_avg_amount": baseline_avg_amount,
        "baseline_avg_fraud_probability": baseline_avg_fraud_prob,
        "alerts": alerts
    }