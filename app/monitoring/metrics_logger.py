from datetime import datetime

# In-memory storage (simple for now)
prediction_logs = []


def log_prediction(transaction_data: dict, fraud_probability: float, decision: str):
    entry = {
        "timestamp": datetime.utcnow(),
        "fraud_probability": fraud_probability,
        "decision": decision,
        "amount": transaction_data.get("Amount", None)
    }

    prediction_logs.append(entry)
    print(f"[MONITORING] Logged prediction: {entry}")


def get_recent_logs(limit: int = 100):
    print(f"[MONITORING] Returning {len(prediction_logs[-limit:])} logs")
    return prediction_logs[-limit:]