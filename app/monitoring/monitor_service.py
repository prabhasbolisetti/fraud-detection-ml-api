from collections import Counter
from app.monitoring.metrics_logger import get_recent_logs


def get_monitoring_summary(limit: int = 100):
    logs = get_recent_logs(limit=limit)

    if not logs:
        return {
            "total_predictions": 0,
            "avg_fraud_probability": 0.0,
            "avg_amount": 0.0,
            "approve_rate": 0.0,
            "review_rate": 0.0,
            "block_rate": 0.0
        }

    total = len(logs)

    avg_fraud_probability = sum(log["fraud_probability"] for log in logs) / total

    amounts = [log["amount"] for log in logs if log["amount"] is not None]
    avg_amount = sum(amounts) / len(amounts) if amounts else 0.0

    decision_counts = Counter(log["decision"] for log in logs)

    return {
        "total_predictions": total,
        "avg_fraud_probability": round(avg_fraud_probability, 4),
        "avg_amount": round(avg_amount, 2),
        "approve_rate": round(decision_counts.get("approve", 0) / total, 4),
        "review_rate": round(decision_counts.get("review", 0) / total, 4),
        "block_rate": round(decision_counts.get("block", 0) / total, 4)
    }