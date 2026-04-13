import pandas as pd

from app.schemas.request_schema import TransactionRequest
from app.schemas.response_schema import PredictionResponse
from app.core.logger import get_logger
from app.core.config import REVIEW_THRESHOLD, BLOCK_THRESHOLD
from app.models.model_loader import get_model
from app.monitoring.metrics_logger import log_prediction

logger = get_logger("prediction_service")


def predict_fraud(transaction: TransactionRequest) -> PredictionResponse:
    logger.info("Received transaction for fraud prediction")

    model = get_model()

    # Convert request into DataFrame (exact model input shape)
    input_df = pd.DataFrame([transaction.model_dump()])

    # Real ML probability
    fraud_probability = float(model.predict_proba(input_df)[0][1])

    # ✅ FIXED: correct indentation
    triggered_rules = []

    # Lightweight explanation layer
    if transaction.Amount > 5000:
        triggered_rules.append("High transaction amount")
    if abs(transaction.V14) > 2:
        triggered_rules.append("Unusual V14 feature pattern")
    if abs(transaction.V10) > 2:
        triggered_rules.append("Unusual V10 feature pattern")
    if fraud_probability >= BLOCK_THRESHOLD:
        triggered_rules.append("High model fraud confidence")

    # Threshold-based decisioning
    if fraud_probability >= BLOCK_THRESHOLD:
        risk_level = "high"
        decision = "block"
        message = "Transaction shows strong fraud indicators"
    elif fraud_probability >= REVIEW_THRESHOLD:
        risk_level = "medium"
        decision = "review"
        message = "Transaction requires manual review"
    else:
        risk_level = "low"
        decision = "approve"
        message = "Transaction appears safe"

    # Improve explanation consistency
    if decision == "approve" and not triggered_rules:
        triggered_rules = ["No major fraud signals detected"]

    logger.info(
        f"Fraud probability: {fraud_probability:.4f}, Decision: {decision}"
    )

    log_prediction(
        transaction_data=transaction.model_dump(),
        fraud_probability=fraud_probability,
        decision=decision
    )

    return PredictionResponse(
        fraud_probability=fraud_probability,
        risk_level=risk_level,
        decision=decision,
        message=message,
        triggered_rules=triggered_rules
    )