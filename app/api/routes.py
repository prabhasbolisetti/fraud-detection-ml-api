from fastapi import APIRouter
from app.schemas.request_schema import TransactionRequest
from app.schemas.response_schema import PredictionResponse
from app.services.prediction_service import predict_fraud
from app.monitoring.monitor_service import get_monitoring_summary
from app.monitoring.drift_detector import detect_drift

router = APIRouter()

@router.get("/health")
def health_check():
    return {"status": "ok", "message": "Fraud Detection API is healthy"}

@router.post("/predict", response_model=PredictionResponse)
def predict(transaction: TransactionRequest):
    return predict_fraud(transaction)

@router.get("/monitoring/summary")
def monitoring_summary():
    return get_monitoring_summary()

@router.get("/monitoring/drift")
def monitoring_drift():
    return detect_drift()