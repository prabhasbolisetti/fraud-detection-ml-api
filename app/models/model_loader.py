import joblib
from app.core.logger import get_logger
from app.core.config import MODEL_PATH

logger = get_logger("model_loader")

_model = None


def get_model():
    global _model

    if _model is None:
        logger.info(f"Loading model from {MODEL_PATH}")
        _model = joblib.load(MODEL_PATH)

    return _model