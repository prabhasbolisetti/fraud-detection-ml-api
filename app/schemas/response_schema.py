from pydantic import BaseModel
from typing import Literal,List

class PredictionResponse(BaseModel):
    fraud_probability: float
    risk_level: Literal["low", "medium", "high"]
    decision: Literal["approve", "review", "block"]
    message: str
    triggered_rules : List[str]