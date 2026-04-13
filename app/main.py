from fastapi import FastAPI
from app.api.routes import router

app = FastAPI(
    title="Fraud Detection API",
    description="Real-time transaction fraud scoring API using ML models",
    version="1.0.0"
)

app.include_router(router)

@app.get("/")
def root():
    return {"message": "Fraud Detection API is running successfully"}