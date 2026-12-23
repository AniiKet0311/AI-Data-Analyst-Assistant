
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.datasets import router as datasets_router
from app.api.assistant import router as assistant_router
from app.api.forecasting import router as forecasting_router
from app.api.anomaly import router as anomaly_router
from app.api.reports import router as reports_router

app = FastAPI(
    title="AI Business Analyst Assistant API",
    description="Backend API for business data analytics and insights.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(datasets_router)
app.include_router(assistant_router)
app.include_router(forecasting_router)
app.include_router(anomaly_router)
app.include_router(reports_router)


@app.get("/")
def home():
    return {
        "message": "AI Business Analyst Assistant API is running",
        "status": "success",
    }


@app.get("/api/health")
def health_check():
    return {
        "status": "healthy",
        "service": "AI Business Analyst Assistant",
    }
