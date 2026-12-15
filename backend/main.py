import uvicorn
import os
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.config import settings
from app.routes import predict, train, models, explain, data

app = FastAPI(
    title=settings.PROJECT_NAME,
    description="Machine Learning Predictor for Google Cluster Trace workload task runtimes.",
    version="1.0.0"
)

allowed_origins = [
    origin.strip()
    for origin in os.getenv("CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173").split(",")
    if origin.strip()
]

# Configure CORS for the local frontend by default; deployments can supply their own origins.
app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include Routers
app.include_router(predict.router, prefix=settings.API_V1_STR, tags=["predictions"])
app.include_router(train.router, prefix=settings.API_V1_STR, tags=["training"])
app.include_router(models.router, prefix=settings.API_V1_STR, tags=["models"])
app.include_router(explain.router, prefix=settings.API_V1_STR, tags=["explainability"])
app.include_router(data.router, prefix=settings.API_V1_STR, tags=["dataset"])

@app.get("/")
def read_root():
    return {
        "status": "healthy",
        "service": settings.PROJECT_NAME,
        "api_prefix": settings.API_V1_STR,
        "docs_url": "/docs"
    }

@app.get("/health")
def health_check():
    return {"status": "healthy"}

if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=int(os.getenv("PORT", "8000")),
        reload=os.getenv("ENVIRONMENT", "development") == "development",
    )
