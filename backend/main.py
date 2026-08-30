from fastapi import FastAPI

from api.routes import router

app = FastAPI(
    title="SatQuery AI",
    description="Backend for multimodal remote sensing image analysis",
    version="0.1.0",
)
app.include_router(router)

@app.get("/")
def root():
    return {
        "name": "SatQuery AI",
        "status": "running",
        "version": "0.1.0",
    }


@app.get("/api/v1/health")
def health():
    return {
        "status": "ok",
        "service": "satquery-ai-backend",
        "version": "0.1.0",
    }