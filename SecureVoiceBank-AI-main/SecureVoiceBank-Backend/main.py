from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from api.detection import router as detection_router
from api.signaling import router as signaling_router
from api.live_detection import router as live_detection_router, ws_router as live_ws_router
from api.callshield import router as callshield_router
from models.shared import get_detector, init_detector


@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_detector()
    yield


app = FastAPI(
    title="SecureVoiceBank",
    description="SecureVoiceBank AI-Powered Voice Cloning Detection System",
    version="0.2.0",
    lifespan=lifespan,
)


@app.get("/api/health")
async def health_check():
    det = get_detector()
    return {
        "status": "ok" if det.ready else "degraded",
        "service": "SecureVoiceBank backend",
        "model": "DF-Arena 1B",
        "model_ready": det.ready,
        "device": det.device,
        "warmup_ms": det.warmup_ms,
        "threshold": round(det.calibration.threshold * 100.0, 2),
        "load_error": det.load_error,
    }


# ============================================================
# CORS
# ============================================================

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:5175",
        "http://127.0.0.1:5175",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def root():
    return {
        "project": "SecureVoiceBank",
        "status": "running",
        "message": "Voice detection backend is online",
    }


app.include_router(detection_router, prefix="/api")
app.include_router(live_detection_router, prefix="/api")
# Register dedicated WebSocket routes BEFORE the wildcard /ws/{room_id} signaling route
app.include_router(live_ws_router)
app.include_router(callshield_router)
app.include_router(signaling_router)
