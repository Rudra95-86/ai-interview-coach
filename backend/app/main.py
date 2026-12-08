import asyncio
from contextlib import asynccontextmanager
import os
# Configure Google C++ logging level before any native MediaPipe/TFLite imports (0=INFO, 1=WARNING, 2=ERROR, 3=FATAL)
os.environ.setdefault("GLOG_minloglevel", "2")

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv
from app.api.v1.endpoints import auth, resume, jobs, interviews, roles
from app.api.v1.endpoints import dataset
from app.api.v1.endpoints import scoring
from app.api.v1.endpoints import feedback
from app.api.v1.endpoints import improvement
from app.api.v1.endpoints import weakness
from app.api.v1.endpoints import progress
from app.api.v1.endpoints import replay
from app.api.v1.endpoints import practice
from app.api.v1.endpoints import modes
from app.api.v1.endpoints import admin
from app.api.v1.endpoints import scheduler
from app.core.config import validate_runtime_configuration
from app.core.security_middleware import SecurityHeadersMiddleware
from app.services.reminder_worker import run_reminder_worker_loop

load_dotenv()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    validate_runtime_configuration()
    stop_event = asyncio.Event()
    worker_task = None
    enable_worker = os.getenv("ENABLE_REMINDER_WORKER", "true").strip().lower() in {"1", "true", "yes"}
    interval = max(10, int(os.getenv("SCHEDULER_WORKER_INTERVAL_SECONDS", "60")))
    if enable_worker and not os.getenv("PYTEST_CURRENT_TEST"):
        worker_task = asyncio.create_task(run_reminder_worker_loop(stop_event, interval_seconds=interval))
    try:
        yield
    finally:
        stop_event.set()
        if worker_task is not None:
            worker_task.cancel()
            try:
                await worker_task
            except asyncio.CancelledError:
                pass


app = FastAPI(title="AI Interview Coach API", version="0.1.0", lifespan=lifespan)
app.add_middleware(SecurityHeadersMiddleware)

FRONTEND_URL = os.getenv("FRONTEND_URL", "http://localhost:5173")
ALLOWED_ORIGINS = list(
    dict.fromkeys(
        [
            FRONTEND_URL,
            "http://localhost:5173",
            "http://localhost:5174",
            "http://127.0.0.1:5173",
            "http://127.0.0.1:5174",
        ]
    )
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_origin_regex=r"^https?://(localhost|127\.0\.0\.1|\[::1\])(:\d+)?$",
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type", "Accept"],
)

app.include_router(auth.router, prefix="/api/v1/auth", tags=["auth"])
app.include_router(resume.router, prefix="/api/v1/resume", tags=["resume"])
app.include_router(jobs.router, prefix="/api/v1/jobs", tags=["jobs"])
app.include_router(interviews.router, prefix="/api/v1/interviews", tags=["interviews"])
app.include_router(dataset.router, prefix="/api/v1/dataset", tags=["dataset"])
app.include_router(scoring.router, prefix="/api/v1/scoring", tags=["scoring"])
app.include_router(feedback.router, prefix="/api/v1/feedback", tags=["feedback"])
app.include_router(improvement.router, prefix="/api/v1/improvement", tags=["improvement"])
app.include_router(weakness.router, prefix="/api/v1/weakness", tags=["weakness map"])
app.include_router(progress.router, prefix="/api/v1/progress", tags=["progress"])
app.include_router(replay.router, prefix="/api/v1/replay", tags=["replay"])
app.include_router(practice.router, prefix="/api/v1/practice", tags=["practice plan"])
app.include_router(modes.router, prefix="/api/v1/modes", tags=["interview modes"])
app.include_router(admin.router, prefix="/api/v1/admin", tags=["admin dashboard"])
app.include_router(roles.router, prefix="/api/v1/roles", tags=["roles"])
app.include_router(scheduler.router, prefix="/api/v1/scheduler", tags=["scheduler"])

@app.get("/api/health")
async def health_check():
    return {"status": "healthy", "service": "ai-interview-coach-api"}