# AI Interview Coach

An end-to-end mock interview preparation and coaching platform combining resume/job-description alignment, structured interview sessions, multimodal delivery analysis, and progress tracking.

---

## Main Features

- **Resume & Job Description Analysis**: Upload PDF/DOCX resumes and paste target job descriptions to extract skills and tailor interview questions.
- **Role-Based & Adaptive Question Generation**: Uses curated role question banks (`data/processed/role_question_bank.jsonl` and `backend/data/processed/`) with optional Gemini integration.
- **Multimodal Mock Interviews**: Capture audio/video responses in the browser, transcribe speech, and analyze linguistic structure, pacing, and surface visual cues (framing, head pose, gaze proxy, facial expression distributions).
- **Coaching Reports & Replay**: Detailed per-session results, strongest/focus breakdowns, weakness mapping, and session history/replay.
- **Practice Modes & Smart Scheduler**: Targeted practice drills, configurable interview modes, and scheduled interview reminders (in-app + optional SMTP email).
- **ML Governance & Dataset Tools**: Admin governance views, dataset quality/annotation workflows, and model provenance manifests.

---

## Technology Stack

- **Backend**: Python 3.11+, FastAPI (`0.110.1`), Uvicorn, SQLAlchemy 2.0, Alembic, PostgreSQL 15 (`psycopg2-binary`), Pydantic v2.
- **Frontend**: React 19, TypeScript, Vite (`8.2.2`), Tailwind CSS, `@designcodeio/threeui`, Three.js, Axios, React Router.
- **ML / Vision / Audio**: MediaPipe (`0.10.14`), OpenCV (`opencv-python`), PyAV (`av`), ONNX Runtime (`1.31.1`), PyTorch (`2.15.0+cpu`), scikit-learn (`1.3.2`), pandas, pyarrow.
- **Optional External APIs**: Google Gemini (`google-genai`), Deepgram, SMTP relay.

---

## Architecture Overview

```text
ai-interview-coach/
├── backend/                 # FastAPI application, Alembic migrations, services, and pytest suite
│   ├── alembic/             # Database schema migrations
│   ├── app/
│   │   ├── api/v1/          # REST endpoints (auth, interviews, jobs, resume, scheduler, admin, etc.)
│   │   ├── core/            # Config, JWT security, upload guards, middleware
│   │   ├── db/              # SQLAlchemy engine & session setup
│   │   ├── models/          # ORM models
│   │   ├── schemas/         # Pydantic request/response schemas
│   │   └── services/        # Evaluation, question, vision, expression, parser, and scheduler engines
│   ├── data/                # Curated question banks, annotations, and small training datasets
│   ├── scripts/             # Offline ML training, fairness, and leakage evaluation scripts
│   ├── tests/               # Backend, frontend-contract, and ML test suites
│   └── requirements.txt     # Backend Python dependencies
├── frontend/                # React + TypeScript + Vite web client
│   ├── src/pages/           # Dashboard, Interview, Results, Practice, WeaknessMap, History, Schedule, Settings, etc.
│   ├── package.json
│   └── package-lock.json
├── models/                  # Small runtime model artifacts & provenance manifests (fer2013.onnx, rf_model.pkl)
├── data/                    # Curated runtime role question bank & dataset registry
├── docs/                    # Dataset schema, annotation workflow, and training readiness docs
├── app/ & ml/               # Root-level compatibility shims for root-relative imports
├── docker-compose.yml       # Local PostgreSQL 15 service
└── .env.example             # Environment variable template
```

---

## Prerequisites

- **Python** 3.11+
- **Node.js** 20+ and **npm**
- **Docker & Docker Compose** (recommended for PostgreSQL 15) or a local PostgreSQL 15+ instance

---

## Setup & Configuration

### 1. Environment Variables

Copy `.env.example` to `.env` at the repository root and configure your values:

```bash
cp .env.example .env
```

Key variables:
- `POSTGRES_USER`, `POSTGRES_PASSWORD`, `POSTGRES_DB`, `POSTGRES_HOST`, `POSTGRES_PORT`, `DATABASE_URL`: PostgreSQL connection settings (default matches `docker-compose.yml`).
- `SECRET_KEY`: Strong random secret for JWT signing (required in `ENVIRONMENT=production`).
- `SCHEDULER_WORKER_SECRET`: Secret for `/reminders/process` background worker (at least 16 characters; required in `ENVIRONMENT=production`).
- `GOOGLE_API_KEY`, `GEMINI_MODEL`, `DEEPGRAM_API_KEY`: Optional external AI/transcription API keys.
- `SMTP_HOST`, `SMTP_PORT`, `SMTP_USE_TLS`, `SMTP_USER`, `SMTP_PASSWORD`, `SMTP_FROM`: Optional outbound email reminder settings.

> Never commit `.env` or real credentials. `.env` is excluded via `.gitignore`.

### 2. PostgreSQL (Docker)

```bash
docker compose up -d
```

### 3. Backend Setup & Database Migrations

```bash
cd backend
python -m venv .venv
```

Activate the virtual environment:
- **Windows (PowerShell)**: `.\.venv\Scripts\Activate.ps1`
- **macOS / Linux**: `source .venv/bin/activate`

Install dependencies and apply migrations:

```bash
pip install -r requirements.txt
alembic upgrade head
```

> **Note on OpenCV**: `backend/requirements.txt` pins `opencv-contrib-python==5.0.0.93` as the single OpenCV distribution required by `mediapipe==0.10.14` (OpenCV's packaging guidance recommends installing only one `cv2` wheel variant). No OpenCV GUI functions (`imshow`, `waitKey`) are used by the backend.

### 4. Frontend Setup

```bash
cd frontend
npm install
```

---

## Model & Dataset Requirements

- **Runtime Question Banks**: `data/processed/role_question_bank.jsonl` and `backend/data/processed/*.jsonl` are included in the repository and required by `question_engine.py`.
- **Runtime Models**: `models/fer2013.onnx`, `models/fer2013_manifest.json`, `models/rf_model.pkl`, `models/rf_model_manifest.json`, and `models/feature_pipeline.pkl` are included for runtime inference. If a model file is absent, `expression_engine.py` / `vision_engine.py` degrade gracefully and report `"status": "unavailable"`.
- **Excluded Large Datasets & Checkpoints**: Training checkpoints (`models/checkpoints_v2/`), the 1.15 GB `backend/data/datasets/ankshi_hr/` dataset, and `data/external/*.parquet` (FER-2013 parquet splits) are excluded from Git tracking. Offline ML leakage/retraining scripts under `backend/scripts/` and `test_expression_and_vision.py::test_leakage_free_v2` expect `data/external/*.parquet` to be populated locally when running offline ML evaluation.

---

## Running in Development

Start the backend API from `backend/`:

```bash
cd backend
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

Start the frontend dev server from `frontend/`:

```bash
cd frontend
npm run dev
```

The frontend runs on `http://localhost:5173` and connects to the backend API at `http://127.0.0.1:8000`.

---

## Testing & Verification

### Backend Tests

```bash
cd backend
pytest -q
```

> **Fresh-Clone Note**: All core API, security, auth, pipeline, and runtime tests run from a fresh clone using committed assets. Five offline ML/dataset tests (`test_dataset_download_and_loading` for the 1.15 GB `ankshi_hr` raw JSON, and the four FER-2013 parquet / `checkpoints_v2` verification tests in `tests/backend/test_expression_and_vision.py`) automatically `pytest.skip` with instructions when the excluded external datasets or training checkpoints are not present locally.

### Frontend Typecheck, Build, and Lint

```bash
cd frontend
npm run build
npm run lint
```

---

## Security & Privacy Notes

- **Upload Hardening**: Resume uploads (`POST /api/v1/resume/upload`) enforce bounded chunked streaming against `MAX_RESUME_UPLOAD_BYTES` (default 10 MB), filename sanitization against path traversal, extension allowlisting (`.pdf`, `.docx`), magic-byte and DOCX ZIP structure verification, and user-scoped storage paths.
- **Authentication & Startup Checks**: JWT bearer authentication (`PyJWT` + `bcrypt`), CORS origin configuration, and startup runtime configuration validation (`validate_runtime_configuration()`).
- **Local Artifacts**: User uploads (`uploads/`, `backend/uploads/`) and `.env` are excluded from version control.

---

## ML Governance & Experimental Vision Disclaimer

- The bundled facial expression ONNX model (`fer2013_emotion_cnn` v1.1.0 in `models/fer2013_manifest.json`) is marked **`"validation_status": "experimental"`** and is **not** a clinically or psychometrically validated production classifier.
- Observable surface cues (framing visibility, head pose orientation, iris gaze proxy, and facial expression distributions) are sensitive to lighting, camera angle, occlusion, and individual presentation styles.
- **Non-Diagnostic Framing**: Visual and behavioral metrics in this application are strictly surface-level delivery feedback for self-practice. They do **not** measure candidate confidence, competence, honesty, trustworthiness, or psychological state.

