# GeoSurvey Land Stability: an end-to-end MLOps demo

> Train, track, version, containerise and serve a regression model that predicts a site's **land stability score** from slope, rainfall, soil depth and vegetation cover.

![Python](https://img.shields.io/badge/python-3.12-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.8-orange)
![MLflow](https://img.shields.io/badge/MLflow-3.11-0194E2)
![FastAPI](https://img.shields.io/badge/FastAPI-serving-009688)
![Docker](https://img.shields.io/badge/docker-multi--stage-2496ED)
[![CI](https://github.com/sg2006-developer/Internals_Basics/actions/workflows/ci.yml/badge.svg)](https://github.com/sg2006-developer/Internals_Basics/actions/workflows/ci.yml)
![tests](https://img.shields.io/badge/tests-20%20passing-brightgreen)

This started as my **MLOps Lab CIE** submission (BMSCE, 2026). The brief had four tasks: experiment tracking, Docker packaging, FastAPI serving and model registration. I've since cleaned it up into a small, production-shaped MLOps project. The lab's contract still holds: the folder name, the file names, the `results/*.json` schemas, port 8888 and the exact `/health` body are unchanged.

| API docs (Swagger) | MLflow experiment |
|---|---|
| ![API docs](docs/screenshots/api-docs.png) | ![MLflow runs](docs/screenshots/mlflow-runs.png) |

---

## Features

- **Reproducible training** (`src/train.py`): fixed 80/20 split with `random_state=42`. It compares SVR and RandomForest (as the brief requires) plus two extra candidates, a scaled SVR and Ridge. Metrics are hold-out MAE, RMSE, R² and **5-fold CV RMSE**.
- **Experiment tracking with MLflow**: every run logs params, metrics, a `priority=high` tag, a model signature and an input example to a local SQLite store.
- **Model registry**: `src/register_model.py` registers the served run as `geosurvey-land-stability-score-predictor` and points the `champion` alias at it.
- **One artefact contract**: `models/best_model.joblib` and `models/metadata.json` (model name, run id, features, metrics, sklearn version, timestamp). The API and the CLI both load it through one `Predictor` class.
- **FastAPI service**: `/health`, `/model`, `/infer`, `/infer/batch`. Pydantic range validation returns 422 and unknown fields are rejected. If the model is missing, the service reports itself unhealthy and returns 503. Every request gets a request id and a latency log line.
- **CLI predictor**: `src/predict_cli.py`, the CIE Task 2 image.
- **Docker**: a multi-stage `Dockerfile` with `api` (default) and `cli` targets. It runs as a non-root user, has a `HEALTHCHECK`, and ships only the serving dependencies (MLflow isn't in the image). `docker-compose.yml` includes an optional MLflow UI profile.
- **Quality**: 20 pytest tests covering training, the API and the CLI, plus ruff lint/format and a GitHub Actions workflow.

## Tech stack

Python 3.12 · scikit-learn 1.8 · pandas · MLflow 3.11 · FastAPI + Uvicorn · Pydantic v2 · pytest · ruff · Docker · uv

---

## Architecture

```mermaid
flowchart LR
    subgraph Training ["Training pipeline (offline)"]
        D[(data/training_data.csv<br/>25 rows)] --> V[load + validate columns]
        V --> S[train_test_split<br/>80/20, rs=42]
        S --> C1[SVR]
        S --> C2[RandomForest]
        S --> C3[SVR_scaled]
        S --> C4[Ridge]
        C1 & C2 & C3 & C4 --> E[evaluate<br/>MAE · RMSE · R² · 5-fold CV]
        E --> SEL{select best<br/>by RMSE}
    end

    E -- params, metrics, model --> MLF[(MLflow tracking<br/>sqlite + mlruns/)]
    SEL --> ART[models/best_model.joblib<br/>models/metadata.json]
    SEL --> RES[results/step1_s1.json<br/>results/model_comparison.json]
    ART -- run_id --> REG[register_model.py]
    REG --> MR[(MLflow Model Registry<br/>alias: champion)]

    subgraph Serving ["Serving (Docker image)"]
        ART --> P[Predictor]
        P --> API[FastAPI :8888<br/>/health /model /infer /infer/batch]
        P --> CLI[predict_cli.py]
    end
```

### Request flow

```mermaid
sequenceDiagram
    participant C as Client
    participant M as Middleware
    participant V as Pydantic
    participant P as Predictor (loaded at startup)

    C->>M: POST /infer {slope, rainfall, soil_depth, vegetation}
    M->>V: validate ranges, reject extra fields
    alt invalid
        V-->>C: 422 + field errors
    else model not loaded
        M-->>C: 503 model not loaded
    else ok
        V->>P: predict_one(features) (ordered DataFrame)
        P-->>C: 200 {"prediction": 54.6953}
    end
    M-->>M: log method, path, status, latency, x-request-id
```

---

## Getting started

### Prerequisites
- Python 3.12 and [uv](https://docs.astral.sh/uv/) (or plain `venv` + `pip`)
- Docker (optional)

### Local setup

```bash
cd MLOPs_Lab_CIE
make setup            # .venv with train + dev deps
make train            # trains 4 candidates, logs to MLflow, writes models/ and results/
make register         # registers the served run, sets alias "champion"
make serve            # API on http://localhost:8888 (Swagger at /docs)
make predict          # CLI with the CIE reference input
make mlflow-ui        # http://localhost:5000
```

Without `make`:

```bash
uv venv -p 3.12 .venv && uv pip install -p .venv -r requirements-train.txt -r requirements-dev.txt
.venv/bin/python -m src.train            # add --no-mlflow for a fast run without tracking
.venv/bin/uvicorn src.api:app --port 8888
```

`python -m src.train --select-from all --metric cv_rmse_mean` lets the extra candidates compete for the served slot. See the results below for why that matters.

### Environment variables

All of them are optional. See `MLOPs_Lab_CIE/.env.example`.

| Variable | Default | Purpose |
|---|---|---|
| `API_PORT` | `8888` | Port for `python -m src.api` / compose |
| `MLFLOW_TRACKING_URI` | `sqlite:///<project>/mlflow.db` | Tracking backend; set a remote server URL in prod |
| `MLFLOW_EXPERIMENT_NAME` | `geosurvey-land-stability-score` | Experiment name |
| `REGISTERED_MODEL_NAME` | `geosurvey-land-stability-score-predictor` | Registry name |
| `CV_FOLDS` | `5` | K for cross-validation |
| `DATA_PATH` / `MODELS_DIR` / `RESULTS_DIR` | project folders | Override I/O locations |
| `RECORD_RESULTS` | `0` | `1` makes `/infer` and the CLI write the CIE proof JSONs |

### Run with Docker

```bash
cd MLOPs_Lab_CIE
docker build -t geosurvey-api .                              # API (default target)
docker run --rm --cpus=2 -p 8888:8888 geosurvey-api

docker build --target cli -t geosurvey-predictor:v1 .        # CIE Task 2 CLI image
docker run --rm geosurvey-predictor:v1 --slope_degrees 31.9 --rainfall_mm 315.3 \
  --soil_depth_m 2.4 --vegetation_index 0.6

docker compose up --build                                    # API
docker compose --profile tracking up                         # + MLflow UI on :5000
```

### Tests and lint

```bash
cd MLOPs_Lab_CIE
make test      # 20 tests: training contract and reproducibility, API (200/422/503, batch), CLI
make lint      # ruff check + ruff format --check
```

The tests train into temporary directories without MLflow, so they never overwrite the committed `models/` or `results/`.

**CI:** `.github/workflows/ci.yml` runs lint → test → Docker build plus smoke test on every push and pull request.

---

## API reference

| Method | Path | Body | Response |
|---|---|---|---|
| GET | `/health` | | `{"status": "healthy", "model_loaded": true}` (or `unhealthy`/`false`) |
| GET | `/model` | | Contents of `models/metadata.json` |
| POST | `/infer` | `{"slope_degrees": 31.9, "rainfall_mm": 315.3, "soil_depth_m": 2.4, "vegetation_index": 0.6}` | `{"prediction": 54.6953}` |
| POST | `/infer/batch` | `{"instances": [<features>, ...]}` (1–1000 items) | `{"predictions": [...], "model_name": "RandomForest"}` |

Valid ranges: slope 5–45°, rainfall 50–500 mm, soil depth 0.5–5 m, vegetation index 0.1–0.9. Anything outside them returns **422**.

```bash
curl -s -X POST localhost:8888/infer -H 'content-type: application/json' \
  -d '{"slope_degrees":31.9,"rainfall_mm":315.3,"soil_depth_m":2.4,"vegetation_index":0.6}'
```

---

## How it works

**The problem.** Predict a continuous `land_stability_score` (roughly 5–85) from four site measurements. The dataset is tiny: 25 rows from the exam brief, which must not be modified.

**The models.**
- **SVR (RBF kernel)** predicts from distances between points. With raw features, `rainfall_mm` (50–500) swamps `vegetation_index` (0.1–0.9), so the kernel effectively sees only rainfall.
- **RandomForest** averages 100 decision trees. Trees split on one feature at a time, so feature scale doesn't matter.
- **SVR_scaled** is the same SVR behind a `StandardScaler` in a single `Pipeline`, so scaling is learned only on the training fold.
- **Ridge** is a regularised linear baseline.

**Results** (measured, from `results/model_comparison.json`; hold-out = 5 rows, CV = 5-fold over all 25):

| Model | Hold-out MAE | Hold-out RMSE | R² | CV RMSE (mean ± std) |
|---|---|---|---|---|
| SVR (brief) | 16.21 | 21.44 | 0.20 | 19.30 ± 3.22 |
| **RandomForest (brief, served)** | 11.69 | 14.03 | 0.66 | 10.10 ± 2.08 |
| SVR_scaled | **4.60** | **5.03** | **0.96** | **6.45 ± 1.07** |
| Ridge | 5.64 | 7.64 | 0.90 | 7.48 ± 1.45 |

The brief only compares the unscaled SVR with RandomForest, so RandomForest is served by default and the RF numbers exactly match the original submission. Adding one `StandardScaler` cuts SVR's CV RMSE by about 3×, and the scaled SVR beats RandomForest on every metric. The strong Ridge result suggests the relationship is mostly linear. With only 25 rows, treat the 5-row hold-out numbers as noisy. CV is the more trustworthy comparison.

---

## Project structure

```
Internals_Basics/
├── README.md
├── docs/
│   ├── INTERVIEW_NOTES.md
│   └── screenshots/                 # api-docs.png, mlflow-runs.png
├── .github/workflows/ci.yml         # lint, test, Docker build + smoke test
└── MLOPs_Lab_CIE/                   # folder name fixed by the CIE brief
    ├── data/training_data.csv       # provided, do not modify
    ├── src/
    │   ├── config.py                # env-driven settings, feature ranges
    │   ├── train.py                 # training + MLflow tracking (Task 1)
    │   ├── predictor.py             # shared model loader/predictor
    │   ├── predict_cli.py           # CLI (Task 2)
    │   ├── api.py                   # FastAPI service (Task 3)
    │   └── register_model.py        # MLflow registry (Task 4)
    ├── models/                      # best_model.joblib + metadata.json
    ├── results/                     # step*.json (CIE proof files) + model_comparison.json
    ├── tests/                       # pytest suite
    ├── Dockerfile · docker-compose.yml · .dockerignore
    ├── Makefile · pyproject.toml · .env.example
    └── requirements.txt (serve) · requirements-train.txt · requirements-dev.txt
```

`results/step2_s3.json`, `step3_s4.json` and `step4_s6.json` are the original exam-day proof files. `make register` regenerates `step4_s6.json` against your local registry.

---

## Deployment notes

- **Render / Railway / Fly.io:** point the service at `MLOPs_Lab_CIE/Dockerfile` (target `api`), expose port 8888, and use `/health` as the health check path. The image needs no secrets.
- **EC2 / any VM:** `docker compose up -d --build`. Put Nginx or a load balancer in front for TLS.
- **Tracking in a team:** run a shared MLflow server (Postgres backend plus S3 artifacts) and set `MLFLOW_TRACKING_URI`. Because serving depends only on the `models/` artefact, the API keeps working if MLflow is down.

## Limitations

- 25 training rows. The metrics show the pipeline works, not that the model is ready for real geotechnical decisions.
- The model is baked into the image at build time. There is no hot reload from the registry.
- No auth or rate limiting on the API, and no drift monitoring yet.
- Models are pickled with joblib, so only load artefacts you trust.

## Future work

- Serve the `champion` alias straight from the registry (`models:/<name>@champion`) instead of a file.
- Add hyperparameter search (GridSearchCV inside MLflow nested runs) and make `--select-from all` the default.
- Add prediction logging and input-drift checks (for example, a PSI per feature), plus Prometheus metrics.
- Add a retraining workflow triggered by new data, with a CI gate that blocks promotion if CV RMSE regresses.
