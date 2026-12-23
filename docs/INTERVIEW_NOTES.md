# Interview notes: GeoSurvey Land Stability MLOps demo

## 30-second pitch

"This is an end-to-end MLOps pipeline for a small regression problem: predicting a land stability score from slope, rainfall, soil depth and vegetation. Training compares several models with a fixed split and 5-fold cross-validation, and every run is logged to MLflow. The chosen run gets registered in the MLflow Model Registry with a `champion` alias. The model is saved as one artefact plus a metadata file and served by a FastAPI service that validates inputs, reports its own health and logs latency per request. The service ships as a slim, non-root, multi-stage Docker image. There are 20 pytest tests and a CI workflow. It started as my MLOps lab exam, and I kept the exam's contract intact while making it production-shaped."

## Architecture walkthrough

1. **Config** (`src/config.py`): one place for paths, feature ranges, MLflow settings and the port. Everything can be overridden with an env var, so the same code runs locally, in tests (temp dirs) and in Docker.
2. **Training** (`src/train.py`):
   - `load_data` checks that the required columns exist and that there are no NaNs.
   - It uses the 80/20 split with `random_state=42` that the brief mandates.
   - Each candidate is fitted on the training split, scored on the hold-out split, and also scored with 5-fold CV over all the data (`clone` makes sure CV doesn't reuse the fitted model).
   - Runs are logged to MLflow with params, metrics, tags, signature and input example.
   - The best model by the selection metric is written to `models/best_model.joblib` plus `metadata.json`.
3. **Registry** (`src/register_model.py`): reads `run_id` from the metadata, registers `runs:/<id>/model`, and sets the `champion` alias. MLflow 2.9+ deprecated stages in favour of aliases.
4. **Serving** (`src/predictor.py`, `src/api.py`):
   - `Predictor` loads the model once, in the FastAPI `lifespan` hook.
   - It predicts from a DataFrame with named columns, so feature order can't silently drift.
   - The API exposes `/health`, `/model`, `/infer` and `/infer/batch`.
5. **Packaging**: the `deps` stage builds a venv, and the `base` stage copies only the venv, `src/` and `models/`. It has two targets: `api` (default, with a HEALTHCHECK) and `cli`.

## Key design decisions and trade-offs

| Decision | Why | Trade-off |
|---|---|---|
| Serving reads a local artefact, not the registry | The API has no runtime dependency on MLflow. The image is smaller (no MLflow) and it starts even if tracking is down | Promoting a new model means rebuilding the image. That's a feature (immutable images) but slower to roll out |
| `metadata.json` next to the model | `/model` can report which run and metrics are live. It also makes debugging and audits easy | Two files have to stay in sync. Training always writes both together |
| Model loaded at startup; missing model → `unhealthy` + 503 | No per-request disk I/O. Orchestrators see a clear health signal instead of a crash loop | The model can't be swapped without a restart |
| Pydantic `ge/le` ranges + `extra="forbid"` | Out-of-distribution or typo'd inputs fail loudly with 422 instead of giving a silent bad prediction | Strict. A new optional field needs an API change |
| Proof-file writes made opt-in (`RECORD_RESULTS=1`) | The original wrote a file on every request: a side effect, a race condition and a read-only-filesystem problem | Reproducing the exam output needs one extra env var |
| Tests train into temp dirs with `--no-mlflow` | Fast (about 1 s) and hermetic. Committed artefacts are never overwritten | MLflow logging itself isn't covered by unit tests. It's exercised by `make train` |
| Kept the brief's selection rule as the default | The CIE contract stays reproducible (RF RMSE 14.0344, prediction 54.6953) | The default served model isn't the best one. `--select-from all` fixes that |

## Measured results (25 rows; hold-out = 5 rows; CV = 5-fold)

| Model | Hold-out RMSE | CV RMSE |
|---|---|---|
| SVR (unscaled, brief) | 21.44 | 19.30 ± 3.22 |
| RandomForest (brief, served) | 14.03 | 10.10 ± 2.08 |
| SVR + StandardScaler | 5.03 | 6.45 ± 1.07 |
| Ridge + StandardScaler | 7.64 | 7.48 ± 1.45 |

Other measured facts: the reference input `{31.9, 315.3, 2.4, 0.6}` gives a prediction of **54.6953**, matching the original exam output. The Docker image content size is about 155 MB. The test suite has 20 tests and runs in about 1.2 s.

## Likely interview questions

**Q: Why did SVR do so badly in the original comparison?**
The RBF kernel works on Euclidean distance. Rainfall ranges over hundreds and vegetation index ranges from 0.1 to 0.9, so distance is almost all rainfall. Putting a `StandardScaler` in a `Pipeline` brought CV RMSE from 19.3 down to 6.5, which beats RandomForest. Scaling sits inside the pipeline so it's fit only on the training folds, which avoids leakage.

**Q: Why use cross-validation if the brief fixed the split?**
A 5-row test set is very noisy, because one unusual row moves RMSE a lot. CV uses every row as test data once and gives a mean ± std. I kept the brief's hold-out metric for the exam output and logged CV next to it.

**Q: Why not serve the scaled SVR, then?**
The served model is a flag (`--select-from all --metric cv_rmse_mean`). The default keeps the exam's rule so the submission stays reproducible. In a real project I'd switch the default and gate promotion on CV RMSE.

**Q: What does MLflow give you here?**
- Each run's params, metrics, environment (`requirements.txt`/`conda.yaml`) and model artefact with its input signature.
- A UI to compare runs.
- A registry with versions and aliases, so "which model is in production" has one answer: `@champion`.

**Q: How would you deploy a new model version?**
1. Retrain, which creates a new run.
2. A CI check compares its CV RMSE with the current champion's.
3. If it's better, register it and move the `champion` alias.
4. Build a new image tagged with the model version.
5. Roll it out, with `/health` gating the rollout.
6. Roll back by moving the alias back or redeploying the previous image.

**Q: How do you know the container is healthy?**
The Dockerfile `HEALTHCHECK` calls `/health`, which reports `model_loaded`. If loading fails, the app stays up and returns `unhealthy`, and `/infer` returns 503. So the platform can tell "app crashed" apart from "model missing".

**Q: Why multi-stage Docker?**
The builder stage creates a venv. The final stage copies only that venv and the code, with no pip cache and no build tools, and runs as a non-root user. The `cli` and `api` targets share all layers, so building both is cheap.

**Q: Why is pickle/joblib a security concern?**
Unpickling can run arbitrary code. We only load artefacts we produced. Alternatives are `skops` or ONNX for untrusted sources.

**Q: What would you monitor in production?**
- Request rate, latency (already logged per request with a request id) and error/422 rates.
- Prediction distribution, plus input drift per feature (PSI or a KS test against the training data).
- Ground-truth feedback, when it arrives, to track live RMSE.

## What I'd improve next

- Load `models:/geosurvey-land-stability-score-predictor@champion` at startup, with the baked-in file as a fallback.
- Hyperparameter search using MLflow nested runs, and promotion gated on CV RMSE.
- Prometheus `/metrics`, prediction logging and a drift report.
- A retraining pipeline (scheduled, or triggered by new data) with a data validation step (for example, pandera).
- Auth (an API key) and rate limiting on the API.
