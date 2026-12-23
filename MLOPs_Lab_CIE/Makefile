PY ?= .venv/bin/python
TEST_INPUT = --slope_degrees 31.9 --rainfall_mm 315.3 --soil_depth_m 2.4 --vegetation_index 0.6

.PHONY: setup train train-fast register serve predict mlflow-ui test lint format docker-build docker-run docker-cli clean

setup:            ## create venv and install train + dev deps
	uv venv -p 3.12 .venv && uv pip install -p .venv -r requirements-train.txt -r requirements-dev.txt

train:            ## train all candidates, log to MLflow, save best model
	$(PY) -m src.train

train-fast:       ## train without MLflow
	$(PY) -m src.train --no-mlflow

register:         ## register served model in the MLflow registry (alias: champion)
	$(PY) -m src.register_model

serve:            ## run the API on :8888
	$(PY) -m uvicorn src.api:app --host 0.0.0.0 --port 8888 --reload

predict:          ## CLI prediction with the CIE reference input
	$(PY) -m src.predict_cli $(TEST_INPUT)

mlflow-ui:        ## browse runs at http://localhost:5000
	.venv/bin/mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000

test:
	$(PY) -m pytest

lint:
	.venv/bin/ruff check . && .venv/bin/ruff format --check .

format:
	.venv/bin/ruff check --fix . && .venv/bin/ruff format .

docker-build:
	docker build --target api -t geosurvey-api .
	docker build --target cli -t geosurvey-predictor:v1 .

docker-run:
	docker run --rm --cpus=2 -p 8888:8888 geosurvey-api

docker-cli:
	docker run --rm geosurvey-predictor:v1 $(TEST_INPUT)

clean:
	rm -rf .pytest_cache .ruff_cache **/__pycache__
