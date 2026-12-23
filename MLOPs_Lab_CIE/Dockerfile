# syntax=docker/dockerfile:1
# Multi-stage build with two runnable targets:
#   api (default) : FastAPI service on :8888    docker build -t geosurvey-api .
#   cli           : CIE Task 2 CLI predictor    docker build --target cli -t geosurvey-predictor:v1 .
# Only serving deps are installed; MLflow stays out of the image.

FROM python:3.12-slim AS deps
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"
COPY requirements.txt .
RUN pip install -r requirements.txt

FROM python:3.12-slim AS base
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PATH="/opt/venv/bin:$PATH"
RUN useradd --create-home --uid 10001 app
WORKDIR /app
COPY --from=deps /opt/venv /opt/venv
COPY src/ src/
COPY models/ models/
USER app

FROM base AS cli
ENTRYPOINT ["python", "-m", "src.predict_cli"]

FROM base AS api
EXPOSE 8888
HEALTHCHECK --interval=30s --timeout=3s --start-period=10s --retries=3 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8888/health').status==200 else 1)"
CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8888"]
