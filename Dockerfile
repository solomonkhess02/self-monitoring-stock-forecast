# OPTIONAL: runs the forecast API in a container. Everything in this project also works without Docker.
#
#   python tasks.py export                        # write the champion to models/bundle/
#   docker build -t stock-forecast-api .
#   docker run --rm -p 127.0.0.1:8000:8000 -v "${PWD}/models/bundle:/bundle:ro" stock-forecast-api
#
# The image holds code only: no data, no model, no MLflow database. The bundle is mounted read-only.
FROM python:3.11-slim

# LightGBM needs the OpenMP runtime, which the slim image does not include.
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY src/ src/
COPY configs/ configs/

RUN useradd --create-home app
USER app

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    SERVE_BUNDLE=/bundle \
    MLFLOW_TRACKING_URI=sqlite:////tmp/mlflow.db

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=8)"

CMD ["python", "-m", "src.api", "--host", "0.0.0.0", "--port", "8000"]
