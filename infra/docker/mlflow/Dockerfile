FROM python:3.12-slim-bookworm

RUN pip install --no-cache-dir \
    "mlflow==3.17.2" \
    google-cloud-storage

RUN useradd --uid 10001 --create-home mlflow
USER mlflow
WORKDIR /data

ENTRYPOINT ["mlflow"]
