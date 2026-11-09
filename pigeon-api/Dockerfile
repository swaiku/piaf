FROM ghcr.io/astral-sh/uv:0.11.21 AS uv
FROM python:3.12-slim AS build
COPY --from=uv /uv /usr/local/bin/uv
WORKDIR /app/pigeon-api
COPY pigeon-api/pyproject.toml pigeon-api/uv.lock ./
COPY pigeon-api/src ./src
COPY contracts/telemetry-event.schema.json contracts/feedback-event.schema.json /app/contracts/
ENV UV_PYTHON_DOWNLOADS=never
RUN uv sync --frozen --no-dev --no-editable

FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIAF_DB_PATH=/app/data/events.db
WORKDIR /app
RUN groupadd --gid 10001 piaf && useradd --uid 10001 --gid piaf --no-create-home piaf \
    && mkdir /app/data && chown piaf:piaf /app/data
COPY --from=build /app/pigeon-api/.venv /app/pigeon-api/.venv
USER 10001:10001
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD ["/app/pigeon-api/.venv/bin/python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3).read()"]
CMD ["/app/pigeon-api/.venv/bin/uvicorn", "pigeon_api.app:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
