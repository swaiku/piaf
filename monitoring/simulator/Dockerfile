FROM python:3.12-slim

WORKDIR /app

COPY --from=ghcr.io/astral-sh/uv:0.11.21 /uv /usr/local/bin/uv
COPY monitoring/simulator/pyproject.toml monitoring/simulator/uv.lock monitoring/simulator/
ENV UV_PYTHON_DOWNLOADS=never PATH=/app/monitoring/simulator/.venv/bin:$PATH
RUN uv sync --project monitoring/simulator --frozen --no-dev

COPY contracts/*.schema.json contracts/
COPY monitoring/simulator/*.py monitoring/simulator/
COPY monitoring/alerts/feedback_exporter.py monitoring/alerts/verify_review.py monitoring/alerts/retraining_signal.py monitoring/alerts/review_request.py monitoring/alerts/
COPY contracts/examples/telemetry-event.json contracts/examples/feedback-event.json contracts/examples/
COPY modelling/src/scripts/resolve_app_feedback.py modelling/src/scripts/download_app_photos.py modelling/src/scripts/
COPY pigeon-api/src/pigeon_api/ pigeon-api/src/pigeon_api/

HEALTHCHECK --interval=5s --timeout=3s --start-period=5s \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health', timeout=2).close()"]

CMD ["python", "-m", "streamlit", "run", "monitoring/simulator/app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true", "--browser.gatherUsageStats=false"]
