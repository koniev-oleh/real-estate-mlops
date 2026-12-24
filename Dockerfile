FROM python:3.13-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# залежності з точними версіями середовища навчання
COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

# лише те, що потрібно для inference
COPY src/__init__.py ./src/__init__.py
COPY src/api.py ./src/api.py
COPY models/latest_model.joblib ./models/latest_model.joblib
COPY reports/metrics.json ./reports/metrics.json

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s --start-period=10s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')" || exit 1

CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000"]
