# Payments Fraud Agent - production image for Cloud Run
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# run as a non-root user
RUN useradd --create-home --uid 10001 appuser

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .
# the engine writes entity_store.json and rule_overrides.json to its working directory
RUN chown -R appuser:appuser /app
USER appuser

EXPOSE 8080
CMD ["gunicorn", "--config", "gunicorn.conf.py", "app:app"]
