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

# Fail the BUILD - not the running container - if the engine is missing or a package is broken.
# The usual cause is running "docker build" from the wrong folder.
RUN python -c "import fraud_engine, intelligence, model, web_payload, rule_lab, feature_store, advanced_model, model_lab, feedback, entity_resolution, realtime, model_stack, streaming, model_governance, operations, screening, evaluation, control_framework, canonical_schema, schema_mapper, rule_spec, showcase" \
 || (echo "BUILD STOPPED: the engine modules are not in this folder. Run docker build from inside payments-fraud-agent - the folder that contains fraud_engine.py." && exit 1)

# the engine writes entity_store.json and rule_overrides.json to its working directory
RUN chown -R appuser:appuser /app
USER appuser

EXPOSE 8080
CMD ["gunicorn", "--config", "gunicorn.conf.py", "app:app"]
