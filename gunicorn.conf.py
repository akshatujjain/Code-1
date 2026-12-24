"""Gunicorn settings for Cloud Run."""
import os

bind = f"0.0.0.0:{os.environ.get('PORT', '8080')}"   # Cloud Run injects PORT

# The app keeps its state (loaded dataset, cached payload, analyst actions) in process memory,
# so run ONE worker per instance and use threads for concurrency. More workers would each hold
# a separate copy of the data and disagree with one another.
workers = 1
worker_class = "gthread"
threads = int(os.environ.get("GUNICORN_THREADS", "8"))     # match Cloud Run --concurrency

# Load the app and build the dashboard payload BEFORE opening the port. Cloud Run's start-up
# probe checks the port, so it only sends traffic once the instance is fully warm.
preload_app = True

timeout = int(os.environ.get("GUNICORN_TIMEOUT", "300"))   # uploads re-run the pipeline
graceful_timeout = 30
keepalive = 5
accesslog = "-"
errorlog = "-"
loglevel = os.environ.get("LOG_LEVEL", "info")
