#!/usr/bin/env bash
# Step 6 - prove it is locked down and healthy
set -euo pipefail
source "$(dirname "$0")/config.env"
URL="$(gcloud run services describe "$SERVICE" --region="$REGION" --format='value(status.url)')"
echo "Service URL: $URL"
echo "== 1. IAP is enabled"
gcloud run services describe "$SERVICE" --region="$REGION" | grep -i "iap" || echo "  WARNING: no IAP setting found"
echo "== 2. An anonymous request is refused (expect 302, 401 or 403 - never 200)"
code="$(curl -s -o /dev/null -w '%{http_code}' "$URL/api/payload")"
echo "  /api/payload without signing in -> HTTP $code"
if [ "$code" = "200" ]; then echo "  FAIL: the API is publicly readable - stop and check step 4"; exit 1; fi
LOGQ="resource.type=\"cloud_run_revision\" AND resource.labels.service_name=\"$SERVICE\""
echo "== 3. The server booted (gunicorn worker started after the cache warmed)"
gcloud logging read "$LOGQ AND textPayload:\"Booting worker\"" --limit=3 --freshness=1h --format='value(timestamp,textPayload)'
echo "== 4. Errors in the last hour (should be empty)"
gcloud logging read "$LOGQ AND severity>=ERROR" --limit=10 --freshness=1h --format='value(timestamp,textPayload)'
echo "Now open $URL in a browser: you should be asked to sign in, and only people granted in step 5 get through."
