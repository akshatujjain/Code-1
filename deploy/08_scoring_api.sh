#!/usr/bin/env bash
# Optional - a separate, machine-only scoring endpoint for a SHADOW-MODE trial
#   ./deploy/08_scoring_api.sh caller-sa@project.iam.gserviceaccount.com
# Same image, no IAP: callers authenticate with Google-signed ID tokens (IAM) and traffic is
# accepted only from inside your VPC. The payment hub scores in parallel; nothing returned is
# acted on. Not for live decisions until the Phase 2 API hardening in the guide is done.
set -euo pipefail
source "$(dirname "$0")/config.env"
CALLER_SA="${1:?usage: 08_scoring_api.sh <caller service account email>}"
API_SERVICE="${SERVICE}-scoring"
gcloud run deploy "$API_SERVICE" --image="$IMAGE_URL" --region="$REGION" --service-account="$RUNTIME_SA" \
  --no-allow-unauthenticated --ingress=internal \
  --cpu=2 --memory=2Gi --concurrency=8 --timeout=60 --min-instances=1 --max-instances=1 \
  --cpu-boost --execution-environment=gen2 --labels=app=payments-fraud-agent,env=shadow \
  --set-env-vars="PFA_CSV=/data/${EXTRACT_OBJECT},PFA_PRECOMPUTE=0,PFA_ALLOW_UPLOAD=0" \
  --add-volume="name=data,type=cloud-storage,bucket=${DATA_BUCKET},readonly=true" \
  --add-volume-mount="volume=data,mount-path=/data"
gcloud run services add-iam-policy-binding "$API_SERVICE" --region="$REGION" \
  --member="serviceAccount:$CALLER_SA" --role="roles/run.invoker" >/dev/null
URL="$(gcloud run services describe "$API_SERVICE" --region="$REGION" --format='value(status.url)')"
echo "Scoring endpoint: $URL/api/score"
echo "Callers send: Authorization: Bearer <ID token for $CALLER_SA, audience $URL>"
