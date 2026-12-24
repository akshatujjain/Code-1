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

# The caller's service account must exist before it can be given access. Check first, so nothing is
# deployed for a caller that does not exist.
if ! gcloud iam service-accounts describe "$CALLER_SA" >/dev/null 2>&1; then
  if [[ "$CALLER_SA" == *"@${PROJECT_ID}.iam.gserviceaccount.com" ]]; then
    echo "== creating the caller's service account ${CALLER_SA%%@*} in this project (for testing)"
    gcloud iam service-accounts create "${CALLER_SA%%@*}" --display-name="Shadow-mode scoring caller"
  else
    echo "Service account $CALLER_SA does not exist, or you cannot see it."
    echo "Ask the payment hub team for the exact address of the account their system runs as."; exit 1
  fi
fi
# the pilot reads its dataset from the bucket - stop now if the extract is not there yet
if ! gcloud storage objects describe "gs://${DATA_BUCKET}/${EXTRACT_OBJECT}" >/dev/null 2>&1; then
  echo "The extract is not in the bucket yet: gs://${DATA_BUCKET}/${EXTRACT_OBJECT}"
  echo "Upload it first:  ./deploy/02_data_bucket.sh path/to/extract.csv"; exit 1
fi
gcloud run deploy "$API_SERVICE" --image="$IMAGE_URL" --region="$REGION" --service-account="$RUNTIME_SA" \
  --no-allow-unauthenticated --ingress=internal \
  --cpu=2 --memory=2Gi --concurrency=8 --timeout=60 --min-instances=1 --max-instances=1 \
  --cpu-boost --execution-environment=gen2 --labels=app=payments-fraud-agent,env=shadow \
  --set-env-vars="PFA_CSV=/data/${EXTRACT_OBJECT},PFA_PRECOMPUTE=0,PFA_ALLOW_UPLOAD=0" \
  --add-volume="name=data,type=cloud-storage,bucket=${DATA_BUCKET},readonly=true" \
  --add-volume-mount="volume=data,mount-path=/data"
# (retried: a just-created service account can take a minute or two to become visible to IAM)
WAIT="${RETRY_WAIT:-20}"
for attempt in 1 2 3 4 5 6; do
  if out="$(gcloud run services add-iam-policy-binding "$API_SERVICE" --region="$REGION" \
       --member="serviceAccount:$CALLER_SA" --role="roles/run.invoker" 2>&1)"; then break; fi
  if [ "$attempt" -eq 6 ]; then echo "  Could not grant the caller access. Last error:"; echo "$out" | tail -3; exit 1; fi
  echo "  waiting for the caller's service account to become visible (attempt $attempt of 6)..."; sleep "$WAIT"
done
URL="$(gcloud run services describe "$API_SERVICE" --region="$REGION" --format='value(status.url)')"
echo "Scoring endpoint: $URL/api/score"
echo "Callers send: Authorization: Bearer <ID token for $CALLER_SA, audience $URL>"
echo "It accepts traffic from inside your VPC only, so it cannot be reached from Cloud Shell - by design."
echo "It keeps one instance always running. To remove it: gcloud run services delete $API_SERVICE --region=$REGION"
