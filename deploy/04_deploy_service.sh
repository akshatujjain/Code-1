#!/usr/bin/env bash
# Step 4 - deploy to Cloud Run, protected by Identity-Aware Proxy
#   ./deploy/04_deploy_service.sh          pilot: client extract from the bucket, uploads off
#   ./deploy/04_deploy_service.sh --demo   demo: built-in reference data, uploads on
set -euo pipefail
source "$(dirname "$0")/config.env"
# One instance, always on: the app keeps its state in memory (see the guide, "Before scaling out").
COMMON=(--image="$IMAGE_URL" --region="$REGION" --service-account="$RUNTIME_SA"
        --no-allow-unauthenticated --iap
        --cpu=2 --memory=2Gi --concurrency=8 --timeout=300
        --min-instances=1 --max-instances=1 --cpu-boost --execution-environment=gen2)
if [ "${1:-}" = "--demo" ]; then
  gcloud run deploy "$SERVICE" "${COMMON[@]}" --labels=app=payments-fraud-agent,env=demo \
    --set-env-vars="PFA_PRECOMPUTE=1,PFA_ALLOW_UPLOAD=1"
else
  # the pilot reads its dataset from the bucket - stop now if the extract is not there yet
  if ! gcloud storage objects describe "gs://${DATA_BUCKET}/${EXTRACT_OBJECT}" >/dev/null 2>&1; then
    echo "The extract is not in the bucket yet: gs://${DATA_BUCKET}/${EXTRACT_OBJECT}"
    echo "Upload it first:  ./deploy/02_data_bucket.sh path/to/extract.csv"; exit 1
  fi
  gcloud run deploy "$SERVICE" "${COMMON[@]}" --labels=app=payments-fraud-agent,env=pilot \
    --set-env-vars="PFA_CSV=/data/${EXTRACT_OBJECT},PFA_PRECOMPUTE=1,PFA_ALLOW_UPLOAD=0" \
    --add-volume="name=data,type=cloud-storage,bucket=${DATA_BUCKET},readonly=true" \
    --add-volume-mount="volume=data,mount-path=/data"
fi
# IAP must be allowed to invoke the service, or every request fails after sign-in
# (retried: a newly created IAP service agent can take a minute or two to become visible to IAM)
PROJECT_NUMBER="$(gcloud projects describe "$PROJECT_ID" --format='value(projectNumber)')"
WAIT="${RETRY_WAIT:-20}"
for attempt in 1 2 3 4 5 6; do
  if out="$(gcloud run services add-iam-policy-binding "$SERVICE" --region="$REGION" \
       --member="serviceAccount:service-${PROJECT_NUMBER}@gcp-sa-iap.iam.gserviceaccount.com" \
       --role="roles/run.invoker" 2>&1)"; then break; fi
  if [ "$attempt" -eq 6 ]; then echo "  Could not grant IAP access. Last error:"; echo "$out" | tail -3; exit 1; fi
  echo "  waiting for the IAP service agent to become visible (attempt $attempt of 6)..."; sleep "$WAIT"
done
echo "Deployed: $(gcloud run services describe "$SERVICE" --region="$REGION" --format='value(status.url)')"
