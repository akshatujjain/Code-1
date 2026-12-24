#!/usr/bin/env bash
# Step 1 - foundations: APIs, image registry, service accounts, encryption key, IAP agent
set -euo pipefail
source "$(dirname "$0")/config.env"
gcloud config set project "$PROJECT_ID"

echo "== enabling APIs"
gcloud services enable run.googleapis.com artifactregistry.googleapis.com cloudbuild.googleapis.com \
  iap.googleapis.com cloudkms.googleapis.com storage.googleapis.com logging.googleapis.com \
  monitoring.googleapis.com containerscanning.googleapis.com

echo "== Artifact Registry repository"
gcloud artifacts repositories describe "$REPO" --location="$REGION" >/dev/null 2>&1 || \
  gcloud artifacts repositories create "$REPO" --repository-format=docker \
    --location="$REGION" --description="Payments Fraud Agent images"

echo "== service accounts (least privilege)"
create_sa() { gcloud iam service-accounts describe "$1@${PROJECT_ID}.iam.gserviceaccount.com" >/dev/null 2>&1 || \
              gcloud iam service-accounts create "$1" --display-name="$2"; }
create_sa "$RUNTIME_SA_NAME" "Payments Fraud Agent runtime"
create_sa "$BUILD_SA_NAME"   "Payments Fraud Agent build"
grant() { gcloud projects add-iam-policy-binding "$PROJECT_ID" --member="serviceAccount:$1" \
            --role="$2" --condition=None --quiet >/dev/null; }
grant "$RUNTIME_SA" roles/logging.logWriter          # the app writes logs and metrics, nothing more
grant "$RUNTIME_SA" roles/monitoring.metricWriter
grant "$BUILD_SA"   roles/artifactregistry.writer    # the build pushes images,
grant "$BUILD_SA"   roles/logging.logWriter          # writes build logs,
grant "$BUILD_SA"   roles/storage.objectViewer       # and reads the uploaded source

echo "== customer-managed encryption key for client data"
gcloud kms keyrings describe "$KMS_RING" --location="$REGION" >/dev/null 2>&1 || \
  gcloud kms keyrings create "$KMS_RING" --location="$REGION"
gcloud kms keys describe "$KMS_KEY" --keyring="$KMS_RING" --location="$REGION" >/dev/null 2>&1 || \
  gcloud kms keys create "$KMS_KEY" --keyring="$KMS_RING" --location="$REGION" \
    --purpose=encryption --rotation-period=90d \
    --next-rotation-time="$(date -u -d '+90 days' +%Y-%m-%dT%H:%M:%SZ)"
# Cloud Storage must be able to use the key. This command creates Cloud Storage's service agent if the
# project has none yet and grants it the key. A brand-new agent can take a minute or two before IAM can
# see it, so retry rather than fail.
WAIT="${RETRY_WAIT:-20}"
for attempt in 1 2 3 4 5 6 7 8; do
  if out="$(gcloud storage service-agent --project="$PROJECT_ID" --authorize-cmek="$KMS_KEY_ID" 2>&1)"; then
    echo "  Cloud Storage can now use the key"; break
  fi
  if [ "$attempt" -eq 8 ]; then
    echo "  Still failing after 8 attempts. Last error:"; echo "$out" | tail -3
    echo "  If it says the service agent does not exist, wait a few minutes and re-run this script."; exit 1
  fi
  echo "  waiting for Cloud Storage's new service agent to become visible (attempt $attempt of 8)..."; sleep "$WAIT"
done

echo "== IAP service agent (it must be allowed to invoke the service in step 4)"
gcloud beta services identity create --service=iap.googleapis.com --project="$PROJECT_ID" >/dev/null
echo "Step 1 complete."
