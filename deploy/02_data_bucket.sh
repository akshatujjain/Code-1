#!/usr/bin/env bash
# Step 2 - a private, encrypted bucket for the client extract
#   ./deploy/02_data_bucket.sh                     create the bucket
#   ./deploy/02_data_bucket.sh path/to/extract.csv create it (if needed) and upload the extract
set -euo pipefail
source "$(dirname "$0")/config.env"
gcloud storage buckets describe "gs://$DATA_BUCKET" >/dev/null 2>&1 || \
  gcloud storage buckets create "gs://$DATA_BUCKET" --location="$REGION" \
    --uniform-bucket-level-access --public-access-prevention --default-encryption-key="$KMS_KEY_ID"
# the service can read the extract; it cannot change or delete it
gcloud storage buckets add-iam-policy-binding "gs://$DATA_BUCKET" \
  --member="serviceAccount:$RUNTIME_SA" --role="roles/storage.objectViewer" >/dev/null
if [ -n "${1:-}" ]; then
  gcloud storage cp "$1" "gs://$DATA_BUCKET/$EXTRACT_OBJECT"
  echo "Uploaded $1 -> gs://$DATA_BUCKET/$EXTRACT_OBJECT"
else
  echo "Bucket ready. Upload the extract with: ./deploy/02_data_bucket.sh path/to/extract.csv"
fi
