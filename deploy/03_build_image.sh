#!/usr/bin/env bash
# Step 3 - build the image in Cloud Build and push it to Artifact Registry
set -euo pipefail
source "$(dirname "$0")/config.env"
cd "$(dirname "$0")/.."                                    # repo root, where the Dockerfile is
gcloud builds submit --config=cloudbuild.yaml \
  --service-account="projects/${PROJECT_ID}/serviceAccounts/${BUILD_SA}" \
  --substitutions="_REGION=${REGION},_REPO=${REPO},_IMAGE=${IMAGE},_TAG=${TAG}" .
echo "== vulnerability scan (runs automatically after the push; can take a few minutes)"
gcloud artifacts docker images describe "$IMAGE_URL" --show-package-vulnerability \
  --format="value(package_vulnerability_summary)" || echo "  scan not ready yet - re-run this command later"
