#!/usr/bin/env bash
# Roll back instantly - every deploy keeps earlier revisions
#   ./deploy/07_rollback.sh              list revisions
#   ./deploy/07_rollback.sh REVISION     send all traffic to that revision
set -euo pipefail
source "$(dirname "$0")/config.env"
if [ -z "${1:-}" ]; then
  gcloud run revisions list --service="$SERVICE" --region="$REGION"
  echo "Re-run with a revision name: ./deploy/07_rollback.sh <revision>"; exit 0
fi
gcloud run services update-traffic "$SERVICE" --region="$REGION" --to-revisions="$1=100"
