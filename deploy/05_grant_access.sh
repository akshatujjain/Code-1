#!/usr/bin/env bash
# Step 5 - let your analysts in
#   ./deploy/05_grant_access.sh                          the group in config.env
#   ./deploy/05_grant_access.sh user:jane@your-bank.com  one person
set -euo pipefail
source "$(dirname "$0")/config.env"
MEMBER="${1:-group:$ANALYST_GROUP}"
gcloud iap web add-iam-policy-binding --member="$MEMBER" --role="roles/iap.httpsResourceAccessor" \
  --region="$REGION" --resource-type=cloud-run --service="$SERVICE"
echo "Granted $MEMBER. Current access:"
gcloud iap web get-iam-policy --region="$REGION" --resource-type=cloud-run --service="$SERVICE"
