# Payments Fraud Agent - ready to deploy on Google Cloud

Everything needed to build and deploy: the engine, the production server, its runtime data,
and the deployment scripts. Client data is NOT included and must never be committed to Git -
it goes into the encrypted bucket in Step 4.

Full step-by-step guide: https://claude.ai/artifact/QzUeUeTdW34kjBjohWURXj

In Cloud Shell, from this folder:

    nano deploy/config.env                  # set PROJECT_ID, REGION, ANALYST_GROUP
    chmod +x deploy/*.sh
    ./deploy/01_foundation.sh               # APIs, registry, service accounts, encryption key
    ./deploy/02_data_bucket.sh extract.csv  # private encrypted bucket + the client extract
    ./deploy/03_build_image.sh              # build and push the image
    ./deploy/04_deploy_service.sh           # Cloud Run behind IAP  (--demo for reference data)
    ./deploy/05_grant_access.sh             # let the analyst group in
    ./deploy/06_verify.sh                   # prove it is locked down and healthy

    ./deploy/07_rollback.sh [revision]      # list revisions / roll back
    ./deploy/08_scoring_api.sh <caller-sa>  # optional shadow-mode scoring endpoint

This is a production-grade PILOT (one instance, shadow mode). Read "Before scaling out or
live decisions" in the guide before serving more than one team or touching live payments.
