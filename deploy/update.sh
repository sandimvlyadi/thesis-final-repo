#!/bin/bash
# Deploy the current main on the server: backup, fast-forward to origin/main, rebuild, restart. The database stays.
set -euo pipefail
cd "$(dirname "$0")/.."
export SVDH_HOME="${SVDH_HOME:-$HOME/svdh}"
if [ -n "$(git status --porcelain --untracked-files=no)" ]; then
    echo "local changes in $(pwd); refusing to deploy" >&2
    exit 1
fi
if docker compose ps --status running --quiet app | grep -q .; then
    docker compose exec -T app python scripts/backup_validation.py --out /backups --keep-days 30
fi
git fetch origin main
git checkout main
git merge --ff-only origin/main
export APP_COMMIT="$(git rev-parse --short=12 HEAD)"
docker compose build
docker compose up -d
echo "deployed $APP_COMMIT"
