#!/bin/bash
# Daily backup (cron on the server): a consistent copy of validation.sqlite into $SVDH_HOME/backups (30 days kept),
# then the same folder to Google Drive with rclone (30 days kept there too).
#   0 2 * * * /home/<user>/svdh/repo/deploy/backup.sh >> /home/<user>/svdh/backup.log 2>&1
set -euo pipefail
cd "$(dirname "$0")/.."
export SVDH_HOME="${SVDH_HOME:-$HOME/svdh}"
REMOTE="${SVDH_BACKUP_REMOTE:-gdrive:thesis-validation-backup}"
RCLONE="${RCLONE:-$HOME/.local/bin/rclone}"
echo "$(date -Is) backup"
docker compose exec -T app python scripts/backup_validation.py --out /backups --keep-days 30
"$RCLONE" copy "$SVDH_HOME/backups" "$REMOTE" --include 'validation_*.sqlite.gz'
"$RCLONE" delete "$REMOTE" --min-age 30d --include 'validation_*.sqlite.gz'
echo "$(date -Is) done"
