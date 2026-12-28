#!/usr/bin/env bash
set -euo pipefail

MODE="${1:-schedule}"
shift || true

case "$MODE" in
  cluster)
    exec python3 /app/umap_hdbscan.py --embed-missing "$@"
    ;;
  rollup)
    exec python3 /app/weekly_rollup.py "$@"
    ;;
  run-once)
    python3 /app/umap_hdbscan.py --embed-missing
    exec python3 /app/weekly_rollup.py "$@"
    ;;
  schedule)
    exec python3 - <<'PYEOF'
import logging
import os
import signal
import sys
from zoneinfo import ZoneInfo
from apscheduler.schedulers.blocking import BlockingScheduler
from apscheduler.triggers.cron import CronTrigger
from config_loader import load_config
from umap_hdbscan import run_clustering_pipeline
from weekly_rollup import run_weekly_cluster_rollup

logging.basicConfig(level=logging.INFO, format="%(asctime)s [cluster-worker] %(levelname)s %(message)s")
log = logging.getLogger("cluster_worker")

cfg = load_config()
tz_name = os.environ.get("TZ") or cfg.get("schedule", {}).get("timezone", "America/Toronto")
tz = ZoneInfo(tz_name)
cluster_cron = os.environ.get("CLUSTER_REFRESH_CRON") or cfg.get("schedule", {}).get("cluster_refresh_cron", "30 8 * * 0")
rollup_cron = os.environ.get("WEEKLY_ROLLUP_CRON") or cfg.get("schedule", {}).get("weekly_rollup_cron", "0 9 * * 0")
embed_missing = os.environ.get("CLUSTER_EMBED_MISSING", "true").lower() in ("1", "true", "yes")
rollup_days = int(os.environ.get("ROLLUP_LOOKBACK_DAYS", "7"))
run_on_startup = os.environ.get("CLUSTER_RUN_ON_STARTUP", "true").lower() in ("1", "true", "yes")

def job_cluster():
    log.info("Running incremental embedding + UMAP/HDBSCAN clustering...")
    try:
        res = run_clustering_pipeline(load_config(), embed_missing=embed_missing)
        log.info("Clustering done: status=%s method=%s points=%d clusters=%d map=%s",
                 res["status"], res["method"], res["point_count"], res["cluster_count"], res.get("map_path", ""))
    except Exception as exc:
        log.exception("Clustering job failed: %s", exc)

def job_rollup():
    log.info("Running weekly cross-episode cluster rollup (days=%d)...", rollup_days)
    try:
        res = run_weekly_cluster_rollup(load_config(), days=rollup_days)
        log.info("Weekly rollup done: status=%s week=%s count=%d md=%s",
                 res["status"], res["week_label"], len(res["rollups"]), res.get("markdown_path", ""))
    except Exception as exc:
        log.exception("Weekly rollup job failed: %s", exc)

if run_on_startup:
    job_cluster()

sched = BlockingScheduler(timezone=tz)
sched.add_job(job_cluster, CronTrigger.from_crontab(cluster_cron, timezone=tz), id="cluster_refresh", max_instances=1)
sched.add_job(job_rollup, CronTrigger.from_crontab(rollup_cron, timezone=tz), id="weekly_cluster_rollup", max_instances=1)

def _stop(signum, _frame):
    log.info("Received signal %s; shutting down cluster worker.", signum)
    sched.shutdown(wait=False)
    sys.exit(0)

signal.signal(signal.SIGTERM, _stop)
signal.signal(signal.SIGINT, _stop)
log.info("Cluster worker started (tz=%s, cluster_cron=%r, rollup_cron=%r)", tz_name, cluster_cron, rollup_cron)
sched.start()
PYEOF
    ;;
  *)
    exec "$MODE" "$@"
    ;;
esac
