#!/usr/bin/env python3
"""
Cron scheduler service for podcast-kb (runs inside Docker Compose or standalone).

Schedules jobs using APScheduler with CronTrigger in the configured timezone
(default: America/Toronto):
  - daily_digest    : default 08:00 America/Toronto ("0 8 * * *")
  - cluster_refresh : default Sunday 08:30 America/Toronto ("30 8 * * 0")
  - weekly_rollup   : default Sunday 09:00 America/Toronto ("0 9 * * 0")
  - ingest          : optional (disabled unless schedule.ingest_cron is set)
"""

from __future__ import annotations

import argparse
import logging
import sys
from zoneinfo import ZoneInfo

from apscheduler.schedulers.blocking import BlockingScheduler
from apscheduler.triggers.cron import CronTrigger

from config_loader import load_config
from learning_pipeline import run_daily_digest, run_topic_clustering, run_weekly_rollup


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    stream=sys.stdout,
)
log = logging.getLogger("podcast-kb-scheduler")


def _job_daily_digest():
    cfg = load_config()
    log.info("Running scheduled daily digest...")
    res = run_daily_digest(cfg)
    log.info("Daily digest finished: status=%s items=%s", res.get("status"), res.get("item_count"))


def _job_weekly_rollup():
    cfg = load_config()
    log.info("Running scheduled weekly topic rollup...")
    res = run_weekly_rollup(cfg)
    log.info("Weekly rollup finished: status=%s rollups=%s", res.get("status"), len(res.get("rollups", [])))


def _job_cluster_refresh():
    cfg = load_config()
    log.info("Running scheduled topic clustering...")
    res = run_topic_clustering(cfg)
    log.info("Topic clustering finished: method=%s points=%s clusters=%s", res.get("method"), res.get("point_count"), res.get("cluster_count"))


def _job_ingest():
    import podcast_kb

    log.info("Running scheduled ingest (transcribe -> summarize -> digest)...")
    podcast_kb.process_all()
    log.info("Ingest finished.")


def build_scheduler(cfg) -> BlockingScheduler:
    tz = ZoneInfo(cfg["schedule"]["timezone"])
    sched = BlockingScheduler(timezone=tz)

    sched.add_job(
        _job_daily_digest,
        CronTrigger.from_crontab(cfg["schedule"]["daily_digest_cron"], timezone=tz),
        id="daily_digest",
        name="Daily Chinese Learning Digest",
        misfire_grace_time=3600,
    )
    sched.add_job(
        _job_cluster_refresh,
        CronTrigger.from_crontab(cfg["schedule"]["cluster_refresh_cron"], timezone=tz),
        id="cluster_refresh",
        name="Topic Cluster Map Refresh",
        misfire_grace_time=3600,
    )
    sched.add_job(
        _job_weekly_rollup,
        CronTrigger.from_crontab(cfg["schedule"]["weekly_rollup_cron"], timezone=tz),
        id="weekly_rollup",
        name="Weekly Cross-Episode Topic Rollup",
        misfire_grace_time=3600,
    )
    if cfg["schedule"].get("ingest_cron"):
        sched.add_job(
            _job_ingest,
            CronTrigger.from_crontab(cfg["schedule"]["ingest_cron"], timezone=tz),
            id="ingest",
            name="Media Transcribe + Summarize + Ingest",
            misfire_grace_time=1800,
        )
    return sched


def main() -> None:
    parser = argparse.ArgumentParser(description="Podcast KB Scheduler")
    parser.add_argument("--dry-run", action="store_true", help="Validate cron config and print jobs, then exit")
    parser.add_argument("--run-once", choices=["daily-digest", "rollup", "cluster", "ingest"], help="Run one job immediately and exit")
    args = parser.parse_args()

    cfg = load_config()

    if args.run_once:
        {
            "daily-digest": _job_daily_digest,
            "rollup": _job_weekly_rollup,
            "cluster": _job_cluster_refresh,
            "ingest": _job_ingest,
        }[args.run_once]()
        return

    sched = build_scheduler(cfg)
    log.info("Scheduler timezone: %s", cfg["schedule"]["timezone"])
    for job in sched.get_jobs():
        log.info("Registered job: %-16s | trigger=%s", job.id, job.trigger)

    if args.dry_run:
        return

    log.info("Starting scheduler loop...")
    sched.start()


if __name__ == "__main__":
    main()
