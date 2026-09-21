"""Run the background worker loop.

Usage:
    PYTHONPATH=. python scripts/worker.py [--interval 5]
"""
import argparse
import logging
import time

from sqlmodel import Session

from app.db import engine, init_db
from app.worker import run_once

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
)
log = logging.getLogger("worker")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--interval", type=float, default=5.0,
                    help="seconds to sleep when the queue is empty")
    args = ap.parse_args()

    init_db()
    log.info("worker started; polling every %ss when idle", args.interval)
    while True:
        with Session(engine) as session:
            did_work = run_once(session)
        if not did_work:
            time.sleep(args.interval)


if __name__ == "__main__":
    main()
