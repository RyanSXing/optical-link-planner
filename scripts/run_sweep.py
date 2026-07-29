#!/usr/bin/env python
"""Entrypoint for the `sim` service.

Runs the whole pipeline and exits: schema -> seed -> sweep -> load -> indexes ->
refresh materialized view. The `api` service waits on this container exiting 0,
so a non-zero exit here means the API never starts on a half-loaded warehouse.
"""

from __future__ import annotations

import sys
import time

from sqlalchemy import text
from sqlalchemy.exc import OperationalError

from warehouse.load import get_engine
from warehouse.load import main as load_main


def wait_for_db(attempts: int = 30, delay_s: float = 2.0) -> None:
    """Compose's healthcheck already gates on pg_isready, but a connection can
    still be refused in the moment between healthy and accepting. Retry rather
    than fail the whole pipeline on a race."""
    engine = get_engine()
    for attempt in range(1, attempts + 1):
        try:
            with engine.connect() as conn:
                conn.execute(text("SELECT 1"))
            return
        except OperationalError as exc:
            if attempt == attempts:
                raise SystemExit(f"database never became reachable: {exc}") from exc
            print(f"  waiting for db ({attempt}/{attempts})", file=sys.stderr, flush=True)
            time.sleep(delay_s)


def main() -> int:
    started = time.monotonic()
    wait_for_db()
    rc = load_main([])
    elapsed = time.monotonic() - started
    print(f"sim finished in {elapsed:.1f}s", file=sys.stderr)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
