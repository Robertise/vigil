"""Replay the stream CSV as messages: ``python -m vigil.producer [--reset] [--limit N]``.

Rows are published in file order, one JSON object of raw strings per message, at
``VIGIL_RATE`` messages per second (0 = unlimited), followed by an end-of-stream marker.
A row that cannot be serialised or published goes to ``producer_dead_letter.jsonl``.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from vigil import transport as transport_mod
from vigil.config import ConfigError, OutputPaths, display_path, load_settings
from vigil.transport import Transport, TransportError, get_transport, now_iso

PROGRESS_EVERY = 1000


def log(msg: str) -> None:
    print(f"producer: {msg}", flush=True)


def reset_stream(paths: OutputPaths) -> None:
    """Delete the old log and the checkpoint that points into it."""
    for path in (paths.log, paths.checkpoint):
        path.unlink(missing_ok=True)


def publish_rows(
    transport: Transport,
    rows: Iterable[Any],
    rate: float,
    dead_letter_path: Path,
    encode: Any = json.dumps,
) -> tuple[int, int]:
    """Publish each row (``encode(row)``; a ``str`` row is sent as is), then the EOS marker.

    Returns (published, dead_lettered). Paces to ``rate`` msgs/s on an absolute schedule.
    """
    published = dead = 0
    start = time.monotonic()
    dead_fh = None
    try:
        for i, row in enumerate(rows):
            if rate > 0:
                wait = start + i / rate - time.monotonic()
                if wait > 0:
                    time.sleep(wait)
            try:
                value = row if isinstance(row, str) else encode(row)
                transport.publish(value)
                published += 1
            except TransportError:  # the transport itself is down: not a bad row, stop
                raise
            except Exception as exc:  # one bad row must not stop the stream
                if dead_fh is None:
                    dead_letter_path.parent.mkdir(parents=True, exist_ok=True)
                    dead_fh = dead_letter_path.open("a", encoding="utf-8", newline="\n")
                session_id = row.get("session_id") if isinstance(row, Mapping) else None
                dead_fh.write(
                    json.dumps(
                        {
                            "row_index": i,
                            "session_id": None if session_id is None else str(session_id),
                            "rejected_at": now_iso(),
                            "reason": f"{type(exc).__name__}: {exc}"[:500],
                        }
                    )
                    + "\n"
                )
                dead_fh.flush()
                dead += 1
            n = i + 1
            if n % PROGRESS_EVERY == 0:
                log(f"progress {n} rows, published {published}, dead-lettered {dead}")
        transport.publish_eos(published)
    finally:
        if dead_fh is not None:
            dead_fh.close()
    return published, dead


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m vigil.producer", description=__doc__)
    parser.add_argument("--reset", action="store_true", help="delete the old log first")
    parser.add_argument("--limit", type=int, default=None, help="publish only the first N rows")
    args = parser.parse_args(argv)
    try:
        settings = load_settings()
    except ConfigError as exc:
        print(f"producer: {exc}", file=sys.stderr)
        return 2
    if args.limit is not None and args.limit < 0:
        print("producer: --limit must be >= 0", file=sys.stderr)
        return 2

    paths = settings.paths
    redis = settings.transport == "redis"
    if args.reset:
        try:
            transport_mod.reset_stream(settings)
        except TransportError as exc:
            print(f"producer: {exc}", file=sys.stderr)
            return 2
    elif not redis and paths.log.exists() and paths.log.stat().st_size > 0:
        print(f"producer: {display_path(paths.log)}: log exists; use --reset", file=sys.stderr)
        return 2

    from vigil.features import load_raw_csv  # pandas import only once we know we will run

    raw = load_raw_csv(settings.stream_csv)
    if args.limit is not None:
        raw = raw.head(args.limit)
    try:
        transport = get_transport(settings.transport, settings.output_dir, "producer", settings)
        if redis and transport.stream_length() > 0:  # type: ignore[attr-defined]
            transport.close()
            print(f"producer: stream {settings.stream_key} exists; use --reset", file=sys.stderr)
            return 2
    except TransportError as exc:
        print(f"producer: {exc}", file=sys.stderr)
        return 2
    rate = "unlimited" if settings.rate == 0 else f"{settings.rate:g} msg/s"
    source, target = display_path(settings.stream_csv), display_path(paths.log)
    if redis:
        target = transport.describe().split(" group ")[0]  # type: ignore[attr-defined]
    log(f"start: {len(raw)} rows from {source} -> {target} ({rate})")

    start = time.monotonic()
    try:
        published, dead = publish_rows(
            transport, raw.to_dict("records"), settings.rate, paths.producer_dead_letter
        )
    except TransportError as exc:  # publish_rows dead-letters rows; this is the eos marker
        print(f"producer: {exc}", file=sys.stderr)
        return 3
    finally:
        transport.close()
    log(
        f"done: published {published}, dead-lettered {dead}, "
        f"{time.monotonic() - start:.1f} s (end-of-stream marker written)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
