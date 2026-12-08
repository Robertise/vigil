"""Score messages in micro-batches and write the output: ``python -m vigil.worker [--reset]``.

Per batch, in this order (what makes crash + restart lose nothing and duplicate nothing):
append scored rows to ``scored_sessions.csv`` -> flush + fsync -> append dead letters ->
flush -> [``VIGIL_CRASH_AFTER`` test hook] -> ack the batch's last offset (control messages
included). A crash before the ack re-delivers the batch; rows already written are recognised by
``session_id`` (dead letters by offset) and skipped, so the output stays one row per session.

A message the transport reports as delivered more than ``VIGIL_MAX_DELIVERIES`` times is
dead-lettered as ``poison_message`` without being decoded. The worker stops (exit 0) once the
transport is drained: the end-of-stream marker is published and everything up to it is acked.
Exit codes: 2 = bad config / model / transport at start (no output touched), 3 = transport
failed while running, 130 = interrupted, 137 = ``VIGIL_CRASH_AFTER`` test hook.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import signal
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import IO, Any

import numpy as np
import pandas as pd

from vigil.config import ConfigError, OutputPaths, Settings, display_path, load_settings
from vigil.scoring import (
    LoadedModel,
    ModelLoadError,
    load_model,
    parse_iso,
    raw_row,
    score_frame,
    utc_now_iso,
    write_scored_rows,
)
from vigil.transport import Message, Transport, TransportError, get_transport

METRICS_EVERY_S = 2.0
DEAD_LETTER_VALUE_MAX = 10_000
EXIT_INTERRUPTED = 130
EXIT_CRASH_HOOK = 137
EXIT_TRANSPORT = 3


def log(msg: str) -> None:
    print(f"worker: {msg}", flush=True)


# --------------------------------------------------------------------------- output files


def truncate_partial_line(path: Path) -> None:
    """Drop a trailing line without ``\\n`` (a write cut short by a crash)."""
    if not path.exists():
        return
    with path.open("r+b") as fh:
        data = fh.read()
        keep = data.rfind(b"\n") + 1
        if keep != len(data):
            fh.truncate(keep)


def load_seen_sessions(path: Path) -> set[str]:
    if not path.exists():
        return set()
    with path.open(encoding="utf-8", newline="") as fh:
        return {row["session_id"] for row in csv.DictReader(fh) if row.get("session_id")}


def load_dead_letter_offsets(path: Path) -> set[int]:
    seen: set[int] = set()
    if not path.exists():
        return seen
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            try:
                seen.add(int(json.loads(line)["offset"]))
            except (ValueError, KeyError, TypeError):
                continue
    return seen


# ------------------------------------------------------------------------------ decoding


def decode(msg: Message) -> tuple[dict[str, str] | None, str | None]:
    """(raw row, None) for a usable message, else (None, rejection reason). Never raises."""
    if not isinstance(msg.value, str):
        return None, "not_json"
    try:
        obj = json.loads(msg.value)
    except (ValueError, RecursionError):
        return None, "not_json"
    if not isinstance(obj, dict):
        return None, "not_object"
    sid = obj.get("session_id")
    if not isinstance(sid, str) or not sid.strip():
        return None, "missing_session_id"
    return raw_row(obj), None


def dead_letter(msg: Message, reason: str) -> dict[str, Any]:
    value = msg.value if isinstance(msg.value, str) else repr(msg.value)
    return {
        "offset": msg.offset,
        "published_at": msg.published_at,
        "rejected_at": utc_now_iso(),
        "reason": reason,
        "value": value[:DEAD_LETTER_VALUE_MAX],
    }


# ------------------------------------------------------------------------------- metrics


@dataclass
class Metrics:
    first_message_at: float | None = None  # rows_per_s counts from here, not from start-up
    processed: int = 0  # data messages handled in this run (scored, rejected or skipped)
    ok: int = 0
    degraded: int = 0
    rejected: int = 0
    duplicates_skipped: int = 0
    flagged: int = 0
    needs_review: int = 0
    lag: int = 0
    lag_max: int = 0  # largest lag seen after any batch since start (sampled per batch)
    latencies: list[float] = field(default_factory=list)

    def snapshot(self, final: bool) -> dict[str, Any]:
        scored = self.ok + self.degraded
        elapsed = time.monotonic() - self.first_message_at if self.first_message_at else 0.0
        lat = np.asarray(self.latencies, dtype=float)
        data = asdict(self)
        del data["first_message_at"], data["latencies"]
        return {
            "ts": utc_now_iso(),
            "final": final,
            **data,
            "flag_rate": round(self.flagged / scored, 6) if scored else 0.0,
            "latency_p50_ms": float(np.percentile(lat, 50)) if lat.size else None,
            "latency_p95_ms": float(np.percentile(lat, 95)) if lat.size else None,
            "rows_per_s": round(scored / elapsed, 1) if elapsed > 0 else 0.0,
        }


def summary_line(snap: dict[str, Any]) -> str:
    def ms(x: float | None) -> str:
        return "-" if x is None else f"{x:.0f}"

    tag = "final" if snap["final"] else "metrics"
    return (
        f"{tag}: processed {snap['processed']}, ok {snap['ok']}, degraded {snap['degraded']}, "
        f"rejected {snap['rejected']}, duplicates_skipped {snap['duplicates_skipped']}, "
        f"flagged {snap['flagged']} (rate {snap['flag_rate']:.4f}), "
        f"needs_review {snap['needs_review']}, lag {snap['lag']} (max {snap['lag_max']}), "
        f"latency p50 {ms(snap['latency_p50_ms'])} ms p95 {ms(snap['latency_p95_ms'])} ms, "
        f"{snap['rows_per_s']:.0f} rows/s"
        + (f", pending {snap['pending']}" if snap.get("pending") is not None else "")
    )


# -------------------------------------------------------------------------------- worker


class Worker:
    def __init__(
        self, settings: Settings, model: LoadedModel, transport: Transport, paths: OutputPaths
    ) -> None:
        self.settings = settings
        self.model = model
        self.transport = transport
        self.paths = paths
        self.metrics = Metrics()
        self.stop_requested = False
        # A kill mid-append leaves half a line; the next append would fuse with it.
        for path in (paths.scored, paths.dead_letter, paths.worker_metrics):
            truncate_partial_line(path)
        self.seen = load_seen_sessions(paths.scored)
        self.dead_offsets = load_dead_letter_offsets(paths.dead_letter)
        self.metrics_fh: IO[str] = paths.worker_metrics.open("a", encoding="utf-8", newline="\n")
        self.last_metrics = time.monotonic()

    def emit_metrics(self, final: bool = False, transport_ok: bool = True) -> None:
        snap = self.metrics.snapshot(final)
        if transport_ok:  # after a transport failure, do not spend the retry budget again
            snap.update(self.transport.stats())
        self.metrics_fh.write(json.dumps(snap) + "\n")
        self.metrics_fh.flush()
        log(summary_line(snap))
        self.last_metrics = time.monotonic()

    def _score(self, rows: list[dict[str, str]], msgs: list[Message]) -> tuple[pd.DataFrame, list]:
        """Score a batch; if that fails, row by row (a row that still fails is dead-lettered)."""
        frame = pd.DataFrame(rows, columns=list(rows[0]))
        try:
            return score_frame(self.model, frame), list(msgs)
        except Exception:
            parts, kept, failed = [], [], []
            for i, msg in enumerate(msgs):
                try:
                    parts.append(score_frame(self.model, frame.iloc[[i]]))
                    kept.append(msg)
                except Exception as exc:
                    failed.append(dead_letter(msg, "scoring_error") | {"error": repr(exc)[:500]})
            self._pending_dead.extend(failed)
            scored = pd.concat(parts, ignore_index=True) if parts else frame.iloc[0:0]
            return scored, kept

    def process(self, batch: list[Message]) -> bool:
        """Handle one batch. Returns True if it contained the end-of-stream marker."""
        eos = any(m.control == "eos" for m in batch)
        max_deliveries = self.settings.max_deliveries
        data = [m for m in batch if m.control is None]
        rows: list[dict[str, str]] = []
        row_msgs: list[Message] = []
        self._pending_dead: list[dict[str, Any]] = []
        in_batch: set[str] = set()
        if data and self.metrics.first_message_at is None:
            self.metrics.first_message_at = time.monotonic()
        for msg in data:
            self.metrics.processed += 1
            if self.settings.worker_delay_ms > 0:
                time.sleep(self.settings.worker_delay_ms / 1000.0)
            if msg.deliveries is not None and msg.deliveries > max_deliveries:
                row, reason = None, "poison_message"
            else:
                row, reason = decode(msg)
            if row is None:
                pending_offsets = {rec["offset"] for rec in self._pending_dead}
                if msg.offset in self.dead_offsets or msg.offset in pending_offsets:
                    self.metrics.duplicates_skipped += 1  # re-delivered, already dead-lettered
                    continue
                self._pending_dead.append(dead_letter(msg, str(reason)))
                continue
            sid = row["session_id"]
            if sid in self.seen or sid in in_batch:
                self.metrics.duplicates_skipped += 1
                continue
            in_batch.add(sid)
            rows.append(row)
            row_msgs.append(msg)

        if rows:
            scored, kept = self._score(rows, row_msgs)
            if len(scored):
                scored_at = parse_iso(str(scored["scored_at"].iloc[0]))
                latency = [
                    (scored_at - parse_iso(m.published_at)).total_seconds() * 1000.0 for m in kept
                ]
                scored["latency_ms"] = latency
                self._write_scored(scored)
                self.seen.update(scored["session_id"])
                n_degraded = int((scored["status"] == "degraded").sum())
                self.metrics.degraded += n_degraded
                self.metrics.ok += len(scored) - n_degraded
                self.metrics.flagged += int(scored["is_flagged"].sum())
                self.metrics.needs_review += int(scored["needs_review"].sum())
                self.metrics.latencies.extend(x for x in latency if math.isfinite(x))

        if self._pending_dead:
            with self.paths.dead_letter.open("a", encoding="utf-8", newline="\n") as fh:
                for rec in self._pending_dead:
                    fh.write(json.dumps(rec) + "\n")
                fh.flush()
                os.fsync(fh.fileno())
            self.metrics.rejected += len(self._pending_dead)
            self.dead_offsets.update(rec["offset"] for rec in self._pending_dead)

        crash_after = self.settings.crash_after
        if crash_after is not None and data and self.metrics.processed >= crash_after:
            log(f"VIGIL_CRASH_AFTER={crash_after}: test hook, exiting 137 before the ack")
            sys.stdout.flush()
            os._exit(EXIT_CRASH_HOOK)

        if batch:
            self.transport.ack(batch[-1].offset)
        self.metrics.lag = self.transport.lag()
        self.metrics.lag_max = max(self.metrics.lag_max, self.metrics.lag)
        return eos

    def _write_scored(self, scored: pd.DataFrame) -> None:
        path = self.paths.scored
        new = not path.exists() or path.stat().st_size == 0
        with path.open("a", encoding="utf-8", newline="") as fh:
            write_scored_rows(fh, scored, header=new)
            fh.flush()
            os.fsync(fh.fileno())

    def run(self) -> int:
        wait_s = self.settings.batch_wait_ms / 1000.0
        try:
            while not self.stop_requested:
                batch = self.transport.consume(self.settings.batch_size, wait_s)
                if batch:
                    self.process(batch)
                if self.transport.is_drained():
                    self.metrics.lag = self.transport.lag()
                    self.emit_metrics(final=True)
                    log("end of stream reached; every message before it is acked")
                    return 0
                if time.monotonic() - self.last_metrics >= METRICS_EVERY_S:
                    self.metrics.lag = self.transport.lag()
                    self.metrics.lag_max = max(self.metrics.lag_max, self.metrics.lag)
                    self.emit_metrics()
            self.metrics.lag = self.transport.lag()
            self.emit_metrics(final=True)
            log("interrupted; the current batch was finished and acked")
            return EXIT_INTERRUPTED
        except TransportError as exc:
            print(f"worker: transport failed: {exc}", file=sys.stderr, flush=True)
            self.emit_metrics(final=True, transport_ok=False)
            return EXIT_TRANSPORT
        finally:
            self.metrics_fh.close()
            self.transport.close()


def reset_outputs(paths: OutputPaths) -> None:
    for path in (paths.checkpoint, paths.scored, paths.dead_letter, paths.worker_metrics):
        path.unlink(missing_ok=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m vigil.worker", description=__doc__)
    parser.add_argument(
        "--reset",
        action="store_true",
        help="delete the checkpoint, scored_sessions.csv, dead_letter.jsonl, worker_metrics.jsonl",
    )
    args = parser.parse_args(argv)
    try:
        settings = load_settings()
    except ConfigError as exc:
        print(f"worker: {exc}", file=sys.stderr)
        return 2
    try:
        model = load_model(settings.model_path)
    except ModelLoadError as exc:  # before any output file is created or touched
        print(f"worker: cannot load model: {exc}", file=sys.stderr)
        return 2

    paths = settings.paths
    if settings.transport != "local":  # connect before any output file is created or touched
        try:
            transport = get_transport(settings.transport, settings.output_dir, "consumer", settings)
        except TransportError as exc:
            print(f"worker: {exc}", file=sys.stderr)
            return 2
    if args.reset:
        reset_outputs(paths)
    paths.root.mkdir(parents=True, exist_ok=True)
    if settings.transport == "local":  # the local transport lives under the output dir
        try:
            transport = get_transport(settings.transport, settings.output_dir, "consumer", settings)
        except TransportError as exc:
            print(f"worker: {exc}", file=sys.stderr)
            return 2

    worker = Worker(settings, model, transport, paths)
    if worker.seen:
        log(f"resuming: {len(worker.seen)} sessions already in {display_path(paths.scored)}")
    log(
        f"ready: model {model.model_version} (threshold {model.threshold:.4f}), "
        f"batch {settings.batch_size}, wait {settings.batch_wait_ms:g} ms, "
        f"output {display_path(paths.root)}"
        + (f", {transport.describe()}" if hasattr(transport, "describe") else "")
    )

    def on_sigint(signum: int, frame: Any) -> None:
        if worker.stop_requested:  # second Ctrl+C: stop now (still at-least-once safe)
            raise KeyboardInterrupt
        worker.stop_requested = True

    signal.signal(signal.SIGINT, on_sigint)
    return worker.run()


if __name__ == "__main__":
    sys.exit(main())
