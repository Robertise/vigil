"""Run worker(s) and producer together: ``python -m vigil.run_stream [--limit N] [--workers N]``.

Order: delete the previous run's stream (``transport.reset_stream``: the local log and
checkpoint, or the Redis stream key and its eos key), start ``vigil.worker --reset`` (which
deletes output files and the local checkpoint, never the Redis stream), wait until it reports
that the model is loaded, then start ``vigil.producer [--limit N]`` WITHOUT ``--reset``: on
Redis, deleting the stream after the worker created its consumer group would delete the group.
The worker is up before the first message, so the latencies it reports are real streaming
latencies, not process start-up time; and it can never read a stale stream, because that
stream is gone before it starts.

Both children get this process's environment; their output is prefixed ``[producer]`` /
``[worker]``. If the worker exits non-zero the producer is terminated and the worker's code is
returned; if the producer fails, the worker is stopped (no end-of-stream marker will come).
Exit 0 only if both exit 0. Standard library only, so the runner itself starts fast.

Redis (``VIGIL_TRANSPORT=redis``; one code path for any ``--workers N``, default
``VIGIL_WORKERS``): reset the stream and delete ``DIR/workers/`` and the previous merged files;
start N workers, worker k with ``VIGIL_CONSUMER=worker-k`` and
``VIGIL_OUTPUT_DIR=DIR/workers/worker-k`` (prefix ``[worker-k]``, or ``[worker]`` when N = 1);
wait until all are ready; start the producer. A failing producer stops every worker (no merge).
A failing worker does not stop the others: they claim its pending entries after
``VIGIL_CLAIM_IDLE_MS``. Once every worker has exited and at least one exited 0 (the group is
drained), the parts are merged into ``DIR`` (``vigil.merge_outputs``). ``VIGIL_CRASH_CONSUMER``
(test hook) gives ``VIGIL_CRASH_AFTER`` to that consumer only. The local transport supports one
worker.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import IO

from vigil.config import ConfigError, Settings, load_settings
from vigil.transport import TransportError, reset_stream

WORKER_READY = "worker: ready:"  # printed by vigil.worker once the model is loaded
PRODUCER_START = "producer: start:"  # printed by vigil.producer just before the first publish
POLL_S = 0.1
STOP_GRACE_S = 10.0
EXIT_INTERRUPTED = 130


def _pump(
    stream: IO[str],
    prefix: str,
    ready: threading.Event | None,
    lock: threading.Lock,
    own: str | None = None,
    ready_line: str = WORKER_READY,
    seen_at: list[float] | None = None,
) -> None:
    own = own or prefix.strip("[]") + ": "  # "[worker]" already says "worker: "
    for line in stream:
        if ready is not None and line.startswith(ready_line):
            if seen_at is not None and not ready.is_set():
                seen_at.append(time.monotonic())
            ready.set()
        text = line.rstrip().removeprefix(own)
        with lock:
            sys.stdout.write(f"{prefix} {text}\n")
            sys.stdout.flush()
    stream.close()


def _start(
    module: str,
    args: list[str],
    prefix: str,
    ready: threading.Event | None,
    lock: threading.Lock,
    env: dict[str, str] | None = None,
    own: str | None = None,
    ready_line: str = WORKER_READY,
    seen_at: list[float] | None = None,
) -> tuple[subprocess.Popen[str], threading.Thread]:
    env = dict(os.environ if env is None else env, PYTHONUNBUFFERED="1")
    proc = subprocess.Popen(
        [sys.executable, "-m", module, *args],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
    )
    assert proc.stdout is not None
    thread = threading.Thread(
        target=_pump,
        args=(proc.stdout, prefix, ready, lock, own, ready_line, seen_at),
        daemon=True,
    )
    thread.start()
    return proc, thread


def _stop(proc: subprocess.Popen[str] | None) -> None:
    if proc is not None and proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(STOP_GRACE_S)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m vigil.run_stream", description=__doc__)
    parser.add_argument("--limit", type=int, default=None, help="replay only the first N rows")
    parser.add_argument(
        "--workers", type=int, default=None, help="number of workers (default: VIGIL_WORKERS)"
    )
    args = parser.parse_args(argv)
    try:
        settings = load_settings()  # fail fast with one clear line, before starting anything
    except ConfigError as exc:
        print(f"run_stream: {exc}", file=sys.stderr)
        return 2
    n_workers = settings.workers if args.workers is None else args.workers
    if n_workers < 1:
        print("run_stream: --workers must be >= 1", file=sys.stderr)
        return 2
    if settings.transport == "redis":
        return _run_redis(settings, n_workers, args.limit)
    if n_workers > 1:
        print(
            "run_stream: local transport supports one worker (use VIGIL_TRANSPORT=redis for more)",
            file=sys.stderr,
        )
        return 2
    return _run_local(settings, args.limit)


def _run_local(settings: Settings, limit: int | None) -> int:
    try:
        reset_stream(settings)
    except TransportError as exc:
        print(f"run_stream: {exc}", file=sys.stderr)
        return 2
    producer_args = [] if limit is None else ["--limit", str(limit)]

    lock = threading.Lock()
    ready = threading.Event()
    worker, w_thread = _start("vigil.worker", ["--reset"], "[worker]", ready, lock)
    producer: subprocess.Popen[str] | None = None
    p_thread: threading.Thread | None = None
    try:
        while not ready.is_set():
            if worker.poll() is not None:  # e.g. the model failed to load
                w_thread.join()
                return worker.returncode or 1
            ready.wait(POLL_S)
        producer, p_thread = _start("vigil.producer", producer_args, "[producer]", None, lock)

        while True:
            w_code, p_code = worker.poll(), producer.poll()
            if w_code is not None:
                if w_code != 0:
                    _stop(producer)
                else:
                    producer.wait()
                break
            if p_code not in (None, 0):  # no end-of-stream marker will come
                _stop(worker)
                break
            time.sleep(POLL_S)
        p_thread.join()
        w_thread.join()
        if worker.returncode != 0:
            return worker.returncode
        return producer.returncode
    except KeyboardInterrupt:
        # Ctrl+C reaches the children too: give the worker time to finish and ack its batch.
        for proc in (worker, producer):
            if proc is not None:
                try:
                    proc.wait(STOP_GRACE_S)
                except subprocess.TimeoutExpired:
                    _stop(proc)
        return EXIT_INTERRUPTED


def _worker_env(settings: Settings, name: str, out_dir: Path) -> dict[str, str]:
    env = dict(os.environ, VIGIL_CONSUMER=name, VIGIL_OUTPUT_DIR=str(out_dir))
    env.pop("VIGIL_CRASH_CONSUMER", None)
    if settings.crash_consumer is not None and name != settings.crash_consumer:
        env.pop("VIGIL_CRASH_AFTER", None)
    return env


def _run_redis(settings: Settings, n: int, limit: int | None) -> int:
    root = settings.output_dir
    try:
        reset_stream(settings)
    except TransportError as exc:
        print(f"run_stream: {exc}", file=sys.stderr)
        return 2
    shutil.rmtree(root / "workers", ignore_errors=True)
    for name in ("scored_sessions.csv", "dead_letter.jsonl", "merge_summary.json"):
        (root / name).unlink(missing_ok=True)
    producer_args = [] if limit is None else ["--limit", str(limit)]

    lock = threading.Lock()
    names = [f"worker-{k}" for k in range(1, n + 1)]
    readies = [threading.Event() for _ in names]
    workers: list[subprocess.Popen[str]] = []
    threads: list[threading.Thread] = []
    for name, ready in zip(names, readies, strict=True):
        prefix = "[worker]" if n == 1 else f"[{name}]"
        env = _worker_env(settings, name, root / "workers" / name)
        proc, thread = _start("vigil.worker", ["--reset"], prefix, ready, lock, env, "worker: ")
        workers.append(proc)
        threads.append(thread)
    producer: subprocess.Popen[str] | None = None
    p_thread: threading.Thread | None = None

    def stop_all() -> None:
        for proc in workers:
            _stop(proc)

    try:
        while not all(r.is_set() for r in readies):
            for proc, ready in zip(workers, readies, strict=True):
                if not ready.is_set() and proc.poll() is not None:  # e.g. Redis unreachable
                    stop_all()
                    for t in threads:
                        t.join()
                    return proc.returncode or 1
            time.sleep(POLL_S)
        # The clock starts when the producer starts publishing (its "start:" line), not at
        # process launch: importing pandas and reading the CSV is not pipeline time.
        launched = time.monotonic()
        started = threading.Event()
        started_at: list[float] = []
        producer, p_thread = _start(
            "vigil.producer",
            producer_args,
            "[producer]",
            started,
            lock,
            ready_line=PRODUCER_START,
            seen_at=started_at,
        )

        last_exit = launched
        while True:
            p_code = producer.poll()
            if p_code not in (None, 0):  # no end-of-stream marker will come
                stop_all()
                p_thread.join()
                for t in threads:
                    t.join()
                return p_code
            codes = [w.poll() for w in workers]
            if all(c is not None for c in codes):
                last_exit = time.monotonic()
                if all(c != 0 for c in codes):
                    _stop(producer)  # nobody left to consume
                break
            time.sleep(POLL_S)
        producer.wait()
        p_thread.join()
        for t in threads:
            t.join()
        codes = [w.returncode for w in workers]
        if all(c != 0 for c in codes):
            return codes[0]
        if producer.returncode != 0:
            return producer.returncode

        from vigil.merge_outputs import MergeError, merge_outputs  # pandas-free, but not tiny

        try:
            result = merge_outputs(root, settings.stream_csv)
        except MergeError as exc:
            print(f"merge: {exc}", file=sys.stderr, flush=True)
            return exc.code
        print(result.line, flush=True)
        for name, code in zip(names, codes, strict=True):
            if code != 0:
                print(
                    f"WARNING: {name} exited {code}; its pending entries were claimed by the "
                    "other workers",
                    flush=True,
                )
        start = started_at[0] if started_at else launched
        elapsed = last_exit - start
        rows = result.summary["rows_out"]
        rate = rows / elapsed if elapsed > 0 else 0.0
        print(
            f"run_stream: {n} workers, {rows} rows in {elapsed:.1f} s ({rate:.1f} rows/s "
            "from producer start to last worker exit)",
            flush=True,
        )
        return 0
    except KeyboardInterrupt:
        for proc in (*workers, producer):
            if proc is not None:
                try:
                    proc.wait(STOP_GRACE_S)
                except subprocess.TimeoutExpired:
                    _stop(proc)
        return EXIT_INTERRUPTED


if __name__ == "__main__":
    sys.exit(main())
