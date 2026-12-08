"""Run worker and producer together: ``python -m vigil.run_stream [--limit N]``.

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
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import threading
import time
from typing import IO

from vigil.config import ConfigError, load_settings
from vigil.transport import TransportError, reset_stream

WORKER_READY = "worker: ready:"  # printed by vigil.worker once the model is loaded
POLL_S = 0.1
STOP_GRACE_S = 10.0
EXIT_INTERRUPTED = 130


def _pump(
    stream: IO[str], prefix: str, ready: threading.Event | None, lock: threading.Lock
) -> None:
    own = prefix.strip("[]") + ": "  # "[worker]" already says "worker: "
    for line in stream:
        if ready is not None and line.startswith(WORKER_READY):
            ready.set()
        text = line.rstrip().removeprefix(own)
        with lock:
            sys.stdout.write(f"{prefix} {text}\n")
            sys.stdout.flush()
    stream.close()


def _start(
    module: str, args: list[str], prefix: str, ready: threading.Event | None, lock: threading.Lock
) -> tuple[subprocess.Popen[str], threading.Thread]:
    env = dict(os.environ, PYTHONUNBUFFERED="1")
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
    thread = threading.Thread(target=_pump, args=(proc.stdout, prefix, ready, lock), daemon=True)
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
    args = parser.parse_args(argv)
    try:
        settings = load_settings()  # fail fast with one clear line, before starting anything
    except ConfigError as exc:
        print(f"run_stream: {exc}", file=sys.stderr)
        return 2
    try:
        reset_stream(settings)
    except TransportError as exc:
        print(f"run_stream: {exc}", file=sys.stderr)
        return 2
    producer_args = [] if args.limit is None else ["--limit", str(args.limit)]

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


if __name__ == "__main__":
    sys.exit(main())
