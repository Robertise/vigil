"""Redis failure scenarios: ``python -m vigil.demo_failures_redis`` (needs ``make redis-up``).

Each scenario uses its own stream key (``vigil:test:<uuid>``) and temp output dir, runs at
``VIGIL_RATE=0`` on the first 1000 rows, and deletes its keys at the end.

R2 crash + restart   the worker exits 137 after writing, before acking; the same consumer
                     restarts, replays its pending entries -> nothing lost, nothing duplicated
R3 dead consumer     ``worker-2`` dies with entries pending; ``worker-1`` claims them
                     (``XAUTOCLAIM``) and finishes the stream
R4 poison entry      one entry already delivered ``VIGIL_MAX_DELIVERIES`` times to a consumer that
                     never acks -> ``worker-1`` claims it, dead-letters it as ``poison_message``
R5 Redis unreachable worker exits 2 with a ``make redis-up`` hint and creates no output file
R6 split             ``run_stream --workers 3``: every worker gets rows, the merge equals batch
                     scoring of the same rows, nothing duplicated
R7 one worker dies   ``worker-2`` exits 137 mid-run; the other two claim its pending entries;
                     the merge drops the re-scored duplicates and still equals batch scoring

R1 (full-file parity over Redis) runs in ``tests/test_redis.py`` only. The table has the same
format as ``vigil.demo_failures``; exit 1 if any scenario fails.
"""

from __future__ import annotations

import json
import sys
import tempfile
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from vigil.config import OutputPaths, load_settings
from vigil.demo_failures import Result, child_env, read_jsonl, read_scored, run_module

LIMIT = 1000
UNREACHABLE_URL = "redis://127.0.0.1:6390/0"
REDIS_VARS = (
    "VIGIL_STREAM_KEY",
    "VIGIL_GROUP",
    "VIGIL_CONSUMER",
    "VIGIL_CLAIM_IDLE_MS",
    "VIGIL_MAX_DELIVERIES",
    "VIGIL_REDIS_RETRY_S",
)


def redis_env(out_dir: Path, key: str, **overrides: str) -> dict[str, str]:
    """``child_env`` on the redis transport with stream ``key`` and the default group/consumer."""
    env = child_env(out_dir, VIGIL_TRANSPORT="redis", VIGIL_STREAM_KEY=key)
    for var in REDIS_VARS[1:]:
        env.pop(var, None)
    env.update(overrides)
    return env


def client() -> Any:
    import redis

    return redis.Redis.from_url(load_settings().redis_url, decode_responses=True)


def redis_available() -> bool:
    """True if the ``redis`` package imports and ``REDIS_URL`` answers a ping."""
    try:
        import redis
    except ImportError:
        return False
    try:
        r = client()
        try:
            return bool(r.ping())
        finally:
            r.close()
    except (redis.RedisError, OSError, ValueError):
        return False


@contextmanager
def temp_stream() -> Iterator[str]:
    """A fresh stream key; the key and its eos key are deleted afterwards."""
    key = f"vigil:test:{uuid.uuid4().hex}"
    try:
        yield key
    finally:
        r = client()
        try:
            r.delete(key, f"{key}:eos")
        finally:
            r.close()


def group_info(key: str, group: str = "vigil-workers") -> dict[str, Any]:
    r = client()
    try:
        return next((g for g in r.xinfo_groups(key) if g["name"] == group), {})
    finally:
        r.close()


def publish(out: Path, key: str, limit: int = LIMIT) -> int:
    """Run the producer (``--reset --limit``) on stream ``key``; return its exit code."""
    return run_module("vigil.producer", ["--reset", "--limit", str(limit)], redis_env(out, key))


def final_metrics(paths: OutputPaths) -> dict[str, Any]:
    metrics = read_jsonl(paths.worker_metrics)
    return metrics[-1] if metrics else {}


# ------------------------------------------------------------------------------ scenarios


def parity(tmp: Path) -> tuple[Any, dict[str, Any], OutputPaths]:
    """R1 helper: the whole file through ``run_stream`` over Redis."""
    out = tmp / "r1_parity"
    with temp_stream() as key:
        proc = run_module("vigil.run_stream", [], redis_env(out, key))
        info = group_info(key)
    return proc, info, OutputPaths(out)


def crash_restart(tmp: Path) -> Result:
    out = tmp / "r2_crash_restart"
    paths = OutputPaths(out)
    with temp_stream() as key:
        pub = publish(out, key)
        first = run_module(
            "vigil.worker", ["--reset"], redis_env(out, key, VIGIL_CRASH_AFTER="400")
        )
        rows_at_crash = len(read_scored(paths))
        second = run_module("vigil.worker", [], redis_env(out, key))
        info = group_info(key)
    ids = [r["session_id"] for r in read_scored(paths)]
    dup_rows = len(ids) - len(set(ids))
    skipped = final_metrics(paths).get("duplicates_skipped", -1)
    passed = (
        pub.returncode == 0
        and first.returncode == 137
        and second.returncode == 0
        and len(set(ids)) == LIMIT
        and dup_rows == 0
        and skipped >= 1
    )
    return Result(
        "R2 crash + restart",
        f"exit 137, restart (same consumer) exit 0; {LIMIT} unique ids, 0 duplicated rows, "
        "duplicates_skipped >= 1",
        f"exit {first.returncode} ({rows_at_crash} rows written), restart exit "
        f"{second.returncode}; {len(set(ids))} unique ids, {dup_rows} duplicated rows, "
        f"duplicates_skipped {skipped}; pending {info.get('pending')}",
        passed,
    )


def dead_consumer(tmp: Path) -> Result:
    out = tmp / "r3_dead_consumer"
    paths = OutputPaths(out)
    with temp_stream() as key:
        pub = publish(out, key)
        first = run_module(
            "vigil.worker",
            ["--reset"],
            redis_env(out, key, VIGIL_CONSUMER="worker-2", VIGIL_CRASH_AFTER="200"),
        )
        left = group_info(key).get("pending")
        second = run_module(
            "vigil.worker",
            [],
            redis_env(out, key, VIGIL_CONSUMER="worker-1", VIGIL_CLAIM_IDLE_MS="500"),
        )
        info = group_info(key)
    ids = [r["session_id"] for r in read_scored(paths)]
    dup_rows = len(ids) - len(set(ids))
    claimed = final_metrics(paths).get("claimed", -1)
    passed = (
        pub.returncode == 0
        and first.returncode == 137
        and second.returncode == 0
        and len(set(ids)) == LIMIT
        and dup_rows == 0
        and claimed >= 1
    )
    return Result(
        "R3 dead consumer reclaimed",
        f"worker-2 exit 137; worker-1 exit 0, claimed >= 1; {LIMIT} unique ids, 0 duplicated rows",
        f"worker-2 exit {first.returncode} ({left} pending); worker-1 exit {second.returncode}, "
        f"claimed {claimed}; {len(set(ids))} unique ids, {dup_rows} duplicated rows; "
        f"pending {info.get('pending')}",
        passed,
    )


def poison_entry(tmp: Path) -> Result:
    out = tmp / "r4_poison"
    paths = OutputPaths(out)
    max_deliveries = 5
    with temp_stream() as key:
        pub = publish(out, key)
        r = client()
        try:
            r.xgroup_create(key, "vigil-workers", id="0", mkstream=True)
            r.xreadgroup("vigil-workers", "ghost", {key: ">"}, count=1)
            # Re-reading the ghost's own history with ID 0 raises the delivery counter.
            for _ in range(max_deliveries - 1):
                r.xreadgroup("vigil-workers", "ghost", {key: "0"}, count=1)
            ghost = r.xpending_range(key, "vigil-workers", "-", "+", 10, consumername="ghost")
        finally:
            r.close()
        delivered = ghost[0]["times_delivered"] if ghost else 0
        proc = run_module(
            "vigil.worker",
            ["--reset"],
            redis_env(
                out,
                key,
                VIGIL_CLAIM_IDLE_MS="1",
                VIGIL_MAX_DELIVERIES=str(max_deliveries),
            ),
        )
        info = group_info(key)
    dead = read_jsonl(paths.dead_letter)
    reasons = [d["reason"] for d in dead]
    scored = read_scored(paths)
    ids = {row["session_id"] for row in scored}
    passed = (
        pub.returncode == 0
        and delivered == max_deliveries
        and proc.returncode == 0
        and reasons == ["poison_message"]
        and len(scored) == len(ids) == LIMIT - 1
    )
    return Result(
        "R4 poison entry",
        f"entry delivered {max_deliveries}x to 'ghost' (never acked); worker-1 claims it: "
        f"1 dead letter poison_message, {LIMIT - 1} rows scored, exit 0",
        f"ghost delivery count {delivered} (via XREADGROUP ID 0); {len(reasons)} dead letters "
        f"{reasons}; {len(scored)} rows ({len(ids)} unique); exit {proc.returncode}; "
        f"pending {info.get('pending')}",
        passed,
    )


def unreachable(tmp: Path) -> Result:
    out = tmp / "r5_unreachable"
    env = redis_env(out, "vigil:test:unreachable", REDIS_URL=UNREACHABLE_URL)
    proc = run_module("vigil.worker", ["--reset"], env)
    lines = [ln for ln in proc.stderr.strip().splitlines() if ln.strip()]
    msg = lines[-1] if lines else ""
    created = out.exists()
    passed = proc.returncode == 2 and "make redis-up" in proc.stderr and not created
    return Result(
        "R5 Redis unreachable",
        f"REDIS_URL={UNREACHABLE_URL}: exit 2, hint 'make redis-up', no output created",
        f"exit {proc.returncode} '{msg}'; output dir created: {'YES' if created else 'no'}",
        passed,
    )


def compare_with_batch(scored_csv: Path, limit: int = LIMIT) -> tuple[float, bool, int]:
    """(max |delta risk_score|, flags/status/issues/needs_review identical, rows matched) of
    ``scored_csv`` against ``score_frame`` on the first ``limit`` rows of the stream file."""
    import numpy as np
    import pandas as pd

    from vigil.features import load_raw_csv
    from vigil.scoring import load_model, score_frame

    settings = load_settings()
    if not scored_csv.exists():
        return float("inf"), False, 0
    s = pd.read_csv(scored_csv, dtype={"issues": str}, keep_default_na=False)
    b = score_frame(load_model(settings.model_path), load_raw_csv(settings.stream_csv).head(limit))
    m = s.merge(b, on="session_id", suffixes=("_s", "_b"))
    if m.empty:
        return float("inf"), False, 0
    delta = float(np.abs(m["risk_score_s"] - m["risk_score_b"]).max())
    same = all(
        (m[f"{c}_s"] == m[f"{c}_b"]).all()
        for c in ("is_flagged", "status", "issues", "needs_review")
    )
    return delta, same, len(m)


def multi_worker(out: Path, key: str, **overrides: str) -> tuple[Any, dict[str, Any]]:
    """``run_stream --workers 3 --limit LIMIT``; returns (process, merge summary or {})."""
    proc = run_module(
        "vigil.run_stream",
        ["--workers", "3", "--limit", str(LIMIT)],
        redis_env(out, key, **overrides),
    )
    summary_path = out / "merge_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
    return proc, summary


def split(tmp: Path) -> Result:
    out = tmp / "r6_split"
    with temp_stream() as key:
        proc, summary = multi_worker(out, key)
        info = group_info(key)
    rows = read_scored(OutputPaths(out))
    ids = {r["session_id"] for r in rows}
    delta, same, matched = compare_with_batch(OutputPaths(out).scored)
    per_worker = summary.get("workers", {})
    passed = (
        proc.returncode == 0
        and len(rows) == len(ids) == LIMIT
        and summary.get("duplicates_removed") == 0
        and len(per_worker) == 3
        and all(v > 0 for v in per_worker.values())
        and matched == LIMIT
        and delta <= 1e-12
        and same
        and (info.get("lag"), info.get("pending")) == (0, 0)
    )
    return Result(
        "R6 split over 3 workers",
        f"exit 0; {LIMIT} unique ids, 0 duplicates removed, every worker > 0 rows; "
        "max abs(d) <= 1e-12 vs score_frame, same flags; lag 0, pending 0",
        f"exit {proc.returncode}; {len(ids)} unique ids ({len(rows)} rows), "
        f"{summary.get('duplicates_removed')} duplicates removed, workers {per_worker}; "
        f"max abs(d) {delta:.3g}, same flags {same}; lag {info.get('lag')}, "
        f"pending {info.get('pending')}",
        passed,
    )


def worker_dies(tmp: Path) -> Result:
    out = tmp / "r7_worker_dies"
    with temp_stream() as key:
        proc, summary = multi_worker(
            out,
            key,
            VIGIL_CRASH_CONSUMER="worker-2",
            VIGIL_CRASH_AFTER="100",
            VIGIL_CLAIM_IDLE_MS="1000",
        )
        info = group_info(key)
    warning = "WARNING: worker-2 exited 137; its pending entries were claimed by the other workers"
    rows = read_scored(OutputPaths(out))
    ids = {r["session_id"] for r in rows}
    delta, same, matched = compare_with_batch(OutputPaths(out).scored)
    removed = summary.get("duplicates_removed", -1)
    passed = (
        proc.returncode == 0
        and warning in proc.stdout
        and len(rows) == len(ids) == LIMIT
        and removed >= 1
        and matched == LIMIT
        and delta <= 1e-12
        and same
        and info.get("pending") == 0
    )
    return Result(
        "R7 one of 3 workers dies",
        "worker-2 exit 137, run_stream exit 0 + WARNING; "
        f"{LIMIT} unique ids, duplicates removed >= 1, max abs(d) <= 1e-12, same flags; pending 0",
        f"run_stream exit {proc.returncode}, WARNING printed: {warning in proc.stdout}; "
        f"{len(ids)} unique ids ({len(rows)} rows), {removed} duplicates removed, "
        f"workers {summary.get('workers')}; max abs(d) {delta:.3g}, same flags {same}; "
        f"pending {info.get('pending')}",
        passed,
    )


SCENARIOS: tuple[Callable[[Path], Result], ...] = (
    crash_restart,
    dead_consumer,
    poison_entry,
    unreachable,
    split,
    worker_dies,
)


def main(argv: list[str] | None = None) -> int:
    if not redis_available():
        url = urlsplit(load_settings().redis_url)  # host and port only: no password
        where = f"{url.hostname}:{url.port or 6379}"
        print(f"note: Redis at {where} does not answer; only R5 can pass (run: make redis-up)")
    results: list[Result] = []
    with tempfile.TemporaryDirectory(prefix="vigil-redis-demo-", ignore_cleanup_errors=True) as tmp:
        for scenario in SCENARIOS:
            print(f"running {scenario.__name__} ...", flush=True)
            try:
                results.append(scenario(Path(tmp)))
            except Exception as exc:  # e.g. Redis went away mid-scenario
                results.append(Result(scenario.__name__, "-", f"error: {exc!r}"[:300], False))
    print()
    print("| scenario | expected | observed | result |")
    print("|---|---|---|---|")
    for r in results:
        print(f"| {r.scenario} | {r.expected} | {r.observed} | {'PASS' if r.passed else 'FAIL'} |")
    failed = [r.scenario for r in results if not r.passed]
    print()
    print(f"{len(results) - len(failed)}/{len(results)} scenarios passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
