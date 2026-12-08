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

R1 (full-file parity over Redis) runs in ``tests/test_redis.py`` only. The table has the same
format as ``vigil.demo_failures``; exit 1 if any scenario fails.
"""

from __future__ import annotations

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


SCENARIOS: tuple[Callable[[Path], Result], ...] = (
    crash_restart,
    dead_consumer,
    poison_entry,
    unreachable,
)


def main(argv: list[str] | None = None) -> int:
    if not redis_available():
        url = urlsplit(load_settings().redis_url)  # host and port only: no password
        where = f"{url.hostname}:{url.port or 6379}"
        print(f"note: Redis at {where} does not answer; R2-R4 will fail (run: make redis-up)")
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
