"""Redis Streams transport: scenarios R1-R5 and transport-level tests.

Tests marked ``redis`` need a running server (``make test-redis`` starts one) and skip when the
``redis`` package is missing or ``REDIS_URL`` does not answer. R5 needs no server and runs in
plain ``make test``.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from vigil import config, demo_failures_redis, features, merge_outputs
from vigil.config import ConfigError, load_settings
from vigil.scoring import load_model, score_frame
from vigil.transport import TransportError, get_transport, reset_stream

HAVE_REDIS_PKG = importlib.util.find_spec("redis") is not None
needs_redis = pytest.mark.skipif(
    not demo_failures_redis.redis_available(),
    reason="needs the redis package and a Redis at REDIS_URL (make redis-up)",
)


def _settings(key: str, **env: str):
    return load_settings({"VIGIL_TRANSPORT": "redis", "VIGIL_STREAM_KEY": key, **env})


# ------------------------------------------------------------------------- no server needed


def test_redis_settings_defaults_and_validation() -> None:
    s = load_settings({})
    assert (s.redis_url, s.stream_key, s.group, s.consumer) == (
        "redis://localhost:6379/0",
        "vigil:sessions",
        "vigil-workers",
        "worker-1",
    )
    assert (s.claim_idle_ms, s.max_deliveries, s.redis_retry_s) == (30000, 5, 30.0)
    assert load_settings({"VIGIL_TRANSPORT": "redis"}).transport == "redis"
    with pytest.raises(ConfigError, match="must start with redis:// or rediss://") as exc:
        load_settings({"REDIS_URL": "http://user:secret@host:6379"})
    assert "secret" not in str(exc.value)
    with pytest.raises(ConfigError, match="must be an integer >= 1"):
        load_settings({"VIGIL_CLAIM_IDLE_MS": "0"})
    with pytest.raises(ConfigError, match="must be an integer >= 1"):
        load_settings({"VIGIL_MAX_DELIVERIES": "0"})
    with pytest.raises(ConfigError, match="must be a finite number >= 0"):
        load_settings({"VIGIL_REDIS_RETRY_S": "-1"})


def test_local_is_drained_and_stats(tmp_path: Path) -> None:
    producer = get_transport("local", tmp_path, "producer")
    for i in range(3):
        producer.publish(f"m{i}")
    consumer = get_transport("local", tmp_path, "consumer")
    assert consumer.stats() == {}
    batch = consumer.consume(10, 0.0)
    consumer.ack(batch[-1].offset)
    assert not consumer.is_drained()  # no end-of-stream marker yet
    producer.publish_eos(3)
    eos = consumer.consume(10, 0.0)
    assert [m.control for m in eos] == ["eos"] and not consumer.is_drained()
    consumer.ack(eos[-1].offset)
    assert consumer.is_drained() and producer.is_drained()
    producer.close()
    consumer.close()


def test_redis_transport_needs_settings(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="needs settings"):
        get_transport("redis", tmp_path, "consumer")


@pytest.mark.skipif(not HAVE_REDIS_PKG, reason="needs the redis package (uv run --extra redis)")
def test_r5_redis_unreachable(tmp_path: Path) -> None:
    result = demo_failures_redis.unreachable(tmp_path)
    assert result.passed, result.observed


@pytest.mark.skipif(not HAVE_REDIS_PKG, reason="needs the redis package (uv run --extra redis)")
def test_unreachable_message_hides_password(tmp_path: Path) -> None:
    s = _settings("k", REDIS_URL="redis://user:s3cret@127.0.0.1:6390/2")
    with pytest.raises(TransportError) as exc:
        get_transport("redis", tmp_path, "consumer", s)
    msg = str(exc.value)
    assert "cannot reach Redis at 127.0.0.1:6390/2; start it with: make redis-up" in msg
    assert "s3cret" not in msg and "user" not in msg


# ----------------------------------------------------------------------------- server needed


@pytest.mark.redis
@needs_redis
def test_transport_publish_consume_ack(tmp_path: Path) -> None:
    with demo_failures_redis.temp_stream() as key:
        s = _settings(key)
        consumer = get_transport("redis", tmp_path, "consumer", s)  # group first: id 0 anyway
        producer = get_transport("redis", tmp_path, "producer", s)
        assert [producer.publish(f"m{i}") for i in range(5)] == [0, 1, 2, 3, 4]
        assert consumer.lag() == 5 and not consumer.is_drained()
        batch = consumer.consume(3, 0.0)
        assert [(m.offset, m.value, m.deliveries) for m in batch] == [
            (0, "m0", 1),
            (1, "m1", 1),
            (2, "m2", 1),
        ]
        assert consumer.stats()["pending"] == 3
        consumer.ack(2)
        producer.publish_eos(5)
        rest = consumer.consume(10, 0.2)
        assert [m.offset for m in rest] == [3, 4, 5]
        assert rest[-1].control == "eos" and rest[-1].count == 5 and rest[-1].value is None
        assert not consumer.is_drained()
        consumer.ack(rest[-1].offset)
        assert consumer.lag() == 0 and consumer.is_drained()
        stats = consumer.stats()
        assert (stats["group_lag"], stats["pending"], stats["consumers"]) == (0, 0, 1)
        producer.close()
        consumer.close()

        # A second producer continues the sequence; reset_stream deletes stream, eos key, group.
        again = get_transport("redis", tmp_path, "producer", s)
        assert again.publish("x") == 6
        again.close()
        reset_stream(s)
        r = demo_failures_redis.client()
        assert r.exists(key, f"{key}:eos") == 0
        r.close()


@pytest.mark.redis
@needs_redis
def test_restart_replays_own_pending_with_delivery_count(tmp_path: Path) -> None:
    with demo_failures_redis.temp_stream() as key:
        s = _settings(key)
        producer = get_transport("redis", tmp_path, "producer", s)
        for i in range(4):
            producer.publish(f"m{i}")
        producer.close()
        first = get_transport("redis", tmp_path, "consumer", s)
        assert len(first.consume(4, 0.0)) == 4
        first.ack(1)
        first.close()  # "crash" with 2 and 3 pending
        second = get_transport("redis", tmp_path, "consumer", s)
        replay = second.consume(10, 0.0)
        assert [(m.offset, m.deliveries) for m in replay] == [(2, 2), (3, 2)]
        second.ack(3)
        assert second.lag() == 0
        second.close()


@pytest.mark.redis
@needs_redis
def test_producer_refuses_existing_stream(tmp_path: Path) -> None:
    with demo_failures_redis.temp_stream() as key:
        out = tmp_path / "out"
        env = demo_failures_redis.redis_env(out, key)
        assert demo_failures_redis.publish(out, key, limit=3).returncode == 0
        proc = demo_failures_redis.run_module("vigil.producer", ["--limit", "3"], env)
        assert proc.returncode == 2
        assert f"stream {key} exists; use --reset" in proc.stderr


@pytest.mark.redis
@needs_redis
def test_r1_parity_with_batch(tmp_path: Path) -> None:
    proc, info, paths = demo_failures_redis.parity(tmp_path)
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-2000:]
    assert "[producer] done: published 4430" in proc.stdout
    assert "[worker] final: processed 4430" in proc.stdout
    s = pd.read_csv(paths.scored, dtype={"issues": str}, keep_default_na=False)
    assert len(s) == 4430 and s["session_id"].nunique() == 4430
    assert not paths.dead_letter.exists() or paths.dead_letter.read_text() == ""
    b = score_frame(load_model(config.MODEL_PATH), features.load_raw_csv(config.STREAM_CSV))
    m = s.merge(b, on="session_id", suffixes=("_s", "_b"), validate="one_to_one")
    assert len(m) == 4430
    assert np.abs(m["risk_score_s"] - m["risk_score_b"]).max() <= 1e-12
    for col in ("is_flagged", "status", "issues", "needs_review"):
        assert (m[f"{col}_s"] == m[f"{col}_b"]).all(), col
    assert (info["lag"], info["pending"]) == (0, 0)


@pytest.mark.redis
@needs_redis
@pytest.mark.parametrize(
    "scenario",
    [
        demo_failures_redis.crash_restart,
        demo_failures_redis.dead_consumer,
        demo_failures_redis.poison_entry,
    ],
    ids=["r2_crash_restart", "r3_dead_consumer", "r4_poison"],
)
def test_redis_failure_scenarios(tmp_path: Path, scenario) -> None:
    result = scenario(tmp_path)
    assert result.passed, result.observed


# ------------------------------------------------------------ several workers (task 04c)

COLS = (
    "session_id,account_id,event_ts,risk_score,is_flagged,threshold,status,issues,"
    "needs_review,model_version,scored_at,latency_ms"
)


def _row(sid: str, score: str = "0.1234567890123456", at: str = "2026-01-01T00:00:00.000Z") -> str:
    return f"{sid},acct,2026-09-01T00:00:00Z,{score},0,0.25,ok,,0,1.1.0,{at},12"


def _part(root: Path, worker: str, rows: list[str], dead: list[dict] | None = None) -> None:
    d = root / "workers" / worker
    d.mkdir(parents=True)
    (d / "scored_sessions.csv").write_text("\n".join([COLS, *rows]) + "\n", encoding="utf-8")
    if dead is not None:
        text = "".join(json.dumps(r) + "\n" for r in dead)
        (d / "dead_letter.jsonl").write_text(text, encoding="utf-8")


@pytest.fixture
def stream_csv(tmp_path: Path) -> Path:
    path = tmp_path / "stream.csv"
    path.write_text("session_id,account_id\nc,x\na,x\nb,x\n", encoding="utf-8")
    return path


def test_merge_keeps_identical_duplicate_once_in_stream_order(
    tmp_path: Path, stream_csv: Path, capsys
) -> None:
    out = tmp_path / "out"
    _part(out, "worker-1", [_row("a"), _row("zz")])
    _part(out, "worker-2", [_row("b"), _row("a", at="2026-01-01T00:00:09.000Z"), _row("c")])
    assert merge_outputs.run(out, stream_csv) == 0
    lines = (out / "scored_sessions.csv").read_text(encoding="utf-8").splitlines()
    assert lines[0] == COLS
    assert [ln.split(",")[0] for ln in lines[1:]] == ["c", "a", "b", "zz"]  # zz: not in file
    assert lines[2] == _row("a")  # first seen kept, values not re-formatted
    summary = json.loads((out / "merge_summary.json").read_text(encoding="utf-8"))
    assert summary == {
        "workers": {"worker-1": 2, "worker-2": 3},
        "rows_in": 5,
        "rows_out": 4,
        "duplicates_removed": 1,
        "dead_letters": 0,
    }
    assert "merge: 4 rows from 2 workers (worker-1 2, worker-2 3), 1 duplicates removed" in (
        capsys.readouterr().out
    )
    before = (out / "scored_sessions.csv").read_bytes()
    assert merge_outputs.run(out, stream_csv) == 0  # re-runnable, same output
    assert (out / "scored_sessions.csv").read_bytes() == before


def test_merge_conflicting_duplicate_exits_1_and_writes_nothing(
    tmp_path: Path, stream_csv: Path, capsys
) -> None:
    out = tmp_path / "out"
    _part(out, "worker-1", [_row("a"), _row("b")])
    _part(out, "worker-2", [_row("a", score="0.2234567890123456")])
    assert merge_outputs.run(out, stream_csv) == 1
    assert "a" in capsys.readouterr().err
    for name in ("scored_sessions.csv", "dead_letter.jsonl", "merge_summary.json"):
        assert not (out / name).exists()


def test_merge_tolerates_last_bit_score_difference(tmp_path: Path, stream_csv: Path) -> None:
    # Re-scoring a row in a different batch can change the last bit of its probability.
    out = tmp_path / "out"
    _part(out, "worker-1", [_row("a", score="0.1234567890123456")])
    _part(out, "worker-2", [_row("a", score="0.12345678901234565")])
    assert merge_outputs.run(out, stream_csv) == 0
    lines = (out / "scored_sessions.csv").read_text(encoding="utf-8").splitlines()
    assert lines[1] == _row("a", score="0.1234567890123456")  # first seen, text unchanged


def test_merge_dedupes_dead_letters_by_offset(tmp_path: Path, stream_csv: Path) -> None:
    out = tmp_path / "out"
    _part(out, "worker-1", [_row("a")], dead=[{"offset": 7, "reason": "not_json"}])
    _part(
        out,
        "worker-2",
        [],
        dead=[{"offset": 3, "reason": "not_object"}, {"offset": 7, "reason": "dup"}],
    )
    assert merge_outputs.run(out, stream_csv) == 0
    dead = [json.loads(x) for x in (out / "dead_letter.jsonl").read_text().splitlines()]
    assert [(d["offset"], d["reason"]) for d in dead] == [(3, "not_object"), (7, "not_json")]
    assert json.loads((out / "merge_summary.json").read_text())["dead_letters"] == 2


def test_merge_without_parts_exits_2(tmp_path: Path, stream_csv: Path, capsys) -> None:
    assert merge_outputs.run(tmp_path / "empty", stream_csv) == 2
    assert "no part files" in capsys.readouterr().err


def test_run_stream_local_rejects_several_workers(tmp_path: Path) -> None:
    env = demo_failures_redis.child_env(tmp_path / "out", VIGIL_TRANSPORT="local")
    proc = demo_failures_redis.run_module("vigil.run_stream", ["--workers", "2"], env)
    assert proc.returncode == 2
    assert proc.stderr.strip() == (
        "run_stream: local transport supports one worker (use VIGIL_TRANSPORT=redis for more)"
    )
    assert not (tmp_path / "out").exists()


def test_workers_setting() -> None:
    assert load_settings({}).workers == 1 and load_settings({}).crash_consumer is None
    assert load_settings({"VIGIL_WORKERS": "3"}).workers == 3
    with pytest.raises(ConfigError, match="must be an integer >= 1"):
        load_settings({"VIGIL_WORKERS": "0"})


@pytest.mark.redis
@needs_redis
@pytest.mark.parametrize(
    "scenario",
    [demo_failures_redis.split, demo_failures_redis.worker_dies],
    ids=["r6_split", "r7_worker_dies"],
)
def test_multi_worker_scenarios(tmp_path: Path, scenario) -> None:
    result = scenario(tmp_path)
    assert result.passed, result.observed
