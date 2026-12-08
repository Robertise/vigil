"""End-to-end stream tests (real subprocesses, temp output dirs) and entry-point errors."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from vigil import config, demo_failures, features, producer, worker
from vigil.config import ConfigError, OutputPaths, load_settings
from vigil.scoring import load_model, score_frame


@pytest.fixture
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """In-process entry points write to a temp dir; hooks from the caller's shell are cleared."""
    for var in ("VIGIL_CRASH_AFTER", "VIGIL_WORKER_DELAY_MS", "VIGIL_RATE", "VIGIL_TRANSPORT"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("VIGIL_OUTPUT_DIR", str(tmp_path / "out"))
    return tmp_path / "out"


def test_end_to_end_parity_with_batch(tmp_path: Path) -> None:
    out = tmp_path / "e2e"
    proc = demo_failures.run_module("vigil.run_stream", [], demo_failures.child_env(out))
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-2000:]
    assert "[producer] done: published 4430" in proc.stdout
    assert "[worker] final: processed 4430" in proc.stdout

    paths = OutputPaths(out)
    s = pd.read_csv(paths.scored, dtype={"issues": str}, keep_default_na=False)
    assert len(s) == 4430 and s["session_id"].is_unique
    assert not paths.dead_letter.exists() or paths.dead_letter.read_text() == ""

    b = score_frame(load_model(config.MODEL_PATH), features.load_raw_csv(config.STREAM_CSV))
    m = s.merge(b, on="session_id", suffixes=("_s", "_b"), validate="one_to_one")
    assert len(m) == 4430
    assert np.abs(m["risk_score_s"] - m["risk_score_b"]).max() <= 1e-12
    for col in ("is_flagged", "status", "issues", "needs_review"):
        assert (m[f"{col}_s"] == m[f"{col}_b"]).all(), col
    assert (s["latency_ms"] >= 0).all()


def test_bad_messages_are_dead_lettered(tmp_path: Path) -> None:
    result = demo_failures.bad_messages(tmp_path)
    assert result.passed, result.observed


def test_crash_and_resume(tmp_path: Path) -> None:
    result = demo_failures.crash_resume(tmp_path)
    assert result.passed, result.observed


def test_torn_dead_letter_tail_is_repaired_on_restart(tmp_path: Path) -> None:
    out = tmp_path / "torn"
    paths = OutputPaths(out)
    demo_failures.publish_file_rows(out, demo_failures.LIMIT, demo_failures.INJECTED)
    first_bad = min(i for i, _ in demo_failures.INJECTED)  # offset of the first bad value
    crash_env = demo_failures.child_env(out, VIGIL_CRASH_AFTER=str(first_bad + 1))
    first = demo_failures.run_module("vigil.worker", ["--reset"], crash_env)
    assert first.returncode == 137, first.stdout[-2000:] + first.stderr[-2000:]
    assert len(demo_failures.read_jsonl(paths.dead_letter)) == 1

    with paths.dead_letter.open("a", encoding="utf-8", newline="") as fh:
        fh.write('{"offset": 99999, "reas')  # a kill in the middle of an append
    second = demo_failures.run_module("vigil.worker", [], demo_failures.child_env(out))
    assert second.returncode == 0, second.stdout[-2000:] + second.stderr[-2000:]

    lines = paths.dead_letter.read_text(encoding="utf-8").splitlines()
    records = [json.loads(line) for line in lines]  # every line parses
    assert sorted(r["reason"] for r in records) == ["missing_session_id", "not_json", "not_object"]
    ids = [r["session_id"] for r in demo_failures.read_scored(paths)]
    assert len(ids) == len(set(ids)) == demo_failures.LIMIT


@pytest.mark.parametrize("corrupt", [False, True], ids=["missing", "corrupt"])
def test_worker_bad_model_exits_2_without_output(
    env: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys, corrupt: bool
) -> None:
    model_path = tmp_path / "m" / "model.joblib"
    if corrupt:
        model_path.parent.mkdir()
        data = bytearray(config.MODEL_PATH.read_bytes())
        data[100] ^= 0x01
        model_path.write_bytes(bytes(data))
        (model_path.parent / "model_meta.json").write_bytes(
            (config.MODEL_PATH.parent / "model_meta.json").read_bytes()
        )
    monkeypatch.setenv("VIGIL_MODEL_PATH", str(model_path))
    assert worker.main(["--reset"]) == 2
    err = capsys.readouterr().err
    assert ("checksum mismatch" if corrupt else "model file not found") in err
    assert not env.exists()  # nothing created or touched


def test_invalid_config_exits_2(env: Path, monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    monkeypatch.setenv("VIGIL_RATE", "abc")
    assert worker.main([]) == 2
    assert producer.main([]) == 2
    err = capsys.readouterr().err.strip().splitlines()
    assert err == ["worker: VIGIL_RATE='abc' is not a number"] + [
        "producer: VIGIL_RATE='abc' is not a number"
    ]
    assert not env.exists()


def test_run_stream_invalid_config_subprocess(tmp_path: Path) -> None:
    env = demo_failures.child_env(tmp_path / "out", VIGIL_RATE="abc")
    proc = subprocess.run(
        [sys.executable, "-m", "vigil.run_stream"], env=env, capture_output=True, text=True
    )
    assert proc.returncode == 2
    assert proc.stderr.strip().splitlines() == ["run_stream: VIGIL_RATE='abc' is not a number"]
    assert proc.stdout == ""


@pytest.mark.parametrize(
    ("var", "value", "message"),
    [
        ("VIGIL_TRANSPORT", "kafka", "unsupported transport"),
        ("VIGIL_RATE", "-1", "must be a finite number >= 0"),
        ("VIGIL_RATE", "inf", "must be a finite number"),
        ("VIGIL_BATCH_SIZE", "0", "must be an integer >= 1"),
        ("VIGIL_BATCH_SIZE", "2.5", "is not an integer"),
        ("VIGIL_BATCH_WAIT_MS", "x", "is not a number"),
        ("VIGIL_WORKER_DELAY_MS", "-5", "must be a finite number >= 0"),
        ("VIGIL_CRASH_AFTER", "0", "must be an integer >= 1"),
    ],
)
def test_settings_validation(var: str, value: str, message: str) -> None:
    with pytest.raises(ConfigError, match=message):
        load_settings({var: value})


def test_settings_defaults() -> None:
    s = load_settings({})
    assert (s.transport, s.rate, s.batch_size, s.batch_wait_ms) == ("local", 500.0, 64, 200.0)
    assert (s.worker_delay_ms, s.crash_after) == (0.0, None)
    assert s.model_path == config.PROJECT_ROOT / "models" / "model.joblib"
    assert s.output_dir == config.PROJECT_ROOT / "outputs"
    assert load_settings({"VIGIL_OUTPUT_DIR": "x/y"}).output_dir == config.PROJECT_ROOT / "x" / "y"


def test_producer_refuses_existing_log(env: Path, capsys) -> None:
    log = OutputPaths(env).log
    log.parent.mkdir(parents=True)
    log.write_text('{"offset": 0}\n', encoding="utf-8")
    assert producer.main(["--limit", "1"]) == 2
    assert "log exists; use --reset" in capsys.readouterr().err
    assert log.read_text(encoding="utf-8") == '{"offset": 0}\n'


def test_producer_dead_letters_unserialisable_rows(tmp_path: Path) -> None:
    from vigil.transport import get_transport

    transport = get_transport("local", tmp_path, "producer")
    rows = [{"session_id": "a"}, {"session_id": "b", "bad": object()}, {"session_id": "c"}]
    dead_path = tmp_path / "producer_dead_letter.jsonl"
    assert producer.publish_rows(transport, rows, 0, dead_path) == (2, 1)
    transport.close()
    dead = demo_failures.read_jsonl(dead_path)
    assert [(d["row_index"], d["session_id"]) for d in dead] == [(1, "b")]
    assert "TypeError" in dead[0]["reason"]
