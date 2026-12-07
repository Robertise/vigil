"""Failure scenarios, each in its own temp output dir: ``python -m vigil.demo_failures``.

1. bad messages   three malformed values among 1000 good rows -> dead-lettered, rest scored
2. bad model      missing artifact / one flipped byte -> exit 2 before any output exists
3. slow consumer  5 ms per message in the worker -> lag builds up, then drains to 0
4. crash + resume os._exit(137) after writing, before acking -> restart loses nothing and
                  duplicates nothing

Prints one row per scenario (``scenario | expected | observed | PASS/FAIL``); exit 1 if any
fails. The tests in ``tests/test_stream.py`` run the same functions.
"""

from __future__ import annotations

import csv
import json
import os
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from vigil.config import OutputPaths, load_settings

LIMIT = 1000
INJECTED: tuple[tuple[int, str], ...] = (  # (insert before row i, value)
    (100, "not json {"),
    (500, "[1, 2]"),
    (900, '{"account_id": "x"}'),
)
TIMEOUT_S = 300


@dataclass(frozen=True)
class Result:
    scenario: str
    expected: str
    observed: str
    passed: bool


def child_env(out_dir: Path, **overrides: str) -> dict[str, str]:
    """This environment, minus the test hooks, writing to ``out_dir`` at VIGIL_RATE=0."""
    hooks = ("VIGIL_CRASH_AFTER", "VIGIL_WORKER_DELAY_MS")
    env = {k: v for k, v in os.environ.items() if k not in hooks}
    env.update(VIGIL_OUTPUT_DIR=str(out_dir), VIGIL_RATE="0", PYTHONUNBUFFERED="1")
    env.update(overrides)
    return env


def run_module(module: str, args: list[str], env: dict[str, str]) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", module, *args],
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=TIMEOUT_S,
    )


def publish_file_rows(out_dir: Path, limit: int, injected: tuple[tuple[int, str], ...] = ()) -> int:
    """Publish the first ``limit`` stream rows through the transport API (plus raw values)."""
    from vigil.features import load_raw_csv
    from vigil.producer import publish_rows, reset_stream
    from vigil.transport import get_transport

    settings = load_settings()
    paths = OutputPaths(out_dir)
    reset_stream(paths)
    rows: list[object] = list(load_raw_csv(settings.stream_csv).head(limit).to_dict("records"))
    for i, value in sorted(injected, reverse=True):
        rows.insert(i, value)
    transport = get_transport("local", out_dir, "producer")
    try:
        published, _ = publish_rows(transport, rows, 0, paths.producer_dead_letter)
    finally:
        transport.close()
    return published


def read_scored(paths: OutputPaths) -> list[dict[str, str]]:
    if not paths.scored.exists():
        return []
    with paths.scored.open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def _reason(stderr: str) -> str:
    """The worker's error line without its prefix and the (temp) path after the reason."""
    lines = [ln for ln in stderr.strip().splitlines() if ln.strip()]
    line = lines[-1] if lines else ""
    return line.removeprefix("worker: cannot load model: ").split(":")[0]


# ------------------------------------------------------------------------------ scenarios


def bad_messages(tmp: Path) -> Result:
    out = tmp / "bad_messages"
    paths = OutputPaths(out)
    publish_file_rows(out, LIMIT, INJECTED)
    proc = run_module("vigil.worker", ["--reset"], child_env(out))
    reasons = sorted(rec["reason"] for rec in read_jsonl(paths.dead_letter))
    scored = read_scored(paths)
    ids = {r["session_id"] for r in scored}
    want = ["missing_session_id", "not_json", "not_object"]
    passed = proc.returncode == 0 and reasons == want and len(scored) == len(ids) == LIMIT
    return Result(
        "1 bad messages",
        f"3 dead letters {want}; {LIMIT} rows scored; exit 0",
        f"{len(reasons)} dead letters {reasons}; {len(scored)} rows ({len(ids)} unique); "
        f"exit {proc.returncode}",
        passed,
    )


def bad_model(tmp: Path) -> Result:
    settings = load_settings()
    missing_out = tmp / "bad_model_missing"
    proc_a = run_module(
        "vigil.worker",
        ["--reset"],
        child_env(missing_out, VIGIL_MODEL_PATH=str(tmp / "no_such_dir" / "model.joblib")),
    )
    corrupt_dir = tmp / "corrupt_model"
    corrupt_dir.mkdir(parents=True, exist_ok=True)
    corrupt = corrupt_dir / "model.joblib"
    data = bytearray(settings.model_path.read_bytes())
    data[len(data) // 2] ^= 0xFF
    corrupt.write_bytes(bytes(data))
    shutil.copyfile(settings.meta_path, corrupt_dir / "model_meta.json")
    corrupt_out = tmp / "bad_model_corrupt"
    proc_b = run_module(
        "vigil.worker", ["--reset"], child_env(corrupt_out, VIGIL_MODEL_PATH=str(corrupt))
    )
    msg_a, msg_b = _reason(proc_a.stderr), _reason(proc_b.stderr)
    no_output = (
        not OutputPaths(missing_out).scored.exists()
        and not OutputPaths(corrupt_out).scored.exists()
    )
    passed = (
        proc_a.returncode == 2
        and proc_b.returncode == 2
        and "model file not found" in msg_a
        and "checksum mismatch" in msg_b
        and no_output
    )
    return Result(
        "2 bad model",
        "(a) missing file, (b) 1 byte flipped: exit 2, clear message, no scored_sessions.csv",
        f"(a) exit {proc_a.returncode} '{msg_a}'; (b) exit {proc_b.returncode} '{msg_b}'; "
        f"scored_sessions.csv created: {'no' if no_output else 'YES'}",
        passed,
    )


def slow_consumer(tmp: Path) -> Result:
    out = tmp / "slow_consumer"
    paths = OutputPaths(out)
    limit = 500
    proc = run_module(
        "vigil.run_stream",
        ["--limit", str(limit)],
        child_env(out, VIGIL_WORKER_DELAY_MS="5"),
    )
    metrics = read_jsonl(paths.worker_metrics)
    max_lag = max((max(m["lag"], m.get("lag_max", 0)) for m in metrics), default=-1)
    final_lag = metrics[-1]["lag"] if metrics else -1
    scored = read_scored(paths)
    passed = proc.returncode == 0 and max_lag > 100 and final_lag == 0 and len(scored) == limit
    return Result(
        "3 slow consumer",
        f"max lag > 100, final lag 0, {limit} rows scored",
        f"max lag {max_lag}, final lag {final_lag}, {len(scored)} rows scored; "
        f"exit {proc.returncode}",
        passed,
    )


def crash_resume(tmp: Path) -> Result:
    out = tmp / "crash_resume"
    paths = OutputPaths(out)
    publish_file_rows(out, LIMIT)
    first = run_module("vigil.worker", ["--reset"], child_env(out, VIGIL_CRASH_AFTER="400"))
    rows_at_crash = len(read_scored(paths))
    second = run_module("vigil.worker", [], child_env(out))
    scored = read_scored(paths)
    ids = [r["session_id"] for r in scored]
    dup_rows = len(ids) - len(set(ids))
    metrics = read_jsonl(paths.worker_metrics)
    skipped = metrics[-1]["duplicates_skipped"] if metrics else -1
    passed = (
        first.returncode == 137
        and second.returncode == 0
        and len(set(ids)) == LIMIT
        and dup_rows == 0
        and skipped >= 1
    )
    return Result(
        "4 crash + resume",
        f"exit 137, restart exit 0; {LIMIT} unique ids, 0 duplicated rows, duplicates_skipped >= 1",
        f"exit {first.returncode} ({rows_at_crash} rows written), restart exit "
        f"{second.returncode}; {len(set(ids))} unique ids, {dup_rows} duplicated rows, "
        f"duplicates_skipped {skipped}",
        passed,
    )


SCENARIOS: tuple[Callable[[Path], Result], ...] = (
    bad_messages,
    bad_model,
    slow_consumer,
    crash_resume,
)


def main(argv: list[str] | None = None) -> int:
    results: list[Result] = []
    with tempfile.TemporaryDirectory(prefix="vigil-demo-", ignore_cleanup_errors=True) as tmp:
        for scenario in SCENARIOS:
            print(f"running {scenario.__name__} ...", flush=True)
            results.append(scenario(Path(tmp)))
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
