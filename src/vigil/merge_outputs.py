"""Merge per-worker outputs: ``python -m vigil.merge_outputs [--output-dir DIR]``.

Several Redis workers in one consumer group each write their own part under
``DIR/workers/<consumer>/`` (one writer per file). This merges them into
``DIR/scored_sessions.csv``, ``DIR/dead_letter.jsonl`` and ``DIR/merge_summary.json``.

* CSVs are read and written with the ``csv`` module as strings; no value is re-formatted
  (scores keep their exact ``repr`` text).
* One row per ``session_id``, the first seen (worker dirs in sorted name order). A duplicate
  comes only from a batch that was claimed after its worker wrote it and died before acking;
  it must be identical in every column except ``scored_at`` and ``latency_ms``, with one
  allowance: ``risk_score`` may differ by at most ``SCORE_TOLERANCE`` (1e-12). Re-scoring a
  row in a batch of different rows can change the last bit of its probability (about 1 row in
  80, |delta| ~ 2e-16: floating-point summation order in the batched model), and a claimed batch
  is usually re-scored together with other rows. If any pair differs beyond that, the first 5
  differing ids are printed and nothing is written (exit 1). The kept row is the first seen,
  text unchanged.
* Rows are ordered by the position of ``session_id`` in the stream CSV; ids not in it go last,
  in the order seen. Dead letters: one record per ``offset`` (first kept), sorted by offset.
* Every file is written atomically (temp file + ``os.replace``). Same input -> same output.

Exit codes: 0 ok, 1 conflicting duplicates, 2 no part files / unreadable part / bad config.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from vigil.config import ConfigError, display_path, load_settings
from vigil.scoring import SCORED_COLUMNS
from vigil.transport import write_json_atomic

VOLATILE = ("scored_at", "latency_ms")  # may differ between two scorings of one session
SCORE_TOLERANCE = 1e-12  # same bound as the stream-vs-batch parity checks
SUMMARY_NAME = "merge_summary.json"


class MergeError(RuntimeError):
    def __init__(self, message: str, code: int) -> None:
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class MergeResult:
    summary: dict[str, Any]
    line: str


def _complete_text(path: Path) -> str:
    """The file's text without a trailing line cut short by a crash."""
    text = path.read_text(encoding="utf-8")
    if text and not text.endswith("\n"):
        text = text[: text.rfind("\n") + 1]
    return text


def _read_part(path: Path) -> list[list[str]]:
    rows = list(csv.reader(io.StringIO(_complete_text(path), newline="")))
    if not rows:
        return []
    if tuple(rows[0]) != SCORED_COLUMNS:
        raise MergeError(f"{display_path(path)}: unexpected header {rows[0][:4]}...", 2)
    width = len(SCORED_COLUMNS)
    bad = [i + 2 for i, r in enumerate(rows[1:]) if len(r) != width]
    if bad:
        raise MergeError(f"{display_path(path)}: rows with a wrong column count, line {bad[0]}", 2)
    return rows[1:]


def _same_score(a: str, b: str) -> bool:
    if a == b:
        return True
    try:
        return abs(float(a) - float(b)) <= SCORE_TOLERANCE
    except ValueError:
        return False


def _stream_order(stream_csv: Path) -> dict[str, int]:
    order: dict[str, int] = {}
    with stream_csv.open(encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            order.setdefault(row["session_id"], len(order))
    return order


def _write_text_atomic(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as fh:
        fh.write(text)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def merge_outputs(output_dir: Path, stream_csv: Path) -> MergeResult:
    """Merge ``output_dir/workers/*`` into ``output_dir``; raises ``MergeError``."""
    workers_dir = output_dir / "workers"
    dirs = sorted((d for d in workers_dir.glob("*") if d.is_dir()), key=lambda d: d.name)
    scored_parts = [(d.name, d / "scored_sessions.csv") for d in dirs]
    dead_parts = [d / "dead_letter.jsonl" for d in dirs]
    if not any(p.exists() for _, p in scored_parts) and not any(p.exists() for p in dead_parts):
        raise MergeError(
            f"no part files in {display_path(workers_dir)} "
            "(expected workers/*/scored_sessions.csv or dead_letter.jsonl)",
            2,
        )

    score_i = SCORED_COLUMNS.index("risk_score")
    cmp_idx = [i for i, c in enumerate(SCORED_COLUMNS) if c not in VOLATILE and c != "risk_score"]
    kept: dict[str, list[str]] = {}
    per_worker: dict[str, int] = {}
    rows_in = 0
    conflicts: list[str] = []
    for name, path in scored_parts:
        rows = _read_part(path) if path.exists() else []
        per_worker[name] = len(rows)
        rows_in += len(rows)
        for row in rows:
            first = kept.get(row[0])
            if first is None:
                kept[row[0]] = row
            elif [first[i] for i in cmp_idx] != [row[i] for i in cmp_idx] or not _same_score(
                first[score_i], row[score_i]
            ):
                if row[0] not in conflicts:
                    conflicts.append(row[0])
    if conflicts:
        raise MergeError(
            f"{len(conflicts)} session_id(s) scored differently by two workers, e.g. "
            f"{', '.join(conflicts[:5])}; nothing written",
            1,
        )

    order = _stream_order(stream_csv)
    seen_rank = {sid: i for i, sid in enumerate(kept)}
    n = len(order)
    merged = sorted(kept.values(), key=lambda r: order.get(r[0], n + seen_rank[r[0]]))

    dead: dict[int, str] = {}
    for path in dead_parts:
        if not path.exists():
            continue
        for line in _complete_text(path).splitlines():
            try:
                offset = int(json.loads(line)["offset"])
            except (ValueError, KeyError, TypeError):
                continue
            dead.setdefault(offset, line)

    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(SCORED_COLUMNS)
    writer.writerows(merged)
    summary = {
        "workers": per_worker,
        "rows_in": rows_in,
        "rows_out": len(merged),
        "duplicates_removed": rows_in - len(merged),
        "dead_letters": len(dead),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    scored_out = output_dir / "scored_sessions.csv"
    _write_text_atomic(scored_out, buf.getvalue())
    _write_text_atomic(
        output_dir / "dead_letter.jsonl", "".join(dead[o] + "\n" for o in sorted(dead))
    )
    write_json_atomic(output_dir / SUMMARY_NAME, summary)

    split = ", ".join(f"{k} {v}" for k, v in per_worker.items())
    workers = "worker" if len(per_worker) == 1 else "workers"
    line = (
        f"merge: {len(merged)} rows from {len(per_worker)} {workers} ({split}), "
        f"{summary['duplicates_removed']} duplicates removed, {len(dead)} dead letters "
        f"-> {display_path(scored_out)}"
    )
    return MergeResult(summary, line)


def run(output_dir: Path, stream_csv: Path) -> int:
    """Merge and print the result line (or the error on stderr); return the exit code."""
    try:
        result = merge_outputs(output_dir, stream_csv)
    except MergeError as exc:
        print(f"merge: {exc}", file=sys.stderr, flush=True)
        return exc.code
    print(result.line, flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m vigil.merge_outputs", description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=None, help="default: VIGIL_OUTPUT_DIR (outputs)"
    )
    args = parser.parse_args(argv)
    try:
        settings = load_settings()
    except ConfigError as exc:
        print(f"merge: {exc}", file=sys.stderr)
        return 2
    output_dir = args.output_dir.resolve() if args.output_dir else settings.output_dir
    return run(output_dir, settings.stream_csv)


if __name__ == "__main__":
    sys.exit(main())
