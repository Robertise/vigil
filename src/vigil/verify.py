"""Check a run's scored output: ``python -m vigil.verify`` (or ``make verify``).

Reads ``$VIGIL_OUTPUT_DIR/scored_sessions.csv`` (``outputs/`` after ``make stream``;
``VIGIL_OUTPUT_DIR=outputs/redis`` after ``make stream-redis``) and ``dead_letter.jsonl``, the
stream CSV and the model; writes nothing. Six checks, one ``PASS``/``FAIL`` line each:

1. columns       header equals ``SCORED_COLUMNS``
2. complete      every stream ``session_id`` was scored
3. unique        no ``session_id`` scored twice
4. no_extra      no scored ``session_id`` outside the stream file
5. dead_letters  scored rows + dead-lettered rows with a stream ``session_id`` = stream rows
6. parity        the scored rows equal ``score_frame`` on the whole stream file in one call:
                 max |delta risk_score| <= 1e-12 and identical is_flagged, status, issues,
                 needs_review, threshold, model_version (``scored_at``, ``latency_ms`` not compared)

Then a summary line and the degraded rows. Exit 0 if all pass, 1 if any fails, 2 if the scored
file is missing, the model cannot be loaded or the configuration is invalid.
"""

from __future__ import annotations

import csv
import json
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from vigil.config import ConfigError, display_path, load_settings
from vigil.features import load_raw_csv
from vigil.scoring import SCORED_COLUMNS, LoadedModel, ModelLoadError, load_model, score_frame

PARITY_TOLERANCE = 1e-12
EXACT_COLUMNS: tuple[str, ...] = (
    "is_flagged",
    "status",
    "issues",
    "needs_review",
    "threshold",
    "model_version",
)
FIRST_N = 5


class MissingOutput(FileNotFoundError):
    """The scored file does not exist."""


@dataclass(frozen=True)
class Check:
    name: str
    passed: bool
    detail: str

    def line(self) -> str:
        return f"{'PASS' if self.passed else 'FAIL'} {self.name}: {self.detail}"


@dataclass
class Report:
    checks: list[Check] = field(default_factory=list)
    summary: str = ""
    degraded: list[dict[str, str]] = field(default_factory=list)

    @property
    def passed(self) -> int:
        return sum(c.passed for c in self.checks)

    @property
    def ok(self) -> bool:
        return self.passed == len(self.checks)

    def lines(self) -> list[str]:
        out = [c.line() for c in self.checks]
        out.append(self.summary)
        out += degraded_table(self.degraded)
        verdict = "PASS" if self.ok else "FAIL"
        out.append(f"verify: {verdict} ({self.passed}/{len(self.checks)} checks)")
        return out


def _first(ids: list[str]) -> str:
    return "" if not ids else f" (first: {', '.join(ids[:FIRST_N])})"


def _same_cell(column: str, scored: str, batch: str) -> bool:
    if column == "threshold":
        try:
            return float(scored) == float(batch)
        except ValueError:
            return False
    return scored == batch


def _batch_cell(column: str, value: Any) -> str:
    if column in ("is_flagged", "needs_review"):
        return str(int(value))
    if column == "threshold":
        return repr(float(value))
    return str(value)


def read_scored_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    if not path.exists():
        raise MissingOutput(path)
    with path.open(encoding="utf-8", newline="") as fh:
        reader = csv.reader(fh)
        header = next(reader, [])
        rows = [dict(zip(header, r, strict=False)) for r in reader]
    return header, rows


def dead_letter_ids(path: Path) -> tuple[int, list[str | None]]:
    """(lines in the file, the session_id carried by each record's value, or None)."""
    if not path.exists():
        return 0, []
    lines = [ln for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    ids: list[str | None] = []
    for ln in lines:
        sid = None
        try:
            value = json.loads(json.loads(ln).get("value", ""))
            if isinstance(value, dict) and isinstance(value.get("session_id"), str):
                sid = value["session_id"]
        except (ValueError, TypeError, AttributeError):
            pass
        ids.append(sid)
    return len(lines), ids


def degraded_table(rows: list[dict[str, str]]) -> list[str]:
    if not rows:
        return []
    cols = ("session_id", "risk_score", "is_flagged", "needs_review", "issues")
    widths = {c: max(len(c), *(len(r.get(c, "")) for r in rows)) for c in cols}
    out = ["  ".join(c.ljust(widths[c]) for c in cols).rstrip()]
    out += ["  ".join(r.get(c, "").ljust(widths[c]) for c in cols).rstrip() for r in rows]
    return out


def verify(stream_csv: Path, output_dir: Path, model: LoadedModel) -> Report:
    """Run the six checks on ``output_dir``; raises ``MissingOutput`` if nothing was scored."""
    header, rows = read_scored_csv(output_dir / "scored_sessions.csv")
    raw = load_raw_csv(stream_csv)
    stream_ids = list(raw["session_id"])
    stream_set = set(stream_ids)
    report = Report()

    report.checks.append(
        Check(
            "columns",
            tuple(header) == SCORED_COLUMNS,
            f"{len(header)} columns"
            + ("" if tuple(header) == SCORED_COLUMNS else f", expected {list(SCORED_COLUMNS)}"),
        )
    )

    scored_ids = [r.get("session_id", "") for r in rows]
    scored_set = set(scored_ids)
    missing = [s for s in stream_ids if s not in scored_set]
    report.checks.append(
        Check(
            "complete",
            not missing,
            f"{len(stream_set) - len(set(missing))} of {len(stream_set)} stream sessions scored, "
            f"{len(missing)} missing{_first(missing)}",
        )
    )

    seen: set[str] = set()
    dups: list[str] = []
    for sid in scored_ids:
        if sid in seen and sid not in dups:
            dups.append(sid)
        seen.add(sid)
    n_dup_rows = len(scored_ids) - len(scored_set)
    report.checks.append(
        Check(
            "unique",
            n_dup_rows == 0,
            f"{len(scored_ids)} rows, {len(scored_set)} distinct ids, "
            f"{n_dup_rows} duplicate rows{_first(dups)}",
        )
    )

    extra = [s for s in dict.fromkeys(scored_ids) if s not in stream_set]
    report.checks.append(
        Check(
            "no_extra", not extra, f"{len(extra)} scored ids not in the stream file{_first(extra)}"
        )
    )

    n_dead, dead_ids = dead_letter_ids(output_dir / "dead_letter.jsonl")
    dead_stream = [s for s in dead_ids if s is not None and s in stream_set]
    n_scored_stream = len(scored_set & stream_set)
    accounted = n_scored_stream + len(dead_stream)
    report.checks.append(
        Check(
            "dead_letters",
            accounted == len(stream_ids),
            f"{n_dead} dead letters ({len(dead_stream)} with a stream session_id); "
            f"{n_scored_stream} scored + {len(dead_stream)} dead-lettered = {accounted} "
            f"of {len(stream_ids)} stream rows",
        )
    )

    batch = score_frame(model, raw).set_index("session_id", drop=False)
    max_diff = 0.0
    mismatches: list[str] = []
    compared = 0
    for r in rows:
        sid = r.get("session_id", "")
        if sid not in batch.index:
            continue
        b = batch.loc[sid]
        if isinstance(b, type(batch)):  # duplicate id in the stream file: take the first
            b = b.iloc[0]
        compared += 1
        try:
            diff = abs(float(r.get("risk_score", "nan")) - float(b["risk_score"]))
        except ValueError:
            diff = math.inf
        if math.isnan(diff):
            diff = math.inf
        max_diff = max(max_diff, diff)
        bad = diff > PARITY_TOLERANCE or not all(
            _same_cell(c, r.get(c, ""), _batch_cell(c, b[c])) for c in EXACT_COLUMNS
        )
        if bad and sid not in mismatches:
            mismatches.append(sid)
    report.checks.append(
        Check(
            "parity",
            compared > 0 and not mismatches,
            f"max |diff| {max_diff:.3g}, {compared} rows compared"
            + (f", {len(mismatches)} rows differ{_first(mismatches)}" if mismatches else ""),
        )
    )

    unique_rows = list({r.get("session_id", ""): r for r in reversed(rows)}.values())[::-1]
    n = len(unique_rows)
    flagged = sum(r.get("is_flagged") == "1" for r in unique_rows)
    review = sum(r.get("needs_review") == "1" for r in unique_rows)
    degraded = [r for r in unique_rows if r.get("status") == "degraded"]
    rate = flagged / n if n else 0.0
    report.summary = (
        f"summary: {n} rows, {flagged} flagged (rate {rate:.4f}), {len(degraded)} degraded, "
        f"{review} needs_review"
    )
    report.degraded = degraded
    return report


def main(argv: list[str] | None = None) -> int:
    try:
        settings = load_settings()
    except ConfigError as exc:
        print(f"verify: {exc}", file=sys.stderr)
        return 2
    try:
        model = load_model(settings.model_path)
    except ModelLoadError as exc:
        print(f"verify: cannot load model: {exc}", file=sys.stderr)
        return 2
    try:
        report = verify(settings.stream_csv, settings.output_dir, model)
    except MissingOutput as exc:
        print(
            f"verify: {display_path(Path(str(exc)))} not found; run make stream first",
            file=sys.stderr,
        )
        return 2
    print(
        f"verify: {display_path(settings.output_dir)} against {display_path(settings.stream_csv)}"
    )
    for line in report.lines():
        print(line)
    return 0 if report.ok else 1


if __name__ == "__main__":
    sys.exit(main())
