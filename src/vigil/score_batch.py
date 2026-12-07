"""Score the whole stream file in one ``score_frame`` call (the parity reference).

``python -m vigil.score_batch`` -> ``$VIGIL_OUTPUT_DIR/batch_scores.csv`` (``latency_ms`` empty).
"""

from __future__ import annotations

import os
import sys

from vigil.config import ConfigError, display_path, load_settings
from vigil.features import load_raw_csv
from vigil.scoring import ModelLoadError, load_model, score_frame, write_scored_rows


def main(argv: list[str] | None = None) -> int:
    try:
        settings = load_settings()
        model = load_model(settings.model_path)
    except (ConfigError, ModelLoadError) as exc:
        print(f"score_batch: {exc}", file=sys.stderr)
        return 2

    raw = load_raw_csv(settings.stream_csv)
    scored = score_frame(model, raw)

    out = settings.paths.batch_scores
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as fh:
        write_scored_rows(fh, scored, header=True)
    os.replace(tmp, out)

    n = len(scored)
    flagged = int(scored["is_flagged"].sum())
    review = int(scored["needs_review"].sum())
    degraded = int((scored["status"] == "degraded").sum())
    print(
        f"score_batch: rows {n}, ok {n - degraded}, degraded {degraded}, flagged {flagged}, "
        f"flag rate {flagged / n if n else 0.0:.4f}, needs_review {review}"
    )
    print(f"score_batch: wrote {display_path(out)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
