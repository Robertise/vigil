# Vigil — Streaming Session Risk Scorer

Vigil trains a model that flags suspicious sessions and scores a replayed stream of sessions in real time.

## How to run

**Prerequisites:** a POSIX shell (Linux, macOS, or WSL / Git Bash on Windows), `make`, `curl`,
and an internet connection. Nothing else needs to be installed beforehand.

**Runtime:** Python 3.11, managed by [uv](https://docs.astral.sh/uv/). `make setup` installs uv
if it is missing and uv downloads Python 3.11 itself if needed. Dependencies are pinned in
`uv.lock` (`requirements.txt` is a pinned export for pip-only setups).

From a fresh checkout:

```sh
make setup        # install uv if needed, create .venv with Python 3.11 from uv.lock
make check-data   # verify data/raw/*.csv against data/raw/SHA256SUMS
make test         # run the test suite
```

Run `make` with no arguments to list every target.

**pip-only fallback** (if you cannot use uv; needs Python 3.11 installed):

```sh
python3.11 -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
pip install --no-deps -e .
```

Configuration (environment variables; relative paths resolve against the repo root):

| Variable | Default | Purpose |
|---|---|---|
| `VIGIL_DATA_DIR` | `data/raw` | Directory holding `sessions_train.csv` and `stream_sessions.csv` |

## The model

### Feature engineering

All features come from one function, `vigil.features.featurize_record`. It works on one
record at a time and learns nothing from the data, so training and the stream run exactly the
same code. Imputation, scaling and one-hot encoding are learned later, inside each CV fold.
A bad value becomes NaN plus an issue code (e.g. `bad_json:sensor_payload`). It never raises.

- **`sensor_payload`** (JSON): which of the 8 known sensors reported (`has_*`, `n_sensors`), plus
  variance, sample-count and |mean| aggregates across sensors and a motion-only variance.
- **`event_ts`**: cyclic UTC hour and day of week (sin/cos) and a weekend flag. The absolute
  date is left out on purpose: in production the model scores sessions that occur after the
  training window, so it must not learn calendar position.
- **`granted_permissions`**: one 0/1 flag per known permission, a total count, an unknown count,
  "any location" and a count of sensitive permissions (sms, contacts, accounts, phone.state).
- **`client_ua`**: three inconsistent formats are normalised with anchored regexes into format,
  major/minor/patch and a major-version category. Its OS/build is only checked against the columns.
- **`handshake_ms`, `session_duration_s`, `scan_duration_ms`, `step_ratio`**: validated, kept raw
  and log-transformed (heavy right tails). Task 03 decides which version the model uses.
- **Other numeric columns**: validated against plausible ranges (ratios in [0, 1], counts ≥ 0).
  Missing `sensor_consistency` / `battery_level` is expected and left as NaN.
- **`hour_of_day`**: cyclic sin/cos. It does not match the UTC hour of `event_ts`, so it is
  encoded on its own.
- **`connection_type`, `os_family`, `app_build_channel`**: lowercased strings. Unknown values
  become `other`.
- **`session_id`, `account_id`, `noise_a/b/c`**: not used as features (`schema.DROPPED_COLUMNS`
  gives the reasons). `account_id` is the grouping key for CV.

## The pipeline

## Assumptions

## Repository layout
