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

## The pipeline

## Assumptions

## Repository layout
