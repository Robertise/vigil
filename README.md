<div align="center">

# Vigil

**A streaming risk scorer for location-check sessions.**<br>
**It scores every session as it arrives, keeps going on bad input, and loses nothing when a worker dies.**

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9-F7931E?logo=scikitlearn&logoColor=white)
![uv](https://img.shields.io/badge/env-uv-DE5FE9?logo=uv&logoColor=white)
![Redis](https://img.shields.io/badge/Redis_Streams-optional-DC382D?logo=redis&logoColor=white)
![pytest](https://img.shields.io/badge/tests-pytest-0A9EDC?logo=pytest&logoColor=white)
[![CI](https://github.com/Robertise/vigil/actions/workflows/ci.yml/badge.svg)](https://github.com/Robertise/vigil/actions/workflows/ci.yml)

<br>

<img src="docs/assets/hero.svg" width="900" alt="Sessions flow from the CSV through the producer and the transport to the scoring worker, which writes one scored row per session">

<br><br>

<table>
<tr>
<td align="center" width="25%"><h2>0.91</h2>PR-AUC<br><sub>out-of-fold, on unseen accounts</sub></td>
<td align="center" width="25%"><h2>85.5%</h2>recall at 0.6% FPR<br><sub>29 held-out accounts</sub></td>
<td align="center" width="25%"><h2>4,430 / 4,430</h2>sessions scored<br><sub>8 malformed, 0 lost, 0 duplicated</sub></td>
<td align="center" width="25%"><h2>2</h2>transports<br><sub>local file log · Redis Streams</sub></td>
</tr>
</table>

[How to run](#how-to-run) · [The model](#the-model) · [The pipeline](#the-pipeline)

</div>

<br>

---

<br>

## How to run

You need a shell, `make`, `curl` and internet. I built and tested Vigil with **Python 3.11**. `make setup` installs [uv](https://docs.astral.sh/uv/) if it is missing, and uv fetches Python 3.11 and the packages pinned in `uv.lock`. Docker is only needed for the optional Redis path. On Windows, use WSL ([steps below](#on-windows)) or Git Bash.

On a minimal Debian or Ubuntu image (a fresh container, for example), install the tools first (prefix with `sudo` if you are not root):

```sh
apt-get update && apt-get install -y make curl git ca-certificates
```

```sh
git clone https://github.com/Robertise/vigil.git && cd vigil
make setup     # uv + Python 3.11 + pinned packages (about a minute)
make stream    # producer → local log → worker over the whole stream file (about 10 s)
make verify    # every session scored once, scores equal a one-shot batch run (a few seconds)
```

What you should see (progress numbers vary a little between runs):

```text
[worker] ready: model 1.1.0 (threshold 0.2527), batch 64, wait 200 ms, output outputs
[producer] start: 4430 rows from data/raw/stream_sessions.csv -> outputs/stream/log.jsonl (500 msg/s)
[worker] metrics: processed 896, ok 895, degraded 1, ..., lag 14, latency p50 93 ms p95 150 ms
[producer] done: published 4430, dead-lettered 0, 8.9 s (end-of-stream marker written)
[worker] final: processed 4430, ok 4422, degraded 8, rejected 0, ..., flagged 249 (rate 0.0562), needs_review 6, lag 0
[worker] end of stream reached; every message before it is acked
```

| File | What is in it |
| :--- | :--- |
| `outputs/scored_sessions.csv` | one row per session: `session_id`, `risk_score`, `is_flagged`, `status` (`ok` / `degraded`), `issues`, `needs_review`, `latency_ms` |
| `outputs/worker_metrics.jsonl` | a metrics line every 2 s: processed, flagged, lag, p50 / p95 latency |
| `outputs/dead_letter.jsonl` | messages that could not be decoded, with a reason (not created on this file: every row decodes) |

`make verify` prints six PASS lines (columns, complete, unique, no extra ids, dead letters, parity with batch scoring), lists the 8 degraded rows and ends with `verify: PASS (6/6 checks)`. For the Redis run: `VIGIL_OUTPUT_DIR=outputs/redis make verify`.

Tested from scratch: every push runs these steps on fresh GitHub machines ([CI](https://github.com/Robertise/vigil/actions/workflows/ci.yml): Ubuntu and macOS, plus Ubuntu with Redis in Docker), and I ran them by hand in a bare `ubuntu:24.04` container, starting from the `apt-get` line, and in WSL (Ubuntu) on Windows.

<a id="on-windows"></a>
<details>
<summary><b>On Windows (WSL)</b></summary>
<br>

WSL runs Ubuntu inside Windows, so the Linux steps work unchanged. If WSL is not installed yet, run this in PowerShell as administrator and restart when asked:

```powershell
wsl --install -d Ubuntu
```

Open the Ubuntu terminal, stay in your Linux home (`cd ~`), then:

```sh
sudo apt-get update && sudo apt-get install -y make curl git ca-certificates
git clone https://github.com/Robertise/vigil.git && cd vigil
make setup && make stream && make verify
```

The repo is an ordinary folder on your machine: open it in File Explorer at `\\wsl$\Ubuntu\home\<your-user>\vigil`, or run `code .` in that terminal (VS Code with its WSL extension).

</details>

<details>
<summary><b>Redis Streams path (optional, needs Docker)</b></summary>
<br>

Docker with Compose v2 is the one prerequisite I cannot install for you ([Docker Desktop](https://docs.docker.com/get-docker/) on Windows and macOS, Docker Engine on Linux). Check it with `docker compose version`. Then:

```sh
make stream-redis             # starts Redis 8.12 in Docker, same pipeline over a Redis Stream → outputs/redis/
make stream-redis WORKERS=3   # three workers in one consumer group, their parts merged at the end
make redis-down               # stop Redis and delete its data
```

You should see the same final numbers as `make stream`, then `merge: 4430 rows from 3 workers (...)`. Only Redis runs in Docker; Python still runs on the host through uv. On WSL without Docker Desktop's WSL integration, add `DOCKER=docker.exe` to each command.

</details>

<details>
<summary><b>All make targets</b></summary>
<br>

| Target | What it does |
| :--- | :--- |
| `make setup` | install uv if missing, create `.venv` with Python 3.11 from `uv.lock` |
| `make stream` | run the pipeline on the local transport |
| `make stream-redis` | the same over Redis Streams (starts Redis first); `WORKERS=3` for three workers |
| `make score-batch` | score the whole file in one call (the parity reference) → `outputs/batch_scores.csv` |
| `make demo-failures` | four failure scenarios in temp dirs, prints a PASS / FAIL table |
| `make demo-failures-redis` | six Redis failure scenarios (crash, dead consumer, poison message, Redis down, split, worker death) |
| `make test` · `make test-redis` | the test suite (Redis tests skip when Redis is not running) · the Redis tests |
| `make check-data` | verify the two CSVs against `data/raw/SHA256SUMS` |
| `make train` | retrain and rewrite `models/` and `reports/` (not needed: the model is committed) |
| `make redis-up` · `make redis-down` | start Redis and wait until healthy · stop it and delete its data |
| `make verify` | check `outputs/` after a run: every session once, scores equal batch scoring |
| `make analysis` | data facts, performance by account group, malformed-field check → `reports/analysis.md` |
| `make lint` · `make lock` · `make clean` | ruff · re-resolve the lock file · remove caches |

Most targets run one command, so you can skip make and run the line from the Makefile yourself, for example `uv run python -m vigil.run_stream` instead of `make stream` (`make setup` puts uv in `~/.local/bin` if it was missing).

</details>

<details>
<summary><b>Configuration</b></summary>
<br>

Everything has a default. Relative paths resolve against the repo root, and an invalid value stops the command with one error line and exit code 2.

| Variable | Default | Meaning |
| :--- | :--- | :--- |
| `VIGIL_DATA_DIR` | `data/raw` | folder with the two CSVs |
| `VIGIL_MODEL_PATH` | `models/model.joblib` | artifact; `model_meta.json` is read from the same folder |
| `VIGIL_OUTPUT_DIR` | `outputs` | all runtime files |
| `VIGIL_TRANSPORT` | `local` | `local` or `redis` |
| `VIGIL_RATE` | `500` | producer messages per second; `0` = unlimited |
| `VIGIL_BATCH_SIZE` · `VIGIL_BATCH_WAIT_MS` | `64` · `200` | micro-batch size and the longest wait to fill one |
| `VIGIL_WORKERS` | `1` | workers started by `run_stream` (more than 1 needs `redis`) |
| `REDIS_URL` | `redis://localhost:6379/0` | `redis://` or `rediss://`; logs never show the password |
| `VIGIL_REDIS_PORT` | `6379` | host port `make redis-up` publishes Redis on; if you change it (say a local Redis already uses 6379), set `REDIS_URL` to the same port |
| `VIGIL_STREAM_KEY` · `VIGIL_GROUP` · `VIGIL_CONSUMER` | `vigil:sessions` · `vigil-workers` · `worker-1` | stream, consumer group, consumer name |
| `VIGIL_CLAIM_IDLE_MS` | `30000` | pending entries idle this long are claimed from a dead consumer |
| `VIGIL_MAX_DELIVERIES` | `5` | a message is processed at most this many times, then dead-lettered |
| `VIGIL_REDIS_RETRY_S` | `30` | how long to retry a lost Redis connection before exiting |
| `VIGIL_WORKER_DELAY_MS`, `VIGIL_CRASH_AFTER`, `VIGIL_CRASH_CONSUMER` | unset | test hooks for the failure demos |

</details>

<details>
<summary><b>Without uv (plain pip)</b></summary>
<br>

Needs Python 3.11 already installed. `requirements.txt` is a pinned export of `uv.lock`.

```sh
python3.11 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt && pip install --no-deps -e .
python -m vigil.run_stream            # same as make stream
pip install redis==8.2.0              # only for the Redis path
```

</details>

<br>

---

<br>

## The model

Each row is one location check from the GeoComply SDK. `label = 1` marks a session later confirmed as suspicious: 646 of 15,368 (4.2%). The stream comes from 40 accounts that never appear in training, so I measure everything on accounts the model has not seen.

<p align="center"><img src="docs/assets/features.svg" width="900" alt="One raw record: four messy columns parsed into feature groups, then a logistic regression"></p>

<br>

| Raw column | What I did | Why |
| :--- | :--- | :--- |
| `sensor_payload` (JSON) | 16 features: which of 8 sensors reported, variance and sample statistics, motion variance | Suspicious sessions report fewer sensors with flatter readings. Removing the group costs 0.044 PR-AUC, worse in 15 of 15 folds |
| `event_ts` | UTC hour and weekday as sin / cos, a weekend flag | Kept, but it carries little. Night sessions (20:00–06:00 UTC) are positive more often only because the heavy accounts are active at night; inside each account group the gap disappears. Removing the timestamp features moves PR-AUC by +0.007, within fold noise. No calendar date: new sessions always come after the training window |
| `granted_permissions` | a flag per permission, counts, "any location", a sensitive count | Suspicious sessions tend to grant more permissions (the count alone has ROC-AUC 0.65) |
| `client_ua` | three formats parsed; the format kept; OS and build cross-checked as issues | The app version is constant inside every account, so it is an account ID in disguise. I dropped it ([Amendment 1](reports/model_report.md#amendment-1)) |
| numeric columns | range checks; `"N/A"` or `"-"` → NaN plus an issue code; log of 4 heavy-tailed columns | `handshake_ms` has a median of 58 ms for normal sessions and 221 ms for suspicious ones |

<sub>Every parser works on one record and never raises, and training and the stream run the same code. <code>noise_a/b/c</code> stay out: adding them did not raise PR-AUC by the 0.01 I required up front (it fell slightly). Data facts behind this table: [`reports/analysis.md`](reports/analysis.md) (`make analysis`).</sub>

<br>

<p align="center"><img src="docs/assets/evaluation.svg" width="900" alt="140 accounts split into a 29-account lockbox and 5 grouped folds over 3 seeds, with the PR-AUC of every test fold"></p>

<br>

| | PR-AUC | Recall | Precision | FPR |
| :--- | :---: | :---: | :---: | :---: |
| Rule baseline (consistency < 0.5 or handshake > 150 ms) | 0.19 | 0.83 | 0.19 | 14.9% |
| Gradient boosting, grouped CV | 0.77 ± 0.30 | 0.75 | 0.67 | ≤ 1% |
| **Logistic regression, grouped CV** (shipped) | **0.78 ± 0.28** | 0.76 | 0.68 | ≤ 1% |
| Logistic regression on the lockbox | **0.93** | 0.85 | 0.90 | 0.6% |

<sub>Grouped CV: 15 folds (5 folds × 3 seeds) on 111 accounts; recall and precision at each fold's 1% FPR threshold. Lockbox: 29 accounts at the shipped threshold 0.253. Nothing was tuned. I fixed the rule in advance: logistic regression unless boosting wins by 0.02 in at least 12 of 15 folds (it won 7). The 0.91 at the top pools each seed's out-of-fold scores (0.90–0.91 over the 3 seeds); the per-fold mean is lower because three folds hold no heavy account.</sub>

**What I expect on new accounts** (out-of-fold, by account group, [`reports/analysis.md`](reports/analysis.md)):

- **Accounts that behave like the six heavy ones:** PR-AUC about 0.99, about 95% of their suspicious sessions flagged.
- **A stray suspicious session in an ordinary account** (0.4% of those sessions): PR-AUC 0.11–0.14; at the threshold about 20% are caught and fewer than 1 in 10 of these alerts is right.
- **Overall:** it depends on the mix of the two. An account bootstrap puts PR-AUC between 0.62 and 0.96 (95%).

**What I am least confident about**

- **Six accounts carry the signal:** They hold 583 of the 646 positives; the other 63 are spread thin over ordinary accounts. A fold that gets none of the six scores 0.17–0.34, so my headline numbers mostly describe them.
- **The stream drifts:** 5.6% of stream sessions are flagged against a 4.2% base rate, but 206 of the 249 flags sit in two accounts; the other 38 accounts are flagged at 1.0%, the false-positive rate the threshold targets. Median `sensor_consistency` still drops from 0.85 to 0.76 and 30 app versions are new, so without labels I cannot rule out drift.
- **A broken key field lowers the score:** When `handshake_ms` arrives as `"N/A"`, the imputer fills a typical value and only 70% of flagged sessions stay flagged. Every session that loses its flag this way gets `needs_review = 1` instead of a trusted low score.
- **No account history:** Comparing a session with the same account's earlier sessions is the first thing I would try for stray cases in ordinary accounts. It needs per-account state, so the stream would be partitioned by `account_id`.
- **I opened the lockbox twice** (model v1.0, then v1.1), so 0.93 is a second look, not a clean holdout.

<details>
<summary><b>Evaluation details</b></summary>
<br>

- **Metrics:** At 4.2% positives accuracy says nothing and ROC-AUC flatters, so I use PR-AUC and recall at a fixed false-positive rate.
- **Threshold:** The lowest score with at most 1% FPR on out-of-fold scores: 0.228, 0.253 and 0.304 for the 3 seeds, median 0.253 shipped. A threshold set by FPR does not depend on how common fraud is in the stream.
- **Leak check:** A random row split scores 0.92 against 0.78 for the grouped split. A temporal plus grouped split scores 0.75 against 0.77.
- **Learning curve:** 0.75, 0.77 and 0.77 with 50%, 75% and 100% of the training accounts.
- **Shipped model:** The same pipeline refit on all 140 accounts, behind five behaviour gates (all pass).
- **Largest coefficients:** `sensor_consistency` −1.56, `log_handshake_ms` +1.47, sensor variance −1.17, `retry_count` +1.10.

All tables: [`reports/model_report.md`](reports/model_report.md), rewritten by `make train` (deterministic). Data facts, results by account group and the malformed-field check: [`reports/analysis.md`](reports/analysis.md), from `make analysis` (no retraining; the lockbox is not used).

</details>

<br>

---

<br>

## The pipeline

<p align="center"><img src="docs/assets/architecture.svg" width="900" alt="Producer, a transport that is either a local log or a Redis stream, the scoring worker with the model artifact, and its three output files"></p>

<br>

**Why this design**

- **A file log by default, Redis when you want a broker:** The default needs nothing beyond Python, so it runs wherever `make` runs. Both transports implement one interface (publish, consume, ack, lag), so the producer and the worker never know which one they use.
- **One scoring path:** The model artifact contains the feature code, so the worker has none of its own. Stream scores match batch scores to 1e-12, and a test checks it.
- **At-least-once delivery with an idempotent output**, not exactly-once. A batch is acked only after its rows are fsynced, and the worker skips session IDs it has already written. Easy to reason about, and easy to prove by killing the worker.
- **What I gave up:** Throughput: one producer writes one message at a time, about 2,100 rows/s unpaced on a 2-CPU machine (Redis, one worker). Batching also adds up to 200 ms of latency (p50 ≈ 95 ms at 500 rows/s).

**From training to the running pipeline:** `make train` writes `models/model.joblib` and `model_meta.json` (sha256, library versions, threshold, feature list), and both are committed. The worker refuses to start unless seven checks pass: both files exist, the sha256 matches **before unpickling**, scikit-learn major.minor matches, the file loads, the feature list matches, the threshold is in (0, 1), and a canary record scores.

<br>

<p align="center"><img src="docs/assets/failure.svg" width="900" alt="A batch goes through consume, score, write and fsync, dead letters and ack; the worker is killed before the ack, the batch is delivered again and written rows are skipped"></p>

<br>

| What goes wrong | What happens | Shown by |
| :--- | :--- | :--- |
| Malformed record (8 in the file) | scored anyway: `status = degraded` plus an issue code such as `bad_json:sensor_payload` | `make test`, `make verify` (lists all 8) |
| A message that is not even JSON | written to `dead_letter.jsonl` with a reason; the worker carries on | `make demo-failures` (1) |
| Model missing, corrupt or built with another scikit-learn | exit 2 with a clear message, before any output exists | `make demo-failures` (2) |
| Consumer falls behind | messages wait in the log or stream, lag is logged every 2 s, batches stay at 64 | `make demo-failures` (3) |
| Worker crashes | the unacked batch comes back; rows already written are skipped | `make demo-failures` (4) |
| Redis down or restarted | exit 2 if it is down at start; mid-run it reconnects for up to 30 s, then exits 3, and a restart resumes from the pending list | `make demo-failures-redis` (R5), a manual restart test |
| One message kills the worker every time | after 5 deliveries it goes to the dead-letter file | `make demo-failures-redis` |

<details>
<summary><b>Several workers on Redis</b></summary>
<br>

<p align="center"><img src="docs/assets/redis_group.svg" width="900" alt="Three workers in one consumer group; worker-2 dies and worker-1 claims its unacked entries; a merge keeps one row per session"></p>

- `make stream-redis WORKERS=3` starts `worker-1` to `worker-3` in one consumer group. Redis gives each entry to exactly one of them.
- Each worker writes its own part under `outputs/redis/workers/worker-k/`. One writer per file means no locks, and each part keeps the write → fsync → ack order.
- When a worker dies, the others claim its pending entries after `VIGIL_CLAIM_IDLE_MS` and finish the stream. `run_stream` prints a warning and still exits 0.
- The merge keeps one row per `session_id` in stream-file order. A duplicate from a claimed batch must match, with `risk_score` equal to 1e-12, because re-scoring a row inside a different batch can change its last bit.
- With `VIGIL_RATE=0` on a 2-CPU machine: 2,110 rows/s with one worker, 2,587 with three. The single producer is the limit.
- To merge again by hand: `VIGIL_OUTPUT_DIR=outputs/redis uv run python -m vigil.merge_outputs`

</details>

<details>
<summary><b>With more time, or at 100× the volume</b></summary>
<br>

- **Kafka or Redpanda, partitioned by `account_id`.** Order holds within an account and workers scale with partitions. My local log is the one-partition version of the same idea: a cumulative offset per partition.
- **A batching producer** (pipelined `XADD`, Kafka batches) instead of one write per message.
- **An idempotent store** (upsert keyed by `session_id`) instead of CSV parts and a merge.
- **Featurize once:** Today the worker featurizes twice: inside the model, and again for the issue codes.
- **A schema registry**, so producers and workers agree on the message fields.

</details>

<details>
<summary><b>Before production</b></summary>
<br>

- **A model registry with signed artifacts:** Today the sha256 sits next to the model, so it catches corruption but not tampering.
- **An automated loop with human-in-the-loop at two points:** Retraining, evaluation, shadow scoring, drift checks and rollback run as a scheduled pipeline.
  - **Labels:** Analysts review a prioritised queue of flagged and `needs_review` sessions; confirmed cases come back days or weeks later (I assume from analyst review and operator reports). A small random sample of unflagged sessions is reviewed too, or recall can never be measured.
  - **Promotion:** A challenger trained on old and new labels scores in shadow next to the champion. It is compared only once the new labels hold enough positives from enough different accounts (positives here cluster in a few accounts), must beat the champion by a margin fixed in advance at a false-positive rate no worse, and a person signs off. The old champion stays as the rollback.
- **Drift monitoring** (PSI on key features, issue rate, flag rate) with alerts, and a retraining cadence.
- **A real source** instead of the CSV replay, TLS and ACLs for Redis (`rediss://`), metrics in Prometheus instead of a JSONL file.
- **Bounded memory:** The worker keeps every seen session ID and latency in RAM: fine for 4,430 sessions, not for months of traffic.
- **A decision layer** on top of `is_flagged` and `needs_review` (allow, block, review) that prices each kind of error.

</details>

<br>

---

<br>

<details>
<summary><b>Assumptions</b></summary>
<br>

- `event_ts` is UTC, as the brief says. A timestamp without an offset is read as UTC.
- `hour_of_day` matches the UTC hour of `event_ts` in only 4% of rows, so it is probably the device's local hour. I encode both and never reconcile them.
- A malformed session should still get a score rather than be dropped. Dropping it would let a spoofer hide by sending broken fields.
- The stream's fraud rate is unknown, so the threshold is set by false-positive rate (1%), which does not depend on it.
- Scores go to a CSV file rather than a database: easy to open, diff and hand back.

</details>

<details>
<summary><b>Repository layout</b></summary>
<br>

```
src/vigil/
  features.py         per-record feature engineering, shared by training and the stream
  model.py            pipelines: raw strings → probability
  train.py            evaluation protocol; writes models/ and reports/
  scoring.py          verify and load the artifact, score a batch
  transport.py        transport interface and the local file log
  transport_redis.py  Redis Streams transport
  producer.py         replays the CSV
  worker.py           scores micro-batches: write → fsync → ack
  run_stream.py       starts the worker(s) and the producer, merges Redis parts
  merge_outputs.py    merges per-worker parts
  verify.py           checks a run's output: completeness and parity with batch scoring
  analysis.py         data facts, results by account group, malformed-field check
  demo_failures*.py   failure scenarios with a PASS / FAIL table
models/               committed artifact and its metadata
reports/              model_report.md and metrics.json (make train), analysis.md and .json (make analysis)
data/raw/             the two CSVs and SHA256SUMS
tests/                pytest; Redis tests skip when Redis is not running
docs/assets/          the diagrams in this README
compose.yaml          Redis for the optional path
```

</details>

<details>
<summary><b>How I used AI tools</b></summary>
<br>

The brief allows AI tools, and I used them. Claude helped me reason through the design, wrote the task prompts, reviewed every change against the real diff and outputs, and drafted this README and its diagrams. Claude Code implemented the prompts. I made the decisions (the split, the metrics, the amendment, the transports) and checked each result before committing it: independent recomputation of the metrics, parity checks, and kill tests. The commit history shows the order of the work.

</details>

<br>
