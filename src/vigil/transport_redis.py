"""Redis Streams transport: ``VIGIL_TRANSPORT=redis`` (needs the ``redis`` extra and a server).

Same envelope as the local log, as flat string fields of one stream entry:
data ``seq=<n>, published_at=<iso utc ms>, value=<message string>``;
end of stream ``seq=<n>, published_at=..., control=eos, count=<N>``. ``seq`` is 0-based,
assigned by the producer, and is ``Message.offset``. After the end-of-stream entry the producer
also sets ``<stream key>:eos`` to ``N``.

The consumer reads through a consumer group (created at ``0``, so a worker started after the
producer still gets everything). Each ``consume`` call, in this order:

1. replay (once, at start): this consumer's own pending entries, read with ID ``0`` upwards
   (what a restart after a crash must process again);
2. claim sweep, at start and then every ``min(5 s, VIGIL_CLAIM_IDLE_MS)``: ``XAUTOCLAIM``
   entries other consumers left pending for at least ``VIGIL_CLAIM_IDLE_MS``;
3. live: new entries (``>``), blocking up to the timeout to fill the batch.

``ack(offset)`` acks every delivered entry with ``seq <= offset``. Delivery is at-least-once;
the worker keeps its output idempotent by ``session_id``.

Every Redis call goes through ``_call``: connection errors and timeouts are retried with
exponential backoff (0.2 s doubling, at most 5 s per wait) until ``VIGIL_REDIS_RETRY_S`` is
spent, then ``TransportError``. The client's own retries are switched off so this budget is the
only one. Log lines name the server as ``host:port/db``, never with a password.
"""

from __future__ import annotations

import sys
import time
from collections.abc import Callable
from typing import Any, TypeVar
from urllib.parse import urlsplit

import redis
from redis.backoff import NoBackoff
from redis.retry import Retry

from vigil.config import Settings
from vigil.transport import ROLES, Message, Transport, TransportError, now_iso

T = TypeVar("T")

BACKOFF_FIRST_S = 0.2
BACKOFF_MAX_S = 5.0
CLAIM_EVERY_MAX_S = 5.0
BLOCK_MAX_MS = 4000  # stays below socket_timeout (5 s): a longer BLOCK would read as a timeout
ACK_CHUNK = 500
HINT = "start it with: make redis-up"


def log(msg: str) -> None:
    print(f"transport: {msg}", file=sys.stderr, flush=True)


def redis_location(url: str) -> str:
    """``host:port/db`` of a Redis URL; user name and password are left out."""
    parts = urlsplit(url)
    db = (parts.path or "/").lstrip("/") or "0"
    try:
        port = parts.port or 6379
    except ValueError:
        port = "?"
    return f"{parts.hostname or 'localhost'}:{port}/{db}"


def make_client(settings: Settings) -> redis.Redis:
    return redis.Redis.from_url(
        settings.redis_url,
        decode_responses=True,
        socket_connect_timeout=3,
        socket_timeout=5,
        health_check_interval=10,
        retry=Retry(NoBackoff(), 0),
    )


def call_with_retry(fn: Callable[..., T], *args: Any, budget_s: float, where: str, **kw: Any) -> T:
    """``fn(*args, **kw)``, retrying connection errors / timeouts for up to ``budget_s``."""
    deadline = time.monotonic() + budget_s
    wait = BACKOFF_FIRST_S
    attempt = 0
    while True:
        try:
            return fn(*args, **kw)
        except (redis.ConnectionError, redis.TimeoutError) as exc:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                kind = type(exc).__name__
                raise TransportError(f"cannot reach Redis at {where}; {HINT} ({kind})") from None
            attempt += 1
            pause = min(wait, remaining)
            log(f"Redis at {where}: {type(exc).__name__}; retry {attempt} in {pause:.1f} s")
            time.sleep(pause)
            wait = min(wait * 2, BACKOFF_MAX_S)
        except redis.ResponseError as exc:
            raise TransportError(f"Redis at {where}: {exc}") from None


def reset_redis_stream(settings: Settings) -> None:
    """``DEL`` the stream key and its eos key (the consumer group goes with the stream)."""
    where = redis_location(settings.redis_url)
    client = make_client(settings)
    try:
        call_with_retry(client.ping, budget_s=0, where=where)
        call_with_retry(
            client.delete,
            settings.stream_key,
            f"{settings.stream_key}:eos",
            budget_s=0,
            where=where,
        )
    finally:
        client.close()


class RedisStreamTransport(Transport):
    def __init__(self, settings: Settings, role: str) -> None:
        if role not in ROLES:
            raise ValueError(f"unknown role {role!r}; expected one of {ROLES}")
        self.settings = settings
        self.role = role
        self.key = settings.stream_key
        self.eos_key = f"{self.key}:eos"
        self.group = settings.group
        self.consumer = settings.consumer
        self.where = redis_location(settings.redis_url)
        self._client = make_client(settings)
        # Fail fast at start: one ping, no retry budget (retries are for a running process).
        self._call(self._client.ping, budget_s=0)

        self._next_seq = 0
        self._replay_done = False
        self._replay_cursor = "0"
        self._claim_cursor = "0-0"
        self._next_claim = 0.0  # monotonic time of the next claim sweep (0 = at start)
        self._claim_every_s = min(CLAIM_EVERY_MAX_S, settings.claim_idle_ms / 1000.0)
        self._unacked: dict[int, list[str]] = {}  # seq -> delivered, unacked entry ids
        self._claimed = 0
        self._claimed_deleted = 0
        self._null_lag_logged = False

        if role == "producer":
            self._next_seq = int(self._call(self._client.xlen, self.key))
        else:
            try:
                self._client.xgroup_create(self.key, self.group, id="0", mkstream=True)
            except redis.ResponseError as exc:
                if "BUSYGROUP" not in str(exc):
                    raise TransportError(f"Redis at {self.where}: {exc}") from None
            except (redis.ConnectionError, redis.TimeoutError):
                raise TransportError(f"cannot reach Redis at {self.where}; {HINT}") from None

    # -- helpers -------------------------------------------------------------------

    def _call(
        self, fn: Callable[..., T], *args: Any, budget_s: float | None = None, **kw: Any
    ) -> T:
        budget = self.settings.redis_retry_s if budget_s is None else budget_s
        return call_with_retry(fn, *args, budget_s=budget, where=self.where, **kw)

    def describe(self) -> str:
        return f"redis {self.where} stream {self.key} group {self.group} consumer {self.consumer}"

    def stream_length(self) -> int:
        return int(self._call(self._client.xlen, self.key))

    def _group_info(self) -> dict[str, Any] | None:
        try:
            groups = self._call(self._client.xinfo_groups, self.key)
        except TransportError as exc:
            if "no such key" in str(exc).lower():
                return None
            raise
        for g in groups:
            if g.get("name") == self.group:
                return g
        return None

    def _message(self, entry_id: str, fields: dict[str, str], deliveries: int) -> Message:
        try:
            seq = int(fields["seq"])
        except (KeyError, ValueError, TypeError):
            # Not written by our producer: hand it on as an undecodable value (dead-lettered).
            seq = -1
            fields = {"value": repr(fields)}
        control = fields.get("control")
        count: int | None = None
        if control == "eos":
            try:
                count = int(fields.get("count", ""))
            except ValueError:
                count = None
        self._unacked.setdefault(seq, []).append(entry_id)
        return Message(
            offset=seq,
            published_at=fields.get("published_at", ""),
            value=None if control else fields.get("value"),
            control=control,
            count=count,
            deliveries=deliveries,
        )

    def _deliveries(self, ids: list[str]) -> dict[str, int]:
        """Times delivered for ``ids`` (own pending entries), from ``XPENDING``."""
        if not ids:
            return {}
        rows = self._call(
            self._client.xpending_range,
            self.key,
            self.group,
            min=ids[0],
            max=ids[-1],
            count=len(ids) + 1000,
            consumername=self.consumer,
        )
        found = {r["message_id"]: int(r["times_delivered"]) for r in rows}
        for entry_id in ids:
            if entry_id not in found:  # more pending entries in the range than asked for
                one = self._call(
                    self._client.xpending_range,
                    self.key,
                    self.group,
                    min=entry_id,
                    max=entry_id,
                    count=1,
                )
                if one:
                    found[entry_id] = int(one[0]["times_delivered"])
        return found

    def _from_history(self, entries: list[tuple[str, dict[str, str] | None]]) -> list[Message]:
        """Messages for replayed / claimed entries; deliveries from XPENDING."""
        live = [(i, f) for i, f in entries if f]
        counts = self._deliveries(sorted((i for i, _ in live), key=_id_key))
        return [self._message(i, f, counts.get(i, 1)) for i, f in live]

    def _replay(self, limit: int) -> list[Message]:
        out: list[Message] = []
        while len(out) < limit:
            resp = self._call(
                self._client.xreadgroup,
                self.group,
                self.consumer,
                {self.key: self._replay_cursor},
                count=limit - len(out),
            )
            entries = resp[0][1] if resp else []
            if not entries:
                self._replay_done = True
                break
            self._replay_cursor = entries[-1][0]
            gone = [i for i, f in entries if not f]  # deleted while pending: nothing to process
            if gone:
                log(f"replay: {len(gone)} pending entries were deleted; acking them")
                self._call(self._client.xack, self.key, self.group, *gone)
            out += self._from_history(entries)
        return out

    def _claim(self, limit: int) -> list[Message]:
        out: list[Message] = []
        while len(out) < limit:
            resp = self._call(
                self._client.xautoclaim,
                self.key,
                self.group,
                self.consumer,
                min_idle_time=self.settings.claim_idle_ms,
                start_id=self._claim_cursor,
                count=limit - len(out),
            )
            cursor, entries = resp[0], resp[1]
            deleted = resp[2] if len(resp) > 2 else []
            if deleted:
                self._claimed_deleted += len(deleted)
                log(f"claim: {len(deleted)} pending entries no longer exist: {deleted[:5]}")
            if entries:
                self._claimed += len(entries)
                out += self._from_history(entries)
            self._claim_cursor = cursor
            if cursor == "0-0":
                break
        return out

    def _read_live(self, limit: int, block_ms: int | None) -> list[Message]:
        resp = self._call(
            self._client.xreadgroup,
            self.group,
            self.consumer,
            {self.key: ">"},
            count=limit,
            block=block_ms,
        )
        entries = resp[0][1] if resp else []
        return [self._message(i, f, 1) for i, f in entries if f]

    # -- interface -----------------------------------------------------------------

    def publish(self, value: str) -> int:
        if self.role != "producer":
            raise TransportError("publish needs role='producer'")
        seq = self._next_seq
        fields = {"seq": str(seq), "published_at": now_iso(), "value": value}
        self._call(self._client.xadd, self.key, fields)
        self._next_seq += 1
        return seq

    def publish_eos(self, count: int) -> None:
        if self.role != "producer":
            raise TransportError("publish_eos needs role='producer'")
        seq = self._next_seq
        fields = {"seq": str(seq), "published_at": now_iso(), "control": "eos", "count": str(count)}
        self._call(self._client.xadd, self.key, fields)
        self._next_seq += 1
        self._call(self._client.set, self.eos_key, str(int(count)))

    def consume(self, max_messages: int, timeout_s: float) -> list[Message]:
        if self.role != "consumer":
            raise TransportError("consume needs role='consumer'")
        deadline = time.monotonic() + max(0.0, timeout_s)
        out: list[Message] = []
        if not self._replay_done:
            out += self._replay(max_messages)
        now = time.monotonic()
        if len(out) < max_messages and (self._claim_cursor != "0-0" or now >= self._next_claim):
            if self._claim_cursor == "0-0":
                self._next_claim = now + self._claim_every_s
            out += self._claim(max_messages - len(out))
        first = True
        while len(out) < max_messages and not any(m.control == "eos" for m in out):
            remaining_ms = int((deadline - time.monotonic()) * 1000)
            if remaining_ms < 1:
                if not first:
                    break
                block: int | None = None  # timeout 0: one read, no BLOCK argument
            else:
                block = min(remaining_ms, BLOCK_MAX_MS)
            got = self._read_live(max_messages - len(out), block)
            first = False
            out += got
            if not got and block is None:
                break
        out.sort(key=lambda m: m.offset)  # batch[-1] is the highest seq: ack() covers the batch
        return out

    def ack(self, offset: int) -> None:
        if self.role != "consumer":
            raise TransportError("ack needs role='consumer'")
        seqs = [s for s in self._unacked if s <= offset]
        ids = [i for s in seqs for i in self._unacked[s]]
        for start in range(0, len(ids), ACK_CHUNK):
            self._call(self._client.xack, self.key, self.group, *ids[start : start + ACK_CHUNK])
        for s in seqs:
            del self._unacked[s]

    def lag(self) -> int:
        info = self._group_info()
        if info is None:
            return int(self._call(self._client.xlen, self.key))
        group_lag = info.get("lag")
        if group_lag is None:
            if not self._null_lag_logged:
                log(f"XINFO GROUPS reports lag NULL for {self.key}/{self.group}; counting it as 0")
                self._null_lag_logged = True
            group_lag = 0
        return int(group_lag) + int(info.get("pending") or 0)

    def stats(self) -> dict[str, Any]:
        info = self._group_info() or {}
        lag = info.get("lag")
        return {
            "group_lag": None if lag is None else int(lag),
            "pending": int(info.get("pending") or 0),
            "consumers": int(info.get("consumers") or 0),
            "claimed": self._claimed,
            "claimed_deleted": self._claimed_deleted,
        }

    def is_drained(self) -> bool:
        if not self._call(self._client.exists, self.eos_key):
            return False
        info = self._group_info()
        if info is None or info.get("lag") is None:
            return False
        return int(info["lag"]) == 0 and int(info.get("pending") or 0) == 0

    def close(self) -> None:
        try:
            self._client.close()
        except Exception:  # closing a dead connection must not mask the real error
            pass


def _id_key(entry_id: str) -> tuple[int, int]:
    ms, _, n = entry_id.partition("-")
    return int(ms), int(n or 0)
