"""Message transport between producer and worker.

``Transport`` is the interface; ``get_transport`` picks an implementation by name:
``local`` (below, zero dependencies, the default) or ``redis`` (Redis Streams with a consumer
group, ``vigil.transport_redis``; imported only when selected, so ``local`` never needs the
``redis`` package).

LocalLogTransport
-----------------
* Log ``stream/log.jsonl``: one JSON envelope per line, written by ``publish`` and flushed
  after every line. Offsets are 0-based line numbers.
  Data: ``{"offset": n, "published_at": "<iso utc ms>", "value": "<message string>"}``.
  End of stream: ``{"offset": n, "published_at": ..., "control": "eos", "count": N}``.
  The envelope is always valid JSON; the ``value`` inside may be anything.
* The consumer reads complete lines only: a trailing line without ``\\n`` is still being
  written and is picked up once it is complete.
* Checkpoint ``stream/checkpoint.json``: ``{"next_offset": n, "byte_pos": p}``, written
  atomically (temp file + ``os.replace``) on ``ack``. A consumer starts from it if it
  exists, else from offset 0.
* Delivery is at-least-once: whatever was not acked is delivered again after a restart.
"""

from __future__ import annotations

import json
import os
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import IO, TYPE_CHECKING, Any

if TYPE_CHECKING:
    from vigil.config import Settings

ROLES: tuple[str, ...] = ("producer", "consumer")
POLL_INTERVAL_S = 0.01


class TransportError(RuntimeError):
    """The transport's on-disk state is inconsistent."""


@dataclass(frozen=True)
class Message:
    offset: int
    published_at: str
    value: str | None
    control: str | None = None  # None for data, "eos" for end of stream
    count: int | None = None  # eos only: number of data messages published
    deliveries: int | None = None  # times this message was delivered, when the transport knows


def now_iso() -> str:
    """Current UTC time, ISO 8601 with milliseconds and a ``Z`` suffix."""
    now = datetime.now(UTC)
    return now.strftime("%Y-%m-%dT%H:%M:%S.") + f"{now.microsecond // 1000:03d}Z"


class Transport(ABC):
    @abstractmethod
    def publish(self, value: str) -> int:
        """Append one data message; return its offset."""

    @abstractmethod
    def publish_eos(self, count: int) -> None:
        """Append the end-of-stream marker; ``count`` = data messages published."""

    @abstractmethod
    def consume(self, max_messages: int, timeout_s: float) -> list[Message]:
        """Up to ``max_messages`` new messages; waits at most ``timeout_s`` to fill the batch."""

    @abstractmethod
    def ack(self, offset: int) -> None:
        """Everything up to and including ``offset`` is done."""

    @abstractmethod
    def lag(self) -> int:
        """Published data messages not yet acked."""

    @abstractmethod
    def close(self) -> None: ...

    @abstractmethod
    def is_drained(self) -> bool:
        """The end-of-stream marker is published and everything up to it, itself included, is
        acked."""

    def stats(self) -> dict[str, Any]:
        """Extra transport metrics merged into the worker's metrics line."""
        return {}


def write_json_atomic(path: Path, obj: object) -> None:
    """Write ``obj`` as JSON via temp file + ``os.replace`` (readers never see half a file)."""
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as fh:
        json.dump(obj, fh)
        fh.flush()
        os.fsync(fh.fileno())
    for attempt in range(5):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:  # Windows: a reader or scanner briefly holds the target
            if attempt == 4:
                raise
            time.sleep(0.05 * (attempt + 1))


class LocalLogTransport(Transport):
    def __init__(self, output_dir: str | Path, role: str) -> None:
        if role not in ROLES:
            raise ValueError(f"unknown role {role!r}; expected one of {ROLES}")
        self.role = role
        self.stream_dir = Path(output_dir) / "stream"
        self.log_path = self.stream_dir / "log.jsonl"
        self.checkpoint_path = self.stream_dir / "checkpoint.json"
        self.stream_dir.mkdir(parents=True, exist_ok=True)

        # Scan state over complete lines (for lag and, in the producer, the next offset).
        self._scan_pos = 0
        self._scan_lines = 0
        self._scan_data = 0
        self._eos_offsets: list[int] = []

        self._writer: IO[bytes] | None = None
        self._reader: IO[bytes] | None = None
        # Consumer: acked position (checkpoint) and read position (delivered, maybe not acked).
        self._acked_next = 0
        self._acked_pos = 0
        self._read_next = 0
        self._read_pos = 0
        self._ends: dict[int, int] = {}  # delivered offset -> byte position after its line

        if role == "producer":
            self._scan()
            if self._scan_pos != self._file_size():
                raise TransportError(f"{self.log_path} ends with an incomplete line")
            self._writer = self.log_path.open("ab")
        else:
            self._load_checkpoint()

    # -- helpers -------------------------------------------------------------------

    def _file_size(self) -> int:
        try:
            return self.log_path.stat().st_size
        except FileNotFoundError:
            return 0

    def _load_checkpoint(self) -> None:
        if not self.checkpoint_path.exists():
            return
        try:
            cp = json.loads(self.checkpoint_path.read_text(encoding="utf-8"))
            next_offset, byte_pos = int(cp["next_offset"]), int(cp["byte_pos"])
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise TransportError(f"unreadable checkpoint {self.checkpoint_path}: {exc}") from None
        size = self._file_size()
        if byte_pos > size or next_offset < 0 or byte_pos < 0:
            raise TransportError(
                f"checkpoint {self.checkpoint_path} (byte_pos {byte_pos}) does not match "
                f"{self.log_path} ({size} bytes); was the log reset? use --reset"
            )
        if byte_pos > 0:
            with self.log_path.open("rb") as fh:
                fh.seek(byte_pos - 1)
                if fh.read(1) != b"\n":
                    raise TransportError(
                        f"checkpoint {self.checkpoint_path} does not point to a line start "
                        f"in {self.log_path}; was the log reset? use --reset"
                    )
        self._acked_next = self._read_next = next_offset
        self._acked_pos = self._read_pos = byte_pos

    def _scan(self) -> None:
        """Advance the scan over newly completed lines (counts data lines and eos markers)."""
        if not self.log_path.exists():
            return
        with self.log_path.open("rb") as fh:
            fh.seek(self._scan_pos)
            chunk = fh.read()
        end = chunk.rfind(b"\n")
        if end < 0:
            return
        for line in chunk[: end + 1].splitlines():
            if b'"control"' in line and json.loads(line).get("control") == "eos":
                self._eos_offsets.append(self._scan_lines)
            else:
                self._scan_data += 1
            self._scan_lines += 1
        self._scan_pos += end + 1

    def _write(self, envelope: dict[str, object]) -> None:
        if self._writer is None:
            raise TransportError("publish needs role='producer'")
        line = json.dumps(envelope, ensure_ascii=True) + "\n"
        self._writer.write(line.encode("ascii"))
        self._writer.flush()
        self._scan_pos += len(line)
        self._scan_lines += 1

    def _read_available(self, limit: int) -> list[Message]:
        if limit <= 0 or not self.log_path.exists():
            return []
        if self._reader is None:
            self._reader = self.log_path.open("rb")
        self._reader.seek(self._read_pos)
        out: list[Message] = []
        while len(out) < limit:
            line = self._reader.readline()
            if not line.endswith(b"\n"):  # nothing, or a line still being written
                break
            env = json.loads(line)
            offset = int(env.get("offset", self._read_next))
            if offset != self._read_next:
                raise TransportError(
                    f"{self.log_path}: expected offset {self._read_next}, found {offset}"
                )
            self._read_pos += len(line)
            self._ends[offset] = self._read_pos
            self._read_next += 1
            control = env.get("control")
            out.append(
                Message(
                    offset=offset,
                    published_at=str(env.get("published_at", "")),
                    value=None if control else env.get("value"),
                    control=control,
                    count=int(env["count"]) if control == "eos" else None,
                )
            )
        return out

    # -- interface -----------------------------------------------------------------

    def publish(self, value: str) -> int:
        offset = self._scan_lines
        self._write({"offset": offset, "published_at": now_iso(), "value": value})
        self._scan_data += 1
        return offset

    def publish_eos(self, count: int) -> None:
        offset = self._scan_lines
        self._write(
            {"offset": offset, "published_at": now_iso(), "control": "eos", "count": int(count)}
        )
        self._eos_offsets.append(offset)

    def consume(self, max_messages: int, timeout_s: float) -> list[Message]:
        if self.role != "consumer":
            raise TransportError("consume needs role='consumer'")
        deadline = time.monotonic() + max(0.0, timeout_s)
        out: list[Message] = []
        while True:
            out += self._read_available(max_messages - len(out))
            if len(out) >= max_messages or (out and out[-1].control == "eos"):
                return out
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return out
            time.sleep(min(POLL_INTERVAL_S, remaining))

    def ack(self, offset: int) -> None:
        if self.role != "consumer":
            raise TransportError("ack needs role='consumer'")
        if offset < self._acked_next:
            return  # already acked
        if offset not in self._ends:
            raise TransportError(f"cannot ack offset {offset}: it was not delivered")
        self._acked_next, self._acked_pos = offset + 1, self._ends[offset]
        for done in [o for o in self._ends if o <= offset]:
            del self._ends[done]
        write_json_atomic(
            self.checkpoint_path, {"next_offset": self._acked_next, "byte_pos": self._acked_pos}
        )

    def lag(self) -> int:
        self._scan()
        acked_next = self._acked_next
        if self.role == "producer" and self.checkpoint_path.exists():
            try:
                cp = json.loads(self.checkpoint_path.read_text(encoding="utf-8"))
                acked_next = int(cp["next_offset"])
            except (OSError, ValueError, KeyError, TypeError):
                acked_next = 0
        acked_eos = sum(1 for o in self._eos_offsets if o < acked_next)
        acked_data = min(acked_next, self._scan_lines) - acked_eos
        return max(0, self._scan_data - acked_data)

    def is_drained(self) -> bool:
        self._scan()
        if not self._eos_offsets or self.lag() != 0:
            return False
        acked_next = self._acked_next
        if self.role == "producer":
            acked_next = self._checkpoint_next()
        return any(o < acked_next for o in self._eos_offsets)

    def _checkpoint_next(self) -> int:
        try:
            return int(json.loads(self.checkpoint_path.read_text(encoding="utf-8"))["next_offset"])
        except (OSError, ValueError, KeyError, TypeError):
            return 0

    def close(self) -> None:
        for fh in (self._writer, self._reader):
            if fh is not None:
                fh.close()
        self._writer = self._reader = None


def get_transport(
    name: str, output_dir: str | Path, role: str, settings: Settings | None = None
) -> Transport:
    """Transport by name (``config.TRANSPORTS``); ``role`` is "producer" or "consumer".

    ``redis`` needs ``settings`` (URL, stream key, group, consumer, ...).
    """
    if name == "local":
        return LocalLogTransport(output_dir, role)
    if name == "redis":
        if settings is None:
            raise ValueError("the redis transport needs settings")
        if role not in ROLES:
            raise ValueError(f"unknown role {role!r}; expected one of {ROLES}")
        RedisStreamTransport = _redis_module().RedisStreamTransport

        return RedisStreamTransport(settings, role)
    raise ValueError(f"unsupported transport {name!r}")


def _redis_module() -> Any:
    """``vigil.transport_redis``, imported on first use (it needs the ``redis`` package)."""
    try:
        from vigil import transport_redis
    except ImportError as exc:
        raise TransportError(
            f"the redis transport needs the redis package ({exc}); run with "
            "'uv run --extra redis ...' or 'pip install redis==8.2.0'"
        ) from None
    return transport_redis


def reset_stream(settings: Settings) -> None:
    """Delete the stream: local = log + checkpoint; redis = the stream key and its eos key
    (which also deletes the consumer group)."""
    if settings.transport == "redis":
        _redis_module().reset_redis_stream(settings)
        return
    for path in (settings.paths.log, settings.paths.checkpoint):
        path.unlink(missing_ok=True)
