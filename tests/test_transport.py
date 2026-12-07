"""Tests for the local log transport."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from vigil.transport import LocalLogTransport, TransportError, get_transport


def _publish(out: Path, values: list[str], eos: bool = True) -> None:
    producer = get_transport("local", out, "producer")
    for v in values:
        producer.publish(v)
    if eos:
        producer.publish_eos(len(values))
    producer.close()


def test_publish_consume_ack_lag(tmp_path: Path) -> None:
    producer = LocalLogTransport(tmp_path, "producer")
    assert [producer.publish(f"m{i}") for i in range(5)] == [0, 1, 2, 3, 4]
    producer.publish_eos(5)

    lines = (tmp_path / "stream" / "log.jsonl").read_text(encoding="utf-8").splitlines()
    assert json.loads(lines[0])["value"] == "m0"
    assert json.loads(lines[-1]) | {"published_at": ""} == {
        "offset": 5,
        "published_at": "",
        "control": "eos",
        "count": 5,
    }

    consumer = LocalLogTransport(tmp_path, "consumer")
    assert consumer.lag() == 5 and producer.lag() == 5
    batch = consumer.consume(3, 0.0)
    assert [(m.offset, m.value, m.control) for m in batch] == [
        (0, "m0", None),
        (1, "m1", None),
        (2, "m2", None),
    ]
    consumer.ack(2)
    assert consumer.lag() == 2 and producer.lag() == 2
    rest = consumer.consume(10, 0.0)  # stops at the eos marker
    assert [m.offset for m in rest] == [3, 4, 5]
    assert rest[-1].control == "eos" and rest[-1].count == 5 and rest[-1].value is None
    consumer.ack(4)
    assert consumer.lag() == 0
    assert json.loads((tmp_path / "stream" / "checkpoint.json").read_text()) == {
        "next_offset": 5,
        "byte_pos": sum(len(ln) + 1 for ln in lines[:5]),
    }
    consumer.close()
    producer.close()


def test_value_may_be_anything(tmp_path: Path) -> None:
    weird = ["not json {", '{"a": "\\u00e9\\n"}', "line\nbreak", ""]
    _publish(tmp_path, weird)
    consumer = LocalLogTransport(tmp_path, "consumer")
    assert [m.value for m in consumer.consume(10, 0.0)][:4] == weird


def test_partial_line_not_consumed_until_complete(tmp_path: Path) -> None:
    _publish(tmp_path, ["a"], eos=False)
    log = tmp_path / "stream" / "log.jsonl"
    line = json.dumps({"offset": 1, "published_at": "2026-01-01T00:00:00.000Z", "value": "b"})
    with log.open("ab") as fh:
        fh.write(line[:10].encode())
    consumer = LocalLogTransport(tmp_path, "consumer")
    assert [m.value for m in consumer.consume(10, 0.05)] == ["a"]
    assert consumer.consume(10, 0.05) == []
    with log.open("ab") as fh:
        fh.write((line[10:] + "\n").encode())
    assert [(m.offset, m.value) for m in consumer.consume(10, 0.05)] == [(1, "b")]
    consumer.close()


def test_restart_redelivers_exactly_unacked(tmp_path: Path) -> None:
    _publish(tmp_path, [f"m{i}" for i in range(10)])
    first = LocalLogTransport(tmp_path, "consumer")
    assert len(first.consume(4, 0.0)) == 4
    first.ack(3)
    assert [m.offset for m in first.consume(3, 0.0)] == [4, 5, 6]  # delivered, never acked
    first.close()  # "crash"

    second = LocalLogTransport(tmp_path, "consumer")
    assert second.lag() == 6
    again = second.consume(100, 0.0)
    assert [m.value for m in again] == [f"m{i}" for i in range(4, 10)] + [None]
    second.close()


def test_consume_waits_for_new_messages(tmp_path: Path) -> None:
    consumer = LocalLogTransport(tmp_path, "consumer")  # log does not exist yet
    assert consumer.consume(5, 0.05) == []
    _publish(tmp_path, ["x", "y"], eos=False)
    assert [m.value for m in consumer.consume(5, 0.05)] == ["x", "y"]
    consumer.close()


def test_ack_rules(tmp_path: Path) -> None:
    _publish(tmp_path, ["a", "b"])
    consumer = LocalLogTransport(tmp_path, "consumer")
    with pytest.raises(TransportError, match="not delivered"):
        consumer.ack(0)
    consumer.consume(1, 0.0)
    consumer.ack(0)
    consumer.ack(0)  # acking again is a no-op
    consumer.close()


def test_stale_checkpoint_is_detected(tmp_path: Path) -> None:
    _publish(tmp_path, [f"m{i}" for i in range(5)])
    consumer = LocalLogTransport(tmp_path, "consumer")
    consumer.consume(5, 0.0)
    consumer.ack(4)
    consumer.close()
    (tmp_path / "stream" / "log.jsonl").write_text("", encoding="utf-8")  # log replaced
    with pytest.raises(TransportError, match="use --reset"):
        LocalLogTransport(tmp_path, "consumer")


def test_producer_continues_offsets(tmp_path: Path) -> None:
    _publish(tmp_path, ["a", "b"], eos=False)
    producer = LocalLogTransport(tmp_path, "producer")
    assert producer.publish("c") == 2
    producer.close()


def test_factory_rejects_unknown(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="unsupported transport"):
        get_transport("kafka", tmp_path, "consumer")
    with pytest.raises(ValueError, match="unknown role"):
        get_transport("local", tmp_path, "observer")
