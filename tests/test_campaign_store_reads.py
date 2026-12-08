"""Tests for decoupled non-blocking read connections on CampaignStore."""
from __future__ import annotations

import threading
import time
from pathlib import Path

from kalos.campaigns.campaign import CampaignStore


def test_concurrent_reads_do_not_block_on_write_lock(tmp_path: Path) -> None:
    store = CampaignStore(tmp_path)
    cid = store.create_campaign(tenant="acme", name="read-concurrency")["id"]
    entered = threading.Event()
    release = threading.Event()
    read_result: list[str] = []
    read_errors: list[BaseException] = []

    def _writer_holding_lock() -> None:
        with store._txn(write=True):
            entered.set()
            release.wait(timeout=2.0)

    def _reader() -> None:
        try:
            got = store.list_campaigns(tenant="acme")
            read_result.extend(c["id"] for c in got)
        except BaseException as exc:  # pragma: no cover
            read_errors.append(exc)

    writer = threading.Thread(target=_writer_holding_lock)
    writer.start()
    assert entered.wait(timeout=2.0)
    try:
        t0 = time.monotonic()
        reader = threading.Thread(target=_reader)
        reader.start()
        reader.join(timeout=1.0)
        elapsed = time.monotonic() - t0
        assert not reader.is_alive(), "reader blocked behind writer lock"
        assert elapsed < 0.8
    finally:
        release.set()
        writer.join(timeout=2.0)

    assert not read_errors
    assert read_result == [cid]
    store.close()
    assert store._read_conns == []
