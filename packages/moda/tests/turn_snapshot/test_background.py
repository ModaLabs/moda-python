"""The order in which waiting jobs are sent."""

import threading
import time

import pytest

from moda.turn_snapshot import _upload


@pytest.fixture
def background(monkeypatch):
    monkeypatch.setattr(_upload, "WORKERS", 1)
    return _upload.Background()


def hold(background):
    """Keep the only worker busy until the returned event is set."""
    started, release = threading.Event(), threading.Event()
    assert background.submit(lambda: (started.set(), release.wait(10)), 0)
    assert started.wait(10)
    return release


def test_newer_captures_do_not_hold_up_files(background):
    order = []
    release = hold(background)
    for name in ("file-1", "file-2"):
        background.submit(lambda name=name: order.append(name), 0)
    for name in ("capture-1", "capture-2", "capture-3"):
        background.submit(lambda name=name: order.append(name), 0, urgent=True)
    release.set()
    assert background.flush(10)
    assert order == ["capture-1", "file-1", "capture-2", "file-2", "capture-3"]


def test_a_flush_does_not_wait_for_a_newer_capture(background):
    release, capture = hold(background), threading.Event()
    background.submit(lambda: None, 0)
    flushed = []
    waiting = threading.Thread(target=lambda: flushed.append(background.flush(10)))
    waiting.start()
    while not background._flush_to:
        time.sleep(0.001)
    background.submit(lambda: capture.wait(10), 0, urgent=True)
    release.set()
    waiting.join(5)
    try:
        assert flushed == [True]
    finally:
        capture.set()
        assert background.flush(10)
