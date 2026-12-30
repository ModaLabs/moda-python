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
    deadline = time.monotonic() + 10
    while len(order) < 5 and time.monotonic() < deadline:  # a flush would change the order
        time.sleep(0.001)
    assert order == ["capture-1", "file-1", "capture-2", "file-2", "capture-3"]


def test_a_flush_does_not_wait_for_a_newer_capture(background):
    release, capture = hold(background), threading.Event()
    background.submit(lambda: None, 0)
    flushed = []
    waiting = threading.Thread(target=lambda: flushed.append(background.flush(10)))
    waiting.start()
    while not background._flushes:
        time.sleep(0.001)
    background.submit(lambda: capture.wait(10), 0, urgent=True)
    release.set()
    waiting.join(5)
    try:
        assert flushed == [True]
    finally:
        capture.set()
        assert background.flush(10)


def test_a_flush_goes_before_newer_files_for_a_file_its_capture_adds(background):
    started, release, order = threading.Event(), threading.Event(), []

    def capture():
        started.set()
        release.wait(10)
        background.submit(lambda: order.append("its file"), 0)

    background.submit(capture, 0, urgent=True)
    assert started.wait(10)
    waiting = threading.Thread(target=background.flush, args=(10,))
    waiting.start()
    while not background._flushes:
        time.sleep(0.001)
    background.submit(lambda: order.append("newer file"), 0)
    release.set()
    waiting.join(5)
    assert order[:1] == ["its file"]
    assert background.flush(10)


@pytest.mark.parametrize("later_flush", ["expired", "waiting"])
def test_a_later_flush_does_not_hold_up_an_earlier_one(background, later_flush):
    release, order = hold(background), []
    background.submit(lambda: order.append("file"), 0)
    earlier = threading.Thread(target=background.flush, args=(10,))
    earlier.start()
    while not background._flushes:
        time.sleep(0.001)
    background.submit(lambda: order.append("newer capture"), 0, urgent=True)
    later = threading.Thread(target=background.flush, args=(0.01 if later_flush == "expired" else 10,))
    later.start()
    if later_flush == "expired":
        later.join()
    while len(background._flushes) != (1 if later_flush == "expired" else 2):
        time.sleep(0.001)
    release.set()
    earlier.join(5)
    assert background.flush(10)
    assert order == ["file", "newer capture"]
