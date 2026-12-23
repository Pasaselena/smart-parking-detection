import time

import cv2
import pytest

import dashboard
from conftest import HEIGHT, WIDTH, make_frame

STATUS_KEYS = {"running", "error", "total", "free", "full", "fps",
               "processing_ms", "method", "updated_at", "spots"}


def wait_until(check, seconds=5.0):
    """Poll until check() is true; fail the test after a few seconds."""
    end = time.time() + seconds
    while time.time() < end:
        if check():
            return
        time.sleep(0.02)
    pytest.fail("the worker did not reach the expected state in time")


@pytest.fixture
def sample_video(tmp_path):
    """A one-second video: bay 1 has a car."""
    path = tmp_path / "small.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"),
                             25, (WIDTH, HEIGHT))
    for _ in range(25):
        writer.write(make_frame(cars=[0]))
    writer.release()
    return path


def test_page(spots):
    client = dashboard.create_app(
        dashboard.ParkingWorker("none.mp4", spots)).test_client()
    response = client.get("/")
    html = response.get_data(as_text=True)
    assert response.status_code == 200
    assert 'lang="tr"' in html
    assert "DOLU" in html and "BOŞ" in html
    assert "http://" not in html and "https://" not in html   # no CDN


def test_status_before_the_first_frame(spots):
    worker = dashboard.ParkingWorker("none.mp4", spots, "classic")
    response = dashboard.create_app(worker).test_client().get("/api/status")
    status = response.get_json()
    assert response.status_code == 200
    assert set(status) == STATUS_KEYS
    assert status["running"] is False and status["error"] is None
    assert status["total"] == 3 and status["spots"] == []
    assert status["method"] == "classic"


def test_video_stream_sends_a_jpeg_at_once(spots):
    worker = dashboard.ParkingWorker("none.mp4", spots)   # never started
    response = dashboard.create_app(worker).test_client().get("/video")
    assert response.status_code == 200
    assert response.mimetype == "multipart/x-mixed-replace"
    start = time.time()
    part = next(response.response)
    response.close()
    assert time.time() - start < 0.5
    assert part.startswith(b"--frame\r\nContent-Type: image/jpeg\r\n")
    assert b"\xff\xd8" in part[:120]          # JPEG start marker


def test_stream_does_not_wait_forever(spots):
    worker = dashboard.ParkingWorker("none.mp4", spots)
    frame_id, jpeg = worker.wait_for_jpeg(worker.frame_id, timeout=0.05)
    assert frame_id == worker.frame_id and jpeg.startswith(b"\xff\xd8")


def test_worker_processes_a_file_and_loops(spots, sample_video):
    worker = dashboard.ParkingWorker(str(sample_video), spots, "dynamic", 1)
    worker.start()
    try:
        # More frames than the file has: it must have started again
        wait_until(lambda: worker.frame_id > 30)
        status = dashboard.create_app(worker).test_client() \
            .get("/api/status").get_json()
    finally:
        worker.stop()
    assert not worker.thread.is_alive()
    assert status["running"] is True and status["error"] is None
    assert (status["total"], status["free"], status["full"]) == (3, 2, 1)
    assert status["spots"][0]["id"] == 1 and status["spots"][0]["full"] is True
    assert status["spots"][1]["full"] is False
    assert status["fps"] > 0 and status["processing_ms"] > 0
    assert status["updated_at"]


def test_missing_source_becomes_an_error_and_is_retried(
        spots, tmp_path, monkeypatch, sample_video):
    monkeypatch.setattr(dashboard, "RETRY_SECONDS", 0.05)
    source = tmp_path / "later.avi"
    worker = dashboard.ParkingWorker(str(source), spots)
    worker.start()
    try:
        wait_until(lambda: worker.get_status()["error"])
        status = worker.get_status()
        assert status["running"] is False
        assert "Could not open video source" in status["error"]
        assert worker.thread.is_alive()             # still trying

        # The file appears: the worker recovers without a restart
        source.write_bytes(sample_video.read_bytes())
        wait_until(lambda: worker.get_status()["running"])
        assert worker.get_status()["error"] is None
    finally:
        worker.stop()


def test_unexpected_error_is_shown_in_the_status(spots, sample_video,
                                                 monkeypatch):
    monkeypatch.setattr(dashboard, "RETRY_SECONDS", 0.05)
    # Bay 3 does not fit in the frame of this video
    far = spots[:2] + [[[900, 10], [950, 10], [950, 60], [900, 60]]]
    worker = dashboard.ParkingWorker(str(sample_video), far)
    worker.start()
    try:
        wait_until(lambda: worker.get_status()["error"])
        assert "Bay 3 lies outside" in worker.get_status()["error"]
        assert worker.thread.is_alive()
    finally:
        worker.stop()
