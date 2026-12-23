"""Live web dashboard (Week 6).

A background thread reads the video, runs the detector and keeps the newest
picture and status. The web page shows them:
    /            the page
    /video       live picture (MJPEG stream)
    /api/status  current state as JSON

Usage:
    python dashboard.py                      # then open http://127.0.0.1:5000
    python dashboard.py --source 0           # camera
    python dashboard.py --host 0.0.0.0       # reachable from the local network
"""

import argparse
import sys
import threading
import time
from datetime import datetime

import cv2
import numpy as np
from flask import Flask, Response, jsonify, render_template

from src import config
from src.detector import OccupancyDetector, count_free, draw_results
from src.spots import load_spots
from src.video_source import get_fps, open_source

RETRY_SECONDS = 2      # wait this long before opening a failed source again
JPEG_QUALITY = 80
STREAM_TIMEOUT = 1.0   # the stream repeats the last picture after this wait


def to_jpeg(image):
    ok, data = cv2.imencode(".jpg", image,
                            [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
    if not ok:
        raise ValueError("Could not encode the frame as JPEG.")
    return data.tobytes()


def message_image(text):
    """A dark picture with one line of text (shown when there is no video)."""
    image = np.full((360, 640, 3), 40, dtype=np.uint8)
    cv2.putText(image, text[:60], (20, 185), cv2.FONT_HERSHEY_SIMPLEX,
                0.6, config.COLOR_TEXT, 1)
    return image


class ParkingWorker:
    """Processes the video in a background thread and keeps the latest result."""

    def __init__(self, source, spots, method=config.DEFAULT_METHOD,
                 smoothing_frames=config.SMOOTHING_FRAMES):
        self.source = source
        self.spots = spots
        self.method = method
        self.smoothing_frames = smoothing_frames
        # A camera is a number ("0"); everything else is a file that loops
        self.is_file = not (isinstance(source, int) or str(source).isdigit())

        # Shared between the worker thread and the web requests.
        # Always use "with self.changed:" before touching them.
        self.changed = threading.Condition()
        self.jpeg = to_jpeg(message_image("Starting..."))
        self.frame_id = 0
        self.status = {
            "running": False, "error": None,
            "total": len(spots), "free": 0, "full": 0,
            "fps": 0.0, "processing_ms": 0.0,
            "method": method, "updated_at": None, "spots": [],
        }
        self.stop_event = threading.Event()
        self.thread = None

    # ----- called by the web requests -----

    def get_status(self):
        with self.changed:
            return dict(self.status)

    def wait_for_jpeg(self, last_id, timeout=STREAM_TIMEOUT):
        """Wait for a picture newer than last_id (but never longer than timeout).

        Returns (frame_id, jpeg). After a timeout it is the old picture again.
        """
        with self.changed:
            self.changed.wait_for(lambda: self.frame_id != last_id, timeout)
            return self.frame_id, self.jpeg

    # ----- worker thread -----

    def start(self):
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()

    def stop(self):
        self.stop_event.set()
        if self.thread:
            self.thread.join(timeout=5)

    def run(self):
        """Keep the source playing; after any error show it and try again."""
        while not self.stop_event.is_set():
            try:
                self.play_source()
            except Exception as error:   # the thread must never die silently
                self.set_error(f"{type(error).__name__}: {error}")
            self.stop_event.wait(RETRY_SECONDS)

    def play_source(self):
        """Open the source and process its frames until it fails or we stop."""
        cap = open_source(self.source)
        try:
            detector = OccupancyDetector(self.spots, self.method,
                                         self.smoothing_frames)
            interval = 1.0 / get_fps(cap)
            next_time = time.perf_counter()
            window_start = time.perf_counter()
            window_frames = 0
            window_proc = 0.0
            fps = 0.0
            proc_ms = 0.0
            frames_read = 0

            while not self.stop_event.is_set():
                ok, frame = cap.read()
                if not ok:
                    if self.is_file and frames_read > 0:
                        # End of the file: start again from the first frame
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        frames_read = 0
                        continue
                    raise IOError(
                        f"Could not read a frame from: {self.source}")
                frames_read += 1

                start = time.perf_counter()
                results = detector.update(frame)
                window_proc += time.perf_counter() - start
                window_frames += 1

                # Real loop speed, measured over about one second
                elapsed = time.perf_counter() - window_start
                if elapsed >= 1.0 or fps == 0.0:
                    proc_ms = 1000 * window_proc / window_frames
                if elapsed >= 1.0:
                    fps = window_frames / elapsed
                    window_start = time.perf_counter()
                    window_frames = 0
                    window_proc = 0.0

                self.publish(frame, results, fps, proc_ms)

                # A file is played at its real speed; a camera sets its own
                if self.is_file:
                    next_time += interval
                    pause = next_time - time.perf_counter()
                    if pause > 0:
                        self.stop_event.wait(pause)
                    else:
                        next_time = time.perf_counter()   # we are behind
        finally:
            cap.release()

    def publish(self, frame, results, fps, proc_ms):
        """Store the newest picture and status and wake up the streams."""
        jpeg = to_jpeg(draw_results(frame, self.spots, results))
        free = count_free(results)
        status = {
            "running": True, "error": None,
            "total": len(results), "free": free, "full": len(results) - free,
            "fps": round(fps, 1), "processing_ms": round(proc_ms, 2),
            "method": self.method,
            "updated_at": datetime.now().isoformat(timespec="seconds"),
            "spots": [{"id": r["id"], "full": r["full"],
                       "score": round(float(r["score"]), 4)}
                      for r in results],
        }
        with self.changed:
            self.jpeg = jpeg
            self.frame_id += 1
            self.status = status
            self.changed.notify_all()

    def set_error(self, message):
        """Show an error in the status and in the picture."""
        print(f"Worker error: {message}", file=sys.stderr)
        jpeg = to_jpeg(message_image("No video: " + message))
        with self.changed:
            self.jpeg = jpeg
            self.frame_id += 1
            self.status = dict(self.status, running=False, error=message,
                               fps=0.0)
            self.changed.notify_all()


def create_app(worker):
    """Build the Flask app around a worker (tests pass their own worker)."""
    app = Flask(__name__)

    @app.route("/")
    def index():
        return render_template("dashboard.html")

    @app.route("/api/status")
    def api_status():
        response = jsonify(worker.get_status())
        response.headers["Cache-Control"] = "no-store"
        return response

    @app.route("/video")
    def video():
        def stream():
            last_id = -1
            while True:
                last_id, jpeg = worker.wait_for_jpeg(last_id)
                yield (b"--frame\r\n"
                       b"Content-Type: image/jpeg\r\n"
                       b"Content-Length: " + str(len(jpeg)).encode() +
                       b"\r\n\r\n" + jpeg + b"\r\n")

        return Response(stream(),
                        mimetype="multipart/x-mixed-replace; boundary=frame",
                        headers={"Cache-Control": "no-store"})

    return app


def main():
    parser = argparse.ArgumentParser(description="Smart Parking dashboard")
    parser.add_argument("--source", default=str(config.DEFAULT_VIDEO),
                        help="video file (loops) or camera index")
    parser.add_argument("--spots", default=str(config.DEFAULT_SPOTS_FILE),
                        help="parking spots JSON")
    parser.add_argument("--method", choices=config.METHODS,
                        default=config.DEFAULT_METHOD,
                        help="classic = fixed threshold, "
                             "dynamic = follows the light")
    parser.add_argument("--smoothing", type=int, metavar="N",
                        default=config.SMOOTHING_FRAMES,
                        help="frames in a row needed to change a bay's "
                             "state (1 = off)")
    parser.add_argument("--host", default="127.0.0.1",
                        help="address to listen on. The default is only this "
                             "computer; 0.0.0.0 exposes the dashboard to the "
                             "whole local network without any login")
    parser.add_argument("--port", type=int, default=5000)
    args = parser.parse_args()

    try:
        spots = load_spots(args.spots)
        # Fails now (not later in the thread) if the options are wrong
        OccupancyDetector(spots, args.method, args.smoothing)
    except (OSError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    except (KeyError, TypeError) as error:
        print(f"Error: {args.spots} is not a valid spots file ({error!r}).",
              file=sys.stderr)
        return 1

    worker = ParkingWorker(args.source, spots, args.method, args.smoothing)
    worker.start()
    print(f"Dashboard: http://{args.host}:{args.port}  (Ctrl+C to stop)")
    create_app(worker).run(host=args.host, port=args.port,
                           threaded=True, debug=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
