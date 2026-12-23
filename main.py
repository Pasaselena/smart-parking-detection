"""Play the video and show which parking bays are FREE or FULL.

Every frame goes through the detector (src/detector.py): pre-processing,
white pixel count per bay, decision and smoothing. The result is drawn on
the frame (green = FREE, red = FULL).

Usage:
    python main.py
    python main.py --source my_video.mp4 --loop
    python main.py --method classic --smoothing 1   # Week 3 behaviour
    python main.py --headless                       # no window (e.g. Pi without a screen)
    python main.py --snapshot outputs/result.png    # save one frame, no window
"""

import argparse
import sys
import time
from pathlib import Path

import cv2

from src import config
from src.detector import OccupancyDetector, count_free, draw_results
from src.spots import load_spots
from src.video_source import get_first_frame, get_fps, open_source, read_frames


WINDOW = "Smart Parking"


def save_snapshot(source, detector, out_path):
    """Save the first frame with its FREE / FULL result."""
    frame = get_first_frame(source)
    results = detector.update(frame)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), draw_results(frame, detector.spots, results))
    print(f"Snapshot saved to {out_path}")


def print_summary(proc_times, results):
    """Timing of the processing and the state of every bay at the end."""
    if not proc_times:
        print("No frames were processed.")
        return
    avg_ms = 1000 * sum(proc_times) / len(proc_times)
    print(f"Frames processed: {len(proc_times)}")
    print(f"Average processing time: {avg_ms:.1f} ms per frame")
    print(f"Max possible FPS: {1000 / avg_ms:.0f}")
    states = ["FULL" if r["full"] else "FREE" for r in results]
    print("Final status: " + "  ".join(
        f"{r['id']}:{state}" for r, state in zip(results, states)))
    print(f"Free: {count_free(results)}/{len(results)}")


def run(source, detector, loop, headless=False):
    cap = open_source(source)
    delay_ms = int(1000 / get_fps(cap))   # play at the video's real speed
    prev = time.perf_counter()
    proc_times = []
    results = []

    try:
        for frame in read_frames(cap, loop=loop):
            # Only the detection is timed, not the drawing or the window
            start = time.perf_counter()
            results = detector.update(frame)
            proc = time.perf_counter() - start
            proc_times.append(proc)

            if headless:
                continue

            # Measured display speed (FPS) - becomes important on Raspberry Pi
            now = time.perf_counter()
            fps = 1.0 / max(now - prev, 1e-6)
            prev = now

            cv2.imshow(WINDOW, draw_results(frame, detector.spots, results, fps))
            cv2.imshow("Processed", detector.binary)
            # The processing already used part of the frame time
            wait_ms = max(1, delay_ms - int(1000 * proc))
            key = cv2.waitKey(wait_ms) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("p"):        # pause until any key
                cv2.waitKey(0)
    except KeyboardInterrupt:      # Ctrl+C, e.g. to stop a headless camera run
        print("Stopped by the user.")
    finally:
        cap.release()
        if not headless:
            cv2.destroyAllWindows()

    print_summary(proc_times, results)


def main():
    parser = argparse.ArgumentParser(description="Smart Parking viewer")
    parser.add_argument("--source", default=str(config.DEFAULT_VIDEO),
                        help="video file or camera index")
    parser.add_argument("--spots", default=str(config.DEFAULT_SPOTS_FILE),
                        help="parking spots JSON")
    parser.add_argument("--loop", action="store_true",
                        help="restart the video when it ends")
    parser.add_argument("--snapshot", metavar="PNG",
                        help="save the first frame with its result and exit")
    parser.add_argument("--method", choices=config.METHODS,
                        default=config.DEFAULT_METHOD,
                        help="classic = fixed threshold (Week 3), "
                             "dynamic = follows the light (Week 5)")
    parser.add_argument("--smoothing", type=int, metavar="N",
                        default=config.SMOOTHING_FRAMES,
                        help="frames in a row needed to change a bay's "
                             "state (1 = off)")
    parser.add_argument("--headless", action="store_true",
                        help="no window: process the source to its end and "
                             "print the timing summary and final status")
    args = parser.parse_args()

    if args.headless and args.loop:
        print("Note: --loop is ignored with --headless (it would never end).")
        args.loop = False

    # Expected problems (missing file, wrong spots) end with a short message
    try:
        spots = load_spots(args.spots)
        print(f"Loaded {len(spots)} parking spots.")
        detector = OccupancyDetector(spots, args.method, args.smoothing)
        if args.snapshot:
            save_snapshot(args.source, detector, args.snapshot)
        else:
            run(args.source, detector, args.loop, args.headless)
    except (OSError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    except (KeyError, TypeError) as error:
        print(f"Error: {args.spots} is not a valid spots file ({error!r}).",
              file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
