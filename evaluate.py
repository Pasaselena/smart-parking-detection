"""Measure how often the detector is right (Week 4).

Every frame of the video is compared with the ground truth file, which says
when each bay is really occupied. "Positive" means FULL, so:
    TP = said FULL, was FULL        FP = said FULL, was FREE (false alarm)
    FN = said FREE, was FULL (missed car)        TN = said FREE, was FREE

Usage:
    python evaluate.py                       # both methods on the sample video
    python evaluate.py --method dynamic --smoothing 1
    python evaluate.py --stress              # also dark / bright / noisy versions
    python evaluate.py --stress --json outputs/evaluation.json
"""

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from src import config
from src.detector import OccupancyDetector
from src.spots import load_spots
from src.video_source import open_source, read_frames

SEED = 42          # the same "random" noise on every run
MAX_WORKERS = 4    # stress scenarios running at the same time


# ---------- ground truth ----------

def load_truth(path=config.DEFAULT_TRUTH_FILE):
    """Load the ground truth JSON written by scripts/make_sample_video.py."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"No ground truth file at {path}. "
            "Run scripts/make_sample_video.py first."
        )
    return json.loads(path.read_text(encoding="utf-8"))


def check_truth(truth, spot_count):
    """The truth file must describe exactly the bays of the spots file."""
    if truth.get("fps", 0) <= 0:
        raise ValueError("Ground truth needs an 'fps' value above 0.")
    truth_ids = sorted(s["id"] for s in truth["spots"])
    spot_ids = list(range(1, spot_count + 1))
    if truth_ids != spot_ids:
        raise ValueError(
            f"Ground truth bay ids {truth_ids} do not match "
            f"the spots file ids {spot_ids}."
        )


def expected_states(truth, frame_count):
    """True / False (FULL / FREE) for every frame and every bay."""
    by_id = {s["id"]: s["occupied"] for s in truth["spots"]}
    table = []
    for f in range(frame_count):
        t = f / truth["fps"]
        table.append([any(start <= t < end for start, end in by_id[i])
                      for i in sorted(by_id)])
    return table


# ---------- metrics ----------

def new_counts():
    return {"tp": 0, "fp": 0, "fn": 0, "tn": 0}


def add_result(counts, predicted, actual):
    """Put one decision into the right box (positive class = FULL)."""
    if predicted and actual:
        counts["tp"] += 1
    elif predicted and not actual:
        counts["fp"] += 1
    elif actual:
        counts["fn"] += 1
    else:
        counts["tn"] += 1


def divide(a, b):
    """a / b, but 0.0 instead of an error when b is 0."""
    return a / b if b else 0.0


def compute_metrics(tp, fp, fn, tn):
    """Accuracy, precision, recall and F1 from the four counts."""
    precision = divide(tp, tp + fp)
    recall = divide(tp, tp + fn)
    return {
        "accuracy": divide(tp + tn, tp + fp + fn + tn),
        "precision": precision,
        "recall": recall,
        "f1": divide(2 * precision * recall, precision + recall),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
    }


# ---------- stress scenarios ----------

def scale(frame, gain):
    return cv2.convertScaleAbs(frame, alpha=gain, beta=0)


def add_noise(frame, rng, sigma, gain=1.0):
    noise = rng.standard_normal(frame.shape, dtype=np.float32) * sigma
    return np.clip(frame * np.float32(gain) + noise, 0, 255).astype(np.uint8)


def shadow_left(frame, gain):
    out = frame.copy()
    half = frame.shape[1] // 2
    out[:, :half] = scale(frame[:, :half], gain)
    return out


# name -> function(frame, rng) that returns the changed frame
SCENARIOS = {
    "normal": lambda frame, rng: frame,
    "35% brightness": lambda frame, rng: scale(frame, 0.35),
    "20% brightness": lambda frame, rng: scale(frame, 0.20),
    "160% brightness": lambda frame, rng: scale(frame, 1.60),
    "noise sigma 20": lambda frame, rng: add_noise(frame, rng, 20),
    "35% brightness + noise sigma 8":
        lambda frame, rng: add_noise(frame, rng, 8, gain=0.35),
    "left half shadowed to 40%": lambda frame, rng: shadow_left(frame, 0.40),
}


# ---------- running ----------

def read_all_frames(source):
    """Decode the whole video once (about 1.5 MB of memory per 960x540 frame)."""
    cap = open_source(source)
    frames = list(read_frames(cap))
    cap.release()
    if not frames:
        raise IOError(f"Could not read a frame from: {source}")
    return frames


def measure_ms(frames, spots, method):
    """Average processing time per frame in milliseconds."""
    detector = OccupancyDetector(spots, method, 1)
    start = time.perf_counter()
    for frame in frames:
        detector.update(frame)
    return 1000 * (time.perf_counter() - start) / len(frames)


def run_scenario(frames, spots, expected, methods, smoothing, name):
    """Run the methods over all frames of one scenario.

    Returns {method: {"raw": metrics, "smoothed": metrics,
                      "per_bay": [{"id", "raw", "smoothed"}, ...]}}
    raw = each frame decided alone, smoothed = the state after debouncing.
    """
    change = SCENARIOS[name]
    rng = np.random.default_rng(SEED)
    detectors = {m: OccupancyDetector(spots, m, smoothing) for m in methods}
    counts = {m: [{"raw": new_counts(), "smoothed": new_counts()}
                  for _ in spots] for m in methods}

    for frame, truth_row in zip(frames, expected):
        changed = change(frame, rng)
        for m in methods:
            for result, actual, bay in zip(detectors[m].update(changed),
                                           truth_row, counts[m]):
                add_result(bay["raw"], result["raw_full"], actual)
                add_result(bay["smoothed"], result["full"], actual)

    return {m: summarize(counts[m]) for m in methods}


def summarize(bay_counts):
    """Turn the per-bay counts into total metrics + per-bay accuracy."""
    summary = {"per_bay": []}
    for kind in ("raw", "smoothed"):
        total = new_counts()
        for bay in bay_counts:
            for key in total:
                total[key] += bay[kind][key]
        summary[kind] = compute_metrics(**total)
    for i, bay in enumerate(bay_counts, start=1):
        summary["per_bay"].append({
            "id": i,
            "raw": compute_metrics(**bay["raw"])["accuracy"],
            "smoothed": compute_metrics(**bay["smoothed"])["accuracy"],
        })
    return summary


def run_all(frames, spots, expected, methods, smoothing, names):
    """Run every scenario; several at once when there is more than one."""
    def job(name):
        return run_scenario(frames, spots, expected, methods, smoothing, name)

    if len(names) == 1:
        return {names[0]: job(names[0])}
    # One OpenCV thread per scenario, otherwise they fight for the CPU cores
    old_threads = cv2.getNumThreads()
    cv2.setNumThreads(1)
    try:
        with ThreadPoolExecutor(min(MAX_WORKERS, len(names))) as pool:
            return dict(zip(names, pool.map(job, names)))
    finally:
        cv2.setNumThreads(old_threads)


# ---------- printing ----------

def pct(value):
    return f"{100 * value:6.2f}%"


def print_method(method, result, ms, smoothing):
    print(f"\n=== {method} ===")
    print(f"{'':<20}{'accuracy':>9}{'precision':>11}{'recall':>9}{'F1':>9}"
          f"{'TP':>7}{'FP':>6}{'FN':>6}{'TN':>6}")
    rows = [("raw (no smoothing)", result["raw"])]
    if smoothing > 1:
        rows.append((f"smoothed (N={smoothing})", result["smoothed"]))
    for label, m in rows:
        print(f"{label:<20}{pct(m['accuracy']):>9}{pct(m['precision']):>11}"
              f"{pct(m['recall']):>9}{pct(m['f1']):>9}"
              f"{m['tp']:>7}{m['fp']:>6}{m['fn']:>6}{m['tn']:>6}")
    print(f"Average processing time: {ms:.2f} ms per frame "
          f"(max {1000 / ms:.0f} FPS)")
    for kind, _ in rows:
        key = kind.split()[0]
        bays = "  ".join(f"{b['id']}:{100 * b[key]:.2f}%"
                         for b in result["per_bay"])
        print(f"Per-bay accuracy, {key:<8}: {bays}")


def print_stress(results, methods, smoothing):
    print(f"\n=== Stress test: accuracy (raw / smoothed N={smoothing}) ===")
    header = f"{'scenario':<32}"
    for m in methods:
        header += f"{m + ' raw':>14}{m + ' smooth':>17}"
    print(header)
    for name, by_method in results.items():
        line = f"{name:<32}"
        for m in methods:
            line += (f"{pct(by_method[m]['raw']['accuracy']):>14}"
                     f"{pct(by_method[m]['smoothed']['accuracy']):>17}")
        print(line)


def main():
    parser = argparse.ArgumentParser(
        description="Compare the detector with the ground truth.")
    parser.add_argument("--source", default=str(config.DEFAULT_VIDEO),
                        help="video file")
    parser.add_argument("--spots", default=str(config.DEFAULT_SPOTS_FILE),
                        help="parking spots JSON")
    parser.add_argument("--truth", default=str(config.DEFAULT_TRUTH_FILE),
                        help="ground truth JSON")
    parser.add_argument("--smoothing", type=int, metavar="N",
                        default=config.SMOOTHING_FRAMES,
                        help="frames in a row needed to change a bay's "
                             "state (1 = off)")
    parser.add_argument("--method", choices=config.METHODS + ("both",),
                        default="both", help="which method to evaluate")
    parser.add_argument("--stress", action="store_true",
                        help="also test darker, brighter, noisy and "
                             "shadowed versions of the video")
    parser.add_argument("--json", metavar="PATH",
                        help="also save all results to this JSON file")
    args = parser.parse_args()
    methods = list(config.METHODS) if args.method == "both" else [args.method]

    try:
        if args.smoothing < 1:
            raise ValueError("--smoothing must be 1 or more.")
        spots = load_spots(args.spots)
        truth = load_truth(args.truth)
        check_truth(truth, len(spots))
        frames = read_all_frames(args.source)
        expected = expected_states(truth, len(frames))
        print(f"{len(frames)} frames, {len(spots)} bays, "
              f"{len(frames) * len(spots)} decisions per run.")

        # Timing first and alone, so the parallel runs cannot disturb it
        ms = {m: measure_ms(frames, spots, m) for m in methods}
        names = list(SCENARIOS) if args.stress else ["normal"]
        results = run_all(frames, spots, expected, methods,
                          args.smoothing, names)
    except (OSError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    except (KeyError, TypeError) as error:
        print(f"Error: spots or ground truth file is not valid ({error!r}).",
              file=sys.stderr)
        return 1

    for m in methods:
        print_method(m, results["normal"][m], ms[m], args.smoothing)
    if args.stress:
        print_stress(results, methods, args.smoothing)

    if args.json:
        out_path = Path(args.json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        report = {"source": str(args.source), "frames": len(frames),
                  "bays": len(spots), "smoothing": args.smoothing,
                  "ms_per_frame": ms, "scenarios": results}
        with open(out_path, "w", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(report, indent=2))
        print(f"\nResults saved to {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
