"""Create a simple synthetic parking-lot video for testing.

It draws a top-down car park with 7 bays. Cars arrive and leave over time,
and the brightness changes slowly (like clouds) so the later weeks have
something realistic to deal with.

Usage (from the project root):
    python scripts/make_sample_video.py
It writes data/sample_parking.mp4, data/parking_spots.json and
data/ground_truth.json (when each bay is really occupied; used by evaluate.py).
If parking_spots.json already holds different spots (for example the ones you
marked by hand), it is first copied to data/parking_spots.backup.json.
Replace the video with your own + select_spots.py when you have real footage.
"""

import json
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import config  # noqa: E402
from src.spots import load_spots, save_spots  # noqa: E402

WIDTH, HEIGHT = 960, 540
FPS = 25
SECONDS = 12
BAY_W, BAY_H = 110, 200
TOP = 170
LEFT = 70
GAP = 10  # space between bays

# For each bay: (time it becomes occupied, time it becomes free) in seconds
SCHEDULE = [(0, 7), (3, 99), (0, 99), (-1, -1), (5, 10), (0, 4), (8, 99)]


def bay_rect(i):
    x1 = LEFT + i * (BAY_W + GAP)
    return x1, TOP, x1 + BAY_W, TOP + BAY_H


def draw_background(rng):
    # Asphalt: grey with a little random noise (texture)
    img = np.full((HEIGHT, WIDTH, 3), 85, dtype=np.uint8)
    noise = rng.integers(-12, 12, size=(HEIGHT, WIDTH, 1))
    img = np.clip(img.astype(int) + noise, 0, 255).astype(np.uint8)
    for i in range(7):
        x1, y1, x2, y2 = bay_rect(i)
        cv2.rectangle(img, (x1, y1), (x2, y2), (235, 235, 235), 3)
    cv2.putText(img, "SAMPLE PARKING LOT", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (230, 230, 230), 2)
    return img


def draw_car(img, i, color):
    x1, y1, x2, y2 = bay_rect(i)
    cx1, cy1, cx2, cy2 = x1 + 18, y1 + 20, x2 - 18, y2 - 20
    cv2.rectangle(img, (cx1, cy1), (cx2, cy2), color, -1)               # body
    cv2.rectangle(img, (cx1 + 8, cy1 + 25), (cx2 - 8, cy1 + 60),
                  (40, 40, 40), -1)                                     # windscreen
    cv2.rectangle(img, (cx1 + 8, cy2 - 45), (cx2 - 8, cy2 - 15),
                  (40, 40, 40), -1)                                     # rear window
    cv2.rectangle(img, (cx1, cy1), (cx2, cy2), (20, 20, 20), 2)         # outline


def sample_spots():
    """Spot corners, clockwise from top-left, slightly inside the white lines."""
    spots = []
    for i in range(7):
        x1, y1, x2, y2 = bay_rect(i)
        spots.append([[x1 + 4, y1 + 4], [x2 - 4, y1 + 4],
                      [x2 - 4, y2 - 4], [x1 + 4, y2 - 4]])
    return spots


def ground_truth():
    """The correct answer for every bay: when it is occupied, in seconds.

    Each interval is [start, end): occupied from start, free again at end.
    """
    truth = {"fps": FPS, "spots": []}
    for i, (start, end) in enumerate(SCHEDULE):
        occupied = []
        if end > start:
            occupied.append([start, min(end, SECONDS)])   # video ends at SECONDS
        truth["spots"].append({"id": i + 1, "occupied": occupied})
    return truth


def save_truth(truth, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(truth, indent=2))


def backup_spots(path, new_spots):
    """Keep a copy of an existing spots file before it is replaced.

    Nothing happens if there is no file or it already holds new_spots.
    An earlier backup is never overwritten. Returns the backup path or None.
    """
    path = Path(path)
    if not path.exists():
        return None
    try:
        if load_spots(path) == new_spots:
            return None
    except (ValueError, KeyError, TypeError):
        pass    # unreadable file: keep a copy anyway
    backup = path.with_name(f"{path.stem}.backup{path.suffix}")
    number = 2
    while backup.exists():
        backup = path.with_name(f"{path.stem}.backup{number}{path.suffix}")
        number = number + 1
    shutil.copy2(path, backup)
    return backup


def main():
    rng = np.random.default_rng(42)
    background = draw_background(rng)
    car_colors = [(40, 40, 200), (200, 120, 30), (30, 160, 30),
                  (180, 180, 180), (20, 20, 20), (0, 200, 220), (150, 50, 150)]

    out_path = config.DEFAULT_VIDEO
    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"),
                             FPS, (WIDTH, HEIGHT))

    total = FPS * SECONDS
    for f in range(total):
        t = f / FPS
        frame = background.copy()
        for i, (start, end) in enumerate(SCHEDULE):
            if start <= t < end:
                draw_car(frame, i, car_colors[i])
        # Slowly changing brightness (simulates clouds / sunlight)
        gain = 1.0 + 0.25 * np.sin(2 * np.pi * t / SECONDS)
        frame = cv2.convertScaleAbs(frame, alpha=gain, beta=0)
        writer.write(frame)
    writer.release()

    spots = sample_spots()
    backup = backup_spots(config.DEFAULT_SPOTS_FILE, spots)
    if backup:
        print(f"Existing spots were different; copied them to {backup}")
    save_spots(spots, config.DEFAULT_SPOTS_FILE)
    save_truth(ground_truth(), config.DEFAULT_TRUTH_FILE)

    print(f"Video: {out_path} ({total} frames)")
    print(f"Spots: {config.DEFAULT_SPOTS_FILE} ({len(spots)} spots)")
    print(f"Truth: {config.DEFAULT_TRUTH_FILE}")


if __name__ == "__main__":
    main()
