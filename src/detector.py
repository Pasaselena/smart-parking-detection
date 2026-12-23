"""Occupancy detector: one object that turns a frame into FREE / FULL results.

It is used by main.py, evaluate.py and dashboard.py, so the three programs
always decide in exactly the same way.
"""

import cv2
import numpy as np

from src import config
from src.occupancy import is_full
from src.preprocess import process_frame
from src.spots import spot_center, spot_mask


def inset_mask(mask, inset=config.ROI_INSET):
    """Shrink a bay mask so the painted border lines fall outside it."""
    h, w = mask.shape
    k = int(round(inset * min(w, h)))
    if k < 1:
        return mask.copy()
    kernel = np.ones((2 * k + 1, 2 * k + 1), dtype=np.uint8)
    # borderValue=0: pixels outside the crop count as "outside the bay"
    return cv2.erode(mask, kernel, borderType=cv2.BORDER_CONSTANT,
                     borderValue=0)


def debounce(state, streak, raw, frames):
    """One smoothing step for one bay. Returns the new (state, streak).

    state  : the state shown to the user (None before the first frame)
    streak : how many frames in a row disagreed with it
    raw    : what this frame alone says
    The state only changes after `frames` disagreeing frames in a row,
    so one noisy frame cannot flip a bay.
    """
    if state is None or raw == state:
        return raw, 0
    streak = streak + 1
    if streak >= frames:
        return raw, 0
    return state, streak


class OccupancyDetector:
    """Decides FREE / FULL for every bay, frame after frame."""

    def __init__(self, spots, method=config.DEFAULT_METHOD,
                 smoothing_frames=config.SMOOTHING_FRAMES):
        if method not in config.METHODS:
            raise ValueError(f"Unknown method '{method}'. Use one of: "
                             f"{', '.join(config.METHODS)}")
        if smoothing_frames < 1:
            raise ValueError("smoothing_frames must be 1 or more.")
        self.spots = spots
        self.method = method
        self.smoothing_frames = smoothing_frames
        self.binary = None                  # last black-and-white image
        self.states = [None] * len(spots)   # smoothed state of every bay
        self.streaks = [0] * len(spots)
        self.checked_size = None

        # The camera is fixed, so the masks are built only once
        self.boxes = []     # (x, y, w, h) of every bay
        self.masks = []     # pixels that are counted
        self.areas = []     # number of counted pixels
        for pts in spots:
            box, mask = spot_mask(pts)
            if method == "dynamic":
                mask = inset_mask(mask)
            self.boxes.append(box)
            self.masks.append(mask)
            self.areas.append(max(cv2.countNonZero(mask), 1))

    def check_frame_size(self, frame):
        """Stop with a clear message if a bay does not fit in the frame."""
        height, width = frame.shape[:2]
        if self.checked_size == (width, height):
            return
        for i, (x, y, w, h) in enumerate(self.boxes, start=1):
            if x < 0 or y < 0 or x + w > width or y + h > height:
                raise ValueError(
                    f"Bay {i} lies outside the {width}x{height} frame. "
                    "The spots file was probably made for another "
                    "resolution; run select_spots.py again."
                )
        self.checked_size = (width, height)

    def measure(self, i):
        """Score of bay i on the last binary image, and the raw decision."""
        x, y, w, h = self.boxes[i]
        crop = self.binary[y:y + h, x:x + w]
        white = cv2.countNonZero(cv2.bitwise_and(crop, crop,
                                                 mask=self.masks[i]))
        if self.method == "classic":
            return white, is_full(white)
        ratio = white / self.areas[i]
        return ratio, ratio > config.FULL_RATIO

    def update(self, frame):
        """Process one frame. Returns one dict per bay:

        {"id": 1, "full": True, "raw_full": True, "score": 0.21}
        full     = smoothed decision (show this one)
        raw_full = decision of this frame alone
        score    = white pixel count (classic) or white ratio (dynamic)
        """
        self.check_frame_size(frame)
        self.binary = process_frame(frame, self.method)
        results = []
        for i in range(len(self.spots)):
            score, raw = self.measure(i)
            raw = bool(raw)
            self.states[i], self.streaks[i] = debounce(
                self.states[i], self.streaks[i], raw, self.smoothing_frames)
            results.append({"id": i + 1, "full": self.states[i],
                            "raw_full": raw, "score": score})
        return results


def count_free(results):
    """How many bays are FREE."""
    return sum(1 for r in results if not r["full"])


def format_score(score):
    """Pixel counts are shown as they are, ratios as a percentage."""
    if isinstance(score, float):
        return f"{100 * score:.0f}%"
    return str(score)


def draw_results(frame, spots, results, fps=None):
    """Draw every bay in green (FREE) or red (FULL) with number and score.

    Also writes the "Free: x/y" header. Returns a new image.
    """
    output = frame.copy()
    for pts, result in zip(spots, results):
        color = config.COLOR_FULL if result["full"] else config.COLOR_FREE
        polygon = np.array(pts, dtype=np.int32)
        cv2.polylines(output, [polygon], True, color, 3)
        cx, cy = spot_center(pts)
        cv2.putText(output, str(result["id"]), (cx - 8, cy + 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, config.COLOR_TEXT, 2)
        x, y = pts[0]
        cv2.putText(output, format_score(result["score"]), (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    header = f"Free: {count_free(results)}/{len(spots)}"
    if fps is not None:
        header = header + f"  FPS: {fps:.0f}"
    cv2.putText(output, header, (20, 70),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, config.COLOR_TEXT, 2)
    return output
