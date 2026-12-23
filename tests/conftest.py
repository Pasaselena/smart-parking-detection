"""Shared helpers: small synthetic car park frames (no files from data/)."""

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

WIDTH, HEIGHT = 400, 260
BAY_W, BAY_H = 100, 180
TOP, LEFT, GAP = 40, 30, 20


def bay_rect(i):
    x1 = LEFT + i * (BAY_W + GAP)
    return x1, TOP, x1 + BAY_W, TOP + BAY_H


def make_spots():
    """Three bays, corners slightly inside the white lines."""
    spots = []
    for i in range(3):
        x1, y1, x2, y2 = bay_rect(i)
        spots.append([[x1 + 4, y1 + 4], [x2 - 4, y1 + 4],
                      [x2 - 4, y2 - 4], [x1 + 4, y2 - 4]])
    return spots


def make_frame(cars=(), gain=1.0, color=(40, 40, 200)):
    """Grey asphalt with three white-bordered bays; cars = bay indexes."""
    rng = np.random.default_rng(7)
    img = np.full((HEIGHT, WIDTH, 3), 85, dtype=np.uint8)
    noise = rng.integers(-12, 12, size=(HEIGHT, WIDTH, 1))
    img = np.clip(img.astype(int) + noise, 0, 255).astype(np.uint8)
    for i in range(3):
        x1, y1, x2, y2 = bay_rect(i)
        cv2.rectangle(img, (x1, y1), (x2, y2), (235, 235, 235), 3)
    for i in cars:
        x1, y1, x2, y2 = bay_rect(i)
        cx1, cy1, cx2, cy2 = x1 + 16, y1 + 18, x2 - 16, y2 - 18
        cv2.rectangle(img, (cx1, cy1), (cx2, cy2), color, -1)
        cv2.rectangle(img, (cx1 + 8, cy1 + 22), (cx2 - 8, cy1 + 52),
                      (40, 40, 40), -1)
        cv2.rectangle(img, (cx1 + 8, cy2 - 40), (cx2 - 8, cy2 - 14),
                      (40, 40, 40), -1)
        cv2.rectangle(img, (cx1, cy1), (cx2, cy2), (20, 20, 20), 2)
    return cv2.convertScaleAbs(img, alpha=gain, beta=0)


@pytest.fixture
def spots():
    return make_spots()
