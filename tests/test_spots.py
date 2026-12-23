import json

import numpy as np
import pytest

from src.spots import crop_spot, load_spots, save_spots, spot_mask


def test_save_and_load_round_trip(tmp_path, spots):
    path = tmp_path / "sub" / "spots.json"
    save_spots(spots, path)
    assert load_spots(path) == spots
    ids = [s["id"] for s in json.loads(path.read_text(encoding="utf-8"))["spots"]]
    assert ids == [1, 2, 3]


def test_saved_file_uses_unix_newlines(tmp_path, spots):
    path = tmp_path / "spots.json"
    save_spots(spots, path)
    data = path.read_bytes()
    assert b"\n" in data and b"\r" not in data


def test_load_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_spots(tmp_path / "nothing.json")


def test_load_rejects_wrong_point_count(tmp_path):
    path = tmp_path / "bad.json"
    bad = {"spots": [{"id": 1, "points": [[0, 0], [10, 0], [10, 10]]}]}
    path.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(ValueError, match="Spot 1 has 3 points"):
        load_spots(path)


def test_crop_spot_rectangle():
    frame = np.arange(100 * 100, dtype=np.uint16).reshape(100, 100)
    points = [[10, 20], [39, 20], [39, 59], [10, 59]]
    crop, mask = crop_spot(frame, points)
    assert crop.shape == mask.shape == (40, 30)
    assert crop[0, 0] == frame[20, 10]
    assert (mask == 255).all()


def test_mask_follows_the_polygon():
    # A diamond: the corners of its bounding box are outside the bay
    points = [[50, 10], [90, 50], [50, 90], [10, 50]]
    (x, y, w, h), mask = spot_mask(points)
    assert (x, y, w, h) == (10, 10, 81, 81)
    assert mask[40, 40] == 255
    assert mask[0, 0] == 0 and mask[80, 80] == 0
