import cv2
import numpy as np
import pytest

from conftest import make_frame, make_spots
from src import config
from src.detector import (OccupancyDetector, count_free, debounce,
                          draw_results, inset_mask)
from src.occupancy import count_white, is_full
from test_preprocess import original_process_frame


def original_count(frame, points):
    """Week 3 count, written out again without any project code."""
    binary = original_process_frame(frame)
    mask = np.zeros(binary.shape, dtype=np.uint8)
    cv2.fillPoly(mask, [np.array(points, dtype=np.int32)], 255)
    return cv2.countNonZero(cv2.bitwise_and(binary, mask))


def test_classic_matches_the_original_algorithm(spots):
    detector = OccupancyDetector(spots, "classic", 1)
    for frame in (make_frame(), make_frame(cars=[0, 2]), make_frame(cars=[1])):
        results = detector.update(frame)
        for pts, result in zip(spots, results):
            count = original_count(frame, pts)
            assert result["score"] == count
            assert result["raw_full"] == (count > 3000)
            assert result["full"] == result["raw_full"]   # smoothing is off


def test_occupancy_helpers_unchanged(spots):
    frame = make_frame(cars=[0])
    binary = original_process_frame(frame)
    assert count_white(binary, spots[0]) == original_count(frame, spots[0])
    assert is_full(config.FULL_THRESHOLD) is False
    assert is_full(config.FULL_THRESHOLD + 1) is True


def test_result_format(spots):
    detector = OccupancyDetector(spots, "dynamic", 1)
    results = detector.update(make_frame(cars=[1]))
    assert [r["id"] for r in results] == [1, 2, 3]
    assert [r["full"] for r in results] == [False, True, False]
    assert set(results[0]) == {"id", "full", "raw_full", "score"}
    assert count_free(results) == 2
    assert detector.binary.shape == (260, 400)


@pytest.mark.parametrize("gain", [0.2, 0.35, 0.6, 1.0, 1.6])
def test_dynamic_does_not_depend_on_brightness(spots, gain):
    detector = OccupancyDetector(spots, "dynamic", 1)
    results = detector.update(make_frame(cars=[0, 2], gain=gain))
    assert [r["full"] for r in results] == [True, False, True]


def test_classic_fails_in_the_dark_but_dynamic_does_not(spots):
    # The reason Week 5 exists: the fixed threshold loses the cars at 35% light
    dark = make_frame(cars=[0, 1, 2], gain=0.35)
    classic = OccupancyDetector(spots, "classic", 1).update(dark)
    dynamic = OccupancyDetector(spots, "dynamic", 1).update(dark)
    assert [r["full"] for r in classic] == [False, False, False]
    assert [r["full"] for r in dynamic] == [True, True, True]


def test_dynamic_sees_a_black_car(spots):
    frame = make_frame(cars=[1], color=(20, 20, 20))
    results = OccupancyDetector(spots, "dynamic", 1).update(frame)
    assert [r["full"] for r in results] == [False, True, False]


def test_border_lines_are_ignored(spots):
    empty = make_frame()
    classic = OccupancyDetector(spots, "classic", 1).update(empty)
    dynamic = OccupancyDetector(spots, "dynamic", 1).update(empty)
    for c, d in zip(classic, dynamic):
        assert c["score"] > 500       # the lines alone give many white pixels
        assert d["score"] < 0.01      # but almost none inside the inset mask
        assert d["full"] is False


def test_inset_mask_shrinks_every_side():
    mask = np.full((100, 50), 255, dtype=np.uint8)
    small = inset_mask(mask, 0.08)      # 8% of 50 = 4 pixels
    assert small.shape == mask.shape
    assert (small[4:96, 4:46] == 255).all()
    small[4:96, 4:46] = 0
    assert cv2.countNonZero(small) == 0     # the crop border counts as outside


def test_inset_zero_keeps_the_mask():
    mask = np.full((20, 20), 255, dtype=np.uint8)
    assert np.array_equal(inset_mask(mask, 0), mask)


def test_debounce_function():
    assert debounce(None, 0, True, 3) == (True, 0)      # first frame decides
    assert debounce(True, 0, True, 3) == (True, 0)
    assert debounce(True, 0, False, 3) == (True, 1)
    assert debounce(True, 1, False, 3) == (True, 2)
    assert debounce(True, 2, False, 3) == (False, 0)    # third in a row
    assert debounce(True, 2, True, 3) == (True, 0)      # streak broken
    assert debounce(True, 0, False, 1) == (False, 0)    # 1 = no smoothing


def test_smoothing_waits_for_n_frames(spots):
    free, car = make_frame(), make_frame(cars=[0])
    detector = OccupancyDetector(spots, "dynamic", 3)
    shown = [detector.update(f)[0]["full"]
             for f in (car, free, free, car, free, free, free, car)]
    #  first frame sets it; two free frames are not enough; three are
    assert shown == [True, True, True, True, True, True, False, False]
    raw = detector.update(car)[0]
    assert raw["raw_full"] is True and raw["full"] is False


def test_smoothing_off(spots):
    free, car = make_frame(), make_frame(cars=[0])
    detector = OccupancyDetector(spots, "dynamic", 1)
    shown = [detector.update(f)[0]["full"] for f in (free, car, free, car)]
    assert shown == [False, True, False, True]


def test_bay_outside_frame_is_reported(spots):
    detector = OccupancyDetector(spots, "dynamic")
    small = make_frame()[:, :300]           # bay 3 no longer fits
    with pytest.raises(ValueError, match="Bay 3 lies outside the 300x260"):
        detector.update(small)


def test_negative_coordinates_are_reported():
    spots = [[[-5, 10], [40, 10], [40, 60], [-5, 60]]]
    with pytest.raises(ValueError, match="Bay 1"):
        OccupancyDetector(spots, "classic").update(make_frame())


def test_bad_options(spots):
    with pytest.raises(ValueError, match="Unknown method"):
        OccupancyDetector(spots, "magic")
    with pytest.raises(ValueError, match="smoothing"):
        OccupancyDetector(spots, "dynamic", 0)


def test_draw_results_returns_a_new_image(spots):
    frame = make_frame(cars=[0])
    before = frame.copy()
    results = OccupancyDetector(spots, "dynamic", 1).update(frame)
    output = draw_results(frame, spots, results, fps=25.0)
    assert np.array_equal(frame, before)
    assert output.shape == frame.shape
    x, y = spots[0][0]
    assert tuple(output[y, x + 20]) == config.COLOR_FULL
    x, y = spots[1][0]
    assert tuple(output[y, x + 20]) == config.COLOR_FREE
