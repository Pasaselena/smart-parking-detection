import cv2
import numpy as np
import pytest

from conftest import make_frame
from src import config
from src.preprocess import blur, dynamic_threshold, process_frame, to_gray


def original_process_frame(frame):
    """The Week 2 algorithm exactly as it was first written."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    return cv2.adaptiveThreshold(blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                 cv2.THRESH_BINARY_INV, 25, 16)


def test_classic_is_identical_to_the_original():
    for frame in (make_frame(), make_frame(cars=[0, 2]),
                  make_frame(cars=[1], gain=0.5)):
        assert np.array_equal(process_frame(frame, "classic"),
                              original_process_frame(frame))


def test_default_method_is_dynamic():
    frame = make_frame(cars=[1])
    assert config.DEFAULT_METHOD == "dynamic"
    assert np.array_equal(process_frame(frame),
                          process_frame(frame, "dynamic"))


def test_unknown_method():
    with pytest.raises(ValueError, match="Unknown method"):
        process_frame(make_frame(), "magic")


def test_output_is_black_and_white():
    for method in config.METHODS:
        binary = process_frame(make_frame(cars=[0]), method)
        assert binary.dtype == np.uint8
        assert binary.shape == (260, 400)
        assert set(np.unique(binary)) <= {0, 255}


def test_dynamic_marks_dark_details_only():
    # Brighter than the neighbourhood must stay black (no uint8 wrap-around)
    gray = np.full((80, 80), 100, dtype=np.uint8)
    gray[30:50, 10:30] = 250      # bright patch
    gray[30:50, 50:70] = 20       # dark patch
    binary = dynamic_threshold(gray)
    assert cv2.countNonZero(binary[30:50, 10:30]) == 0   # bright stays black
    assert binary[40, 51] == 255      # edge of the dark patch is white
    assert binary[5, 5] == 0          # flat background


def test_dynamic_ignores_flat_areas():
    for level in (0, 10, 128, 255):
        flat = np.full((60, 60), level, dtype=np.uint8)
        assert cv2.countNonZero(dynamic_threshold(flat)) == 0


def test_helpers_keep_their_results():
    frame = make_frame(cars=[0])
    gray = to_gray(frame)
    assert np.array_equal(gray, cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
    assert np.array_equal(blur(gray), cv2.GaussianBlur(gray, (5, 5), 0))
