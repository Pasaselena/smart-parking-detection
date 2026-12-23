import json

import numpy as np
import pytest

import evaluate
from conftest import make_frame


def test_metrics_values():
    m = evaluate.compute_metrics(tp=8, fp=2, fn=4, tn=6)
    assert m["accuracy"] == pytest.approx(14 / 20)
    assert m["precision"] == pytest.approx(0.8)
    assert m["recall"] == pytest.approx(8 / 12)
    assert m["f1"] == pytest.approx(2 * 0.8 * (8 / 12) / (0.8 + 8 / 12))
    assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (8, 2, 4, 6)


def test_metrics_do_not_divide_by_zero():
    assert evaluate.compute_metrics(0, 0, 0, 0)["accuracy"] == 0.0
    m = evaluate.compute_metrics(tp=0, fp=0, fn=0, tn=10)   # nothing was FULL
    assert m["accuracy"] == 1.0
    assert m["precision"] == m["recall"] == m["f1"] == 0.0


def test_positive_class_is_full():
    counts = evaluate.new_counts()
    evaluate.add_result(counts, True, True)
    evaluate.add_result(counts, True, False)
    evaluate.add_result(counts, False, True)
    evaluate.add_result(counts, False, False)
    evaluate.add_result(counts, False, False)
    assert counts == {"tp": 1, "fp": 1, "fn": 1, "tn": 2}


def test_expected_states_end_is_exclusive():
    truth = {"fps": 2, "spots": [{"id": 1, "occupied": [[1, 2]]},
                                 {"id": 2, "occupied": []}]}
    table = evaluate.expected_states(truth, 6)      # t = 0, 0.5, ... 2.5
    assert [row[0] for row in table] == [False, False, True, True, False, False]
    assert [row[1] for row in table] == [False] * 6


def test_truth_ids_must_match_the_spots():
    truth = {"fps": 25, "spots": [{"id": 1, "occupied": []},
                                  {"id": 2, "occupied": []}]}
    evaluate.check_truth(truth, 2)
    with pytest.raises(ValueError, match="do not match"):
        evaluate.check_truth(truth, 3)
    truth["spots"][1]["id"] = 5
    with pytest.raises(ValueError, match="do not match"):
        evaluate.check_truth(truth, 2)
    with pytest.raises(ValueError, match="fps"):
        evaluate.check_truth({"fps": 0, "spots": []}, 0)


def test_load_truth(tmp_path):
    with pytest.raises(FileNotFoundError):
        evaluate.load_truth(tmp_path / "missing.json")
    path = tmp_path / "truth.json"
    path.write_text(json.dumps({"fps": 25, "spots": []}), encoding="utf-8")
    assert evaluate.load_truth(path)["fps"] == 25


def test_scenarios_change_the_frame_as_named():
    frame = make_frame(cars=[0])
    rng = np.random.default_rng(evaluate.SEED)
    assert set(evaluate.SCENARIOS) == {
        "normal", "35% brightness", "20% brightness", "160% brightness",
        "noise sigma 20", "35% brightness + noise sigma 8",
        "left half shadowed to 40%"}
    assert evaluate.SCENARIOS["normal"](frame, rng) is frame
    dark = evaluate.SCENARIOS["35% brightness"](frame, rng)
    assert dark.mean() == pytest.approx(0.35 * frame.mean(), rel=0.02)
    shadow = evaluate.SCENARIOS["left half shadowed to 40%"](frame, rng)
    assert np.array_equal(shadow[:, 200:], frame[:, 200:])
    assert shadow[:, :200].mean() == pytest.approx(0.4 * frame[:, :200].mean(),
                                                   rel=0.02)
    noisy = evaluate.SCENARIOS["noise sigma 20"](frame, rng)
    assert noisy.dtype == np.uint8 and noisy.shape == frame.shape
    assert 15 < (noisy.astype(float) - frame).std() < 22


def test_noise_is_the_same_on_every_run(spots):
    frames = [make_frame(cars=[0])] * 3
    expected = [[True, False, False]] * 3
    runs = [evaluate.run_scenario(frames, spots, expected, ["classic"], 1,
                                  "noise sigma 20") for _ in range(2)]
    assert runs[0] == runs[1]


def test_run_scenario_counts_every_decision(spots):
    # 4 frames with a car in bay 1, then 4 frames without
    frames = [make_frame(cars=[0])] * 4 + [make_frame()] * 4
    expected = [[True, False, False]] * 4 + [[False, False, False]] * 4
    result = evaluate.run_scenario(frames, spots, expected,
                                   ["dynamic"], 3, "normal")["dynamic"]
    raw, smoothed = result["raw"], result["smoothed"]
    assert (raw["tp"], raw["fp"], raw["fn"], raw["tn"]) == (4, 0, 0, 20)
    assert raw["accuracy"] == 1.0
    # Smoothing with N=3 shows the car for 2 frames too long
    assert (smoothed["tp"], smoothed["fp"]) == (4, 2)
    assert result["per_bay"][0]["smoothed"] == pytest.approx(6 / 8)
    assert result["per_bay"][1] == {"id": 2, "raw": 1.0, "smoothed": 1.0}


def test_run_all_gives_the_same_result_in_parallel(spots):
    frames = [make_frame(cars=[0, 2])] * 3
    expected = [[True, False, True]] * 3
    names = ["normal", "35% brightness", "noise sigma 20"]
    together = evaluate.run_all(frames, spots, expected,
                                ["classic", "dynamic"], 1, names)
    assert list(together) == names
    for name in names:
        alone = evaluate.run_scenario(frames, spots, expected,
                                      ["classic", "dynamic"], 1, name)
        assert together[name] == alone
    assert together["35% brightness"]["dynamic"]["raw"]["accuracy"] == 1.0
