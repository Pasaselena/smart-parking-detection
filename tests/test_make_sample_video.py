import json

from conftest import make_spots
from scripts.make_sample_video import (SECONDS, backup_spots, ground_truth,
                                       sample_spots, save_truth)
from src.spots import load_spots, save_spots


def test_no_backup_without_a_file(tmp_path):
    assert backup_spots(tmp_path / "parking_spots.json", make_spots()) is None
    assert list(tmp_path.iterdir()) == []


def test_no_backup_when_spots_are_the_same(tmp_path):
    path = tmp_path / "parking_spots.json"
    save_spots(make_spots(), path)
    assert backup_spots(path, make_spots()) is None
    assert [p.name for p in tmp_path.iterdir()] == ["parking_spots.json"]


def test_different_spots_are_backed_up(tmp_path):
    path = tmp_path / "parking_spots.json"
    mine = make_spots()[:2]
    save_spots(mine, path)
    backup = backup_spots(path, sample_spots())
    assert backup == tmp_path / "parking_spots.backup.json"
    assert load_spots(backup) == mine
    assert load_spots(path) == mine          # the original is only copied


def test_earlier_backup_is_not_overwritten(tmp_path):
    path = tmp_path / "parking_spots.json"
    first, second = make_spots()[:1], make_spots()[:2]
    save_spots(first, path)
    backup1 = backup_spots(path, sample_spots())
    save_spots(second, path)
    backup2 = backup_spots(path, sample_spots())
    save_spots(make_spots(), path)
    backup3 = backup_spots(path, sample_spots())
    assert len({backup1, backup2, backup3}) == 3
    assert load_spots(backup1) == first
    assert load_spots(backup2) == second
    assert load_spots(backup3) == make_spots()


def test_unreadable_file_is_backed_up(tmp_path):
    path = tmp_path / "parking_spots.json"
    path.write_text("not json at all", encoding="utf-8")
    backup = backup_spots(path, sample_spots())
    assert backup.read_text(encoding="utf-8") == "not json at all"


def test_ground_truth_content(tmp_path):
    truth = ground_truth()
    assert truth["fps"] == 25
    assert [s["id"] for s in truth["spots"]] == [1, 2, 3, 4, 5, 6, 7]
    occupied = [s["occupied"] for s in truth["spots"]]
    assert occupied[0] == [[0, 7]]
    assert occupied[1] == [[3, SECONDS]]     # 99 is cut to the video length
    assert occupied[3] == []                 # bay 4 is always free
    assert occupied[4] == [[5, 10]]

    path = tmp_path / "truth.json"
    save_truth(truth, path)
    assert b"\r" not in path.read_bytes()
    assert json.loads(path.read_text(encoding="utf-8")) == truth


def test_sample_spots_shape():
    spots = sample_spots()
    assert len(spots) == 7
    assert spots[0] == [[74, 174], [176, 174], [176, 366], [74, 366]]
