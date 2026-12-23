# Smart Parking Occupancy Detection

Digital Image Processing course project.
A fixed camera watches a car park. Classical image processing (no deep learning, no extra sensors) decides for each parking bay whether it is **FREE** or **FULL**, in real time. The target is a Raspberry Pi.

**Tech:** Python · OpenCV · NumPy · Flask (dashboard) · pytest (tests)

## Pipeline

1. **Video stream & ROI**: the 4 corners of each parking bay are defined once (`cv2.polylines`)
2. **Pre-processing**: BGR → grayscale, Gaussian blur to reduce noise
3. **Edge / texture analysis**: local threshold, so car details become white pixels
4. **Decision**: enough white pixels in the bay → FULL, otherwise FREE (`cv2.countNonZero`)
5. **Smoothing**: a bay changes state only after 5 frames in a row disagree
6. **Output**: window (`main.py`), accuracy report (`evaluate.py`) or web page (`dashboard.py`)

## Roadmap

| Week | Topic | Status |
|------|-------|--------|
| 1 | Project setup, video input, ROI selection & drawing | ✅ Done |
| 2 | Pre-processing (grayscale, blur, adaptive threshold) | ✅ Done |
| 3 | Occupancy decision + FREE/FULL overlay + counter | ✅ Done |
| 4 | Accuracy evaluation, smoothing, FPS measurement | ✅ Done* |
| 5 | Dynamic thresholding for changing light | ✅ Done* |
| 6 | Live web dashboard (Flask) + final report | ✅ Dashboard done*; report written separately |

\* **Honest status:** weeks 4–6 are only validated on the synthetic sample video
(`scripts/make_sample_video.py`) and with the automatic tests. The project has
**not yet been run on real car park footage or on a Raspberry Pi**, so the
numbers below say nothing about real cameras yet. `docs/Proje_Anlatim_Dokumani.pdf`
explains the project (Turkish); a formal course report is not included.

## Project structure

```
smart-parking-detection/
├── main.py                  # plays the video, shows FREE / FULL per bay
├── select_spots.py          # mark parking bays with the mouse
├── evaluate.py              # accuracy against the ground truth (+ stress test)
├── dashboard.py             # live web dashboard (Flask)
├── templates/
│   └── dashboard.html       # the dashboard page (Turkish)
├── scripts/
│   └── make_sample_video.py # creates the synthetic test video + ground truth
├── src/
│   ├── config.py            # paths, colours, all constants
│   ├── video_source.py      # open a video file / camera, read frames
│   ├── spots.py             # save/load/draw/crop parking spots
│   ├── preprocess.py        # gray, blur, classic and dynamic threshold
│   ├── occupancy.py         # white pixel count and the classic decision
│   └── detector.py          # OccupancyDetector (masks, decision, smoothing) + drawing
├── tests/                   # pytest tests (synthetic frames, no data/ files)
├── data/
│   ├── parking_spots.json   # saved spot coordinates
│   └── ground_truth.json    # when each bay is really occupied (sample video)
└── docs/
    ├── week1_notes.md       # weekly learning notes (Turkish)
    └── Proje_Anlatim_Dokumani.pdf  # project explanation with Q&A (Turkish)
```

## Setup

```bash
python -m venv venv
# Windows: venv\Scripts\activate
# macOS / Linux: source venv/bin/activate
pip install -r requirements.txt
```

## Usage

```bash
# 1. Create a test video (or put your own video in data/)
#    Writes data/sample_parking.mp4, parking_spots.json and ground_truth.json.
#    If parking_spots.json already holds other spots (e.g. your own), they are
#    first copied to data/parking_spots.backup.json (backup2, backup3, ...).
python scripts/make_sample_video.py

# 2. Mark the parking spots (skip this for the sample video; its spots are already created)
python select_spots.py --source data/sample_parking.mp4

# 3. Play the video with the FREE / FULL result
python main.py --loop
python main.py --source my_video.mp4 --spots my_spots.json
python main.py --method classic --smoothing 1    # Week 3 behaviour
python main.py --headless                        # no window: timing + final status only

# Save the first frame with its result as an image (useful for reports)
python main.py --snapshot outputs/result.png

# 4. Measure the accuracy
python evaluate.py                               # both methods
python evaluate.py --method dynamic --smoothing 1
python evaluate.py --stress --json outputs/evaluation.json

# 5. Live dashboard, then open http://127.0.0.1:5000
python dashboard.py
python dashboard.py --source 0 --port 8000       # camera, other port
python dashboard.py --host 0.0.0.0               # see the warning below

# 6. Run the tests
python -m pytest
```

**Spot selector keys:** left click = add corner (4 per spot) · `u` undo corner · `d` delete last spot · `s` save · `q` quit
**Viewer keys:** `p` pause · `q` quit

### Options

| Program | Options |
|---------|---------|
| `main.py` | `--source` `--spots` `--loop` `--snapshot PNG` `--method classic\|dynamic` `--smoothing N` `--headless` |
| `evaluate.py` | `--source` `--spots` `--truth` `--smoothing N` `--method classic\|dynamic\|both` `--stress` `--json PATH` |
| `dashboard.py` | `--source` `--spots` `--method` `--smoothing N` `--host` `--port` |
| `select_spots.py` | `--source` `--output` |

`--source` is a video file or a camera index such as `0`. `--smoothing 1` turns smoothing off.
`--headless` is meant for a Pi without a screen; it runs to the end of the source (`--loop` is ignored).

## Methods

Both methods use the same first steps (grayscale → 5×5 Gaussian blur) and differ in the threshold and the decision. All numbers are in `src/config.py`.

| | `classic` (weeks 2–3) | `dynamic` (week 5, default) |
|---|---|---|
| White pixel | `cv2.adaptiveThreshold`, block 25, **C = 16 grey levels** darker than the neighbourhood | **15 %** darker than the local mean (25×25 Gaussian), and at least 2 grey levels |
| Counted area | the whole bay polygon | the polygon shrunk by 8 % of its shorter side |
| Decision | white pixels **> 3000** | white pixels / counted area **> 0.06** |

Why the dynamic method was needed:

- **Fixed contrast:** C = 16 is an absolute difference. When the scene gets darker, every difference shrinks and the cars disappear.
- **Border lines:** the painted lines of an empty bay already give many white pixels, which leaves little room below the 3000 limit. The inset mask leaves them out.
- **Absolute pixel count:** 3000 pixels only fits this resolution and bay size. A ratio works for any bay size.

**Smoothing** (both methods): the first frame sets each bay's state; after that the state changes only when `N` frames in a row disagree (default 5). One noisy frame can no longer flip a bay, but every real change is shown `N − 1` frames late (0.16 s at 25 FPS).

## Results (synthetic sample video only)

Measured with `python evaluate.py --stress` on `data/sample_parking.mp4`:
300 frames, 960×540, 7 bays = 2100 decisions per run. Positive class = FULL.

| Method | Smoothing | Accuracy | Precision | Recall | F1 | TP | FP | FN | TN |
|--------|-----------|---------:|----------:|-------:|---:|---:|---:|---:|---:|
| classic | off | 96.62 % | 100.00 % | 93.07 % | 96.41 % | 954 | 0 | 71 | 1075 |
| classic | N = 5 | 95.86 % | 99.16 % | 92.29 % | 95.60 % | 946 | 8 | 79 | 1067 |
| dynamic | off | 100.00 % | 100.00 % | 100.00 % | 100.00 % | 1025 | 0 | 0 | 1075 |
| dynamic | N = 5 | 98.86 % | 98.83 % | 98.83 % | 98.83 % | 1013 | 12 | 12 | 1063 |

- The classic method misses the black car in bay 5 in 71 of its 125 frames (bay accuracy 76.33 %).
- With smoothing the accuracy is *lower* on this video. The video has 6 arrivals/departures and each one is reported 4 frames late (24 "wrong" decisions); the clean synthetic video has no flicker that smoothing could remove. Smoothing is there for real, noisy footage, which has not been tested yet.

Stress test, accuracy per scenario (raw = smoothing off, smooth = N = 5):

| Scenario | classic raw | classic smooth | dynamic raw | dynamic smooth |
|----------|------------:|---------------:|------------:|---------------:|
| normal | 96.62 % | 95.86 % | 100.00 % | 98.86 % |
| 35 % brightness | 51.19 % | 51.19 % | 100.00 % | 98.86 % |
| 20 % brightness | 51.19 % | 51.19 % | 98.81 % | 97.67 % |
| 160 % brightness | 100.00 % | 98.86 % | 100.00 % | 98.86 % |
| noise sigma 20 | 96.00 % | 95.24 % | 100.00 % | 98.86 % |
| 35 % brightness + noise sigma 8 | 51.19 % | 51.19 % | 100.00 % | 98.86 % |
| left half shadowed to 40 % | 63.29 % | 62.90 % | 100.00 % | 98.86 % |

- 51.19 % means "everything FREE": the classic method sees no car at all in the dark.
- Known weakness of the dynamic method: at 20 % brightness the black car in bay 5 is missed in 25 of its 125 frames (the car is almost as dark as the asphalt).

**Speed** on the development PC (not a Raspberry Pi), detection only, 960×540: about 2.5–3.3 ms per frame for classic and 4.6–5.3 ms for dynamic across several runs. The sample video needs 25 FPS (40 ms per frame). Speed on a Pi is not measured yet.

## Dashboard

`python dashboard.py` starts a small web server. One background thread reads the source at its real speed (video files loop), runs the detector and keeps the newest picture and status.

| Route | Content |
|-------|---------|
| `/` | the page: free count, one card per bay (BOŞ / DOLU), live picture |
| `/video` | live picture as an MJPEG stream |
| `/api/status` | JSON: `running`, `error`, `total`, `free`, `full`, `fps`, `processing_ms`, `method`, `updated_at`, `spots` |

If the camera or file cannot be opened or read, the status shows the error and the source is tried again every 2 seconds.

**Warning:** by default the dashboard is only reachable from the same computer (`127.0.0.1`). `--host 0.0.0.0` makes it reachable by everyone on the local network, **without any login**. It uses Flask's development server, which is fine for a demo but not for the open internet.

## Week 1 result

![Week 1](docs/images/week1_snapshot.png)
