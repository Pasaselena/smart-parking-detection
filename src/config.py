"""Project-wide settings in one place."""

from pathlib import Path

# Folders
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
OUTPUT_DIR = PROJECT_ROOT / "outputs"

# Default files
DEFAULT_VIDEO = DATA_DIR / "sample_parking.mp4"
DEFAULT_SPOTS_FILE = DATA_DIR / "parking_spots.json"
DEFAULT_TRUTH_FILE = DATA_DIR / "ground_truth.json"   # Week 4: correct answers

# Drawing (OpenCV uses BGR, not RGB)
COLOR_SPOT = (255, 200, 0)      # light blue - saved parking spots
COLOR_DRAFT = (0, 255, 255)     # yellow - spot currently being drawn
COLOR_TEXT = (255, 255, 255)    # white
LINE_THICKNESS = 2

# Each parking spot is defined by exactly 4 corner points
POINTS_PER_SPOT = 4

# Week 2: pre-processing
BLUR_KERNEL = 5                # Gaussian blur size (odd number)
ADAPTIVE_BLOCK_SIZE = 25       # classic: neighbourhood size (odd number)
ADAPTIVE_C = 16                # classic: pixel must be this much darker than
                               # its neighbourhood (absolute grey levels)

# Week 3: occupancy decision
FULL_THRESHOLD = 3000          # classic: white pixels; above this = FULL
COLOR_FULL = (0, 0, 255)       # red   (BGR)
COLOR_FREE = (0, 255, 0)       # green (BGR)

# Week 4: smoothing
SMOOTHING_FRAMES = 5           # state changes after this many frames in a
                               # row disagree with it (1 = no smoothing)

# Week 5: dynamic threshold for changing light
METHODS = ("classic", "dynamic")
DEFAULT_METHOD = "dynamic"
DYNAMIC_MEAN_KERNEL = 25       # size of the local brightness average (odd)
DYNAMIC_CONTRAST = 0.15        # pixel must be 15% darker than the local mean
DYNAMIC_MIN_DIFF = 2           # ...and at least this many grey levels darker
ROI_INSET = 0.08               # shrink each bay by 8% of its shorter side,
                               # so the painted border lines are not counted
FULL_RATIO = 0.06              # dynamic: white pixels / bay area; above = FULL
