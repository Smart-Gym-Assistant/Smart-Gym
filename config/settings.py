from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]

PROJECT_NAME = "Smart Gym Assistant"

VERSION = "0.2.0"

AUTHORS = [
    "Manar Lahouel",
    "Oumayma Bayar"
]

EXERCISES = [
    "Squat",
    "Biceps Curl",
    "Push-up",
    "Shoulder Press",
    "Dumbbell Row",
    "Side Bend",
    "Triceps Extension"
]

EXERCISE_CLASSES = [
    "squat",
    "biceps_curl",
    "push_up",
    "shoulder_press",
    "dumbbell_row",
    "side_bend",
    "triceps_extension"
]

QUALITY_CLASSES = [
    "good",
    "bad"
]

DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
METADATA_DIR = DATA_DIR / "metadata"

MODEL_DIR = BASE_DIR / "models"

CAMERA_INDEX = 0

FRAME_WIDTH = 640
FRAME_HEIGHT = 480

MIN_DETECTION_CONFIDENCE = 0.5
MIN_TRACKING_CONFIDENCE = 0.5

RANDOM_STATE = 42