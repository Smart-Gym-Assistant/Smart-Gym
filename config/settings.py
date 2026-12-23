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

# MediaPipe Pose Landmarker

POSE_MODEL_PATH = MODEL_DIR / "pose_landmarker_lite.task"

NUM_LANDMARKS = 33

MIN_POSE_PRESENCE_CONFIDENCE = 0.5

MIN_LANDMARK_VISIBILITY = 0.5

# Extraction des vidéos

TARGET_FPS = 10

LANDMARKS_DIR = PROCESSED_DATA_DIR / "landmarks"

# J4 - Feature Engineering

WINDOW_SIZE = 30

WINDOW_STRIDE = 15

MIN_VALID_FRAME_RATIO = 0.70

FEATURES_DIR = PROCESSED_DATA_DIR / "features"

EXERCISE_MODEL_PATH = MODEL_DIR / "exercise_classifier.joblib"

MIN_EXERCISE_CONFIDENCE = 0.70

# J5 - Repetition Counter

MIN_REP_DURATION_MS = 250

MAX_REP_DURATION_MS = 10000

MAX_POSE_GAP_MS = 500

STABLE_FRAMES = 2

# Classification de la qualité

QUALITY_MODEL_PATH = MODEL_DIR / "quality_classifier.joblib"

MIN_QUALITY_CONFIDENCE = 0.60