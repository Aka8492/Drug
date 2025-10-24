import os
from pathlib import Path

# Base paths
BASE_DIR = Path(__file__).parent
RULES_DIR = BASE_DIR / "rules"
SRC_DIR = BASE_DIR / "src"
MODELS_DIR = BASE_DIR / "models"
DATA_DIR = BASE_DIR / "data"
TEMP_DIR = BASE_DIR / "temp"
LOGS_DIR = BASE_DIR / "logs"

# Ensure directories exist
for directory in [MODELS_DIR, DATA_DIR, TEMP_DIR, LOGS_DIR]:
    directory.mkdir(exist_ok=True)

# File paths
SLANG_FILE = RULES_DIR / "slang.json"
EMOJI_FILE = RULES_DIR / "emoji.json"

# Telegram configuration
TELEGRAM_CONFIG = {
    "api_id": 24713665,
    "api_hash": "e06817595286d27a1612b58ce2606d91",
    "phone_number": "+916203408154"
}

# ML Configuration
ML_CONFIG = {
    "test_size": 0.2,
    "random_state": 42,
    "cv_folds": 5,
    "confidence_threshold": 0.5
}

# Detection thresholds
RISK_THRESHOLDS = {
    "high": 0.8,
    "medium": 0.5,
    "low": 0.0
}
