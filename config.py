from pathlib import Path
from typing import Tuple, Dict, Any

# Project structure
PROJECT_ROOT = Path(__file__).parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"

# Create directories
for dir_path in [DATA_DIR, MODELS_DIR, OUTPUTS_DIR]:
    dir_path.mkdir(exist_ok=True)

# Model configuration
CONFIG: Dict[str, Any] = {
    "image_size": (512, 512),
    "batch_size": 16,
    "epochs": 50,
    "learning_rate": 0.001,
    "num_classes": 4,
    "class_names": ["glioma", "meningioma", "no_tumor", "pituitary"],
    "target_accuracy": 0.99
}
