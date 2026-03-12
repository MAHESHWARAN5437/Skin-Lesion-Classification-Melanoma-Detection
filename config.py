from pathlib import Path


# Update this if your HAM10000 dataset is elsewhere.
DATA_ROOT = Path("data/HAM10000")
MODELS_DIR = Path("artifacts/models")
REPORTS_DIR = Path("artifacts/reports")

# HAM10000 class index mapping (used in training + inference UI)
CLASS_NAMES = [
    "akiec",  # Actinic keratoses and intraepithelial carcinoma
    "bcc",    # Basal cell carcinoma
    "bkl",    # Benign keratosis-like lesions
    "df",     # Dermatofibroma
    "mel",    # Melanoma
    "nv",     # Melanocytic nevi
    "vasc",   # Vascular lesions
]

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
