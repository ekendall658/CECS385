"""Shared config + helpers. Edit the CONFIG block (or set the env vars)."""
import os
import re
from pathlib import Path

# ----------------------------- CONFIG ---------------------------------
GLENDA_DIR = Path(os.environ.get("GLENDA_DIR", "C:/Users/ellak/Downloads/Data Science/DATA375/GLENDA"))     
LAPGYN4_DIR = Path(os.environ.get("LAPGYN4_DIR", "C:/Users/ellak/Downloads/Data Science/DATA375/LapGyn4_v1.2"))  
OUT_DIR = Path(os.environ.get("OUT_DIR", "data"))                 # processed output

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}

# Skip any file whose path contains one of these (annotation masks etc.)
EXCLUDE_KEYWORDS = ["mask", "annotation", "segmentation", "thumb"]

# Label rules, applied to the lower-cased relative path. NEG is checked first
# because "no_pathology" also contains "pathology".
NEG_KEYWORDS = ["no_pathology", "no-pathology", "nopathology", "no pathology"]
POS_KEYWORDS = ["pathology", "endometriosis"]

# Case (surgery) ID, applied to the relative path with forward slashes.
# Must contain a named group "case". THIS IS A PLACEHOLDER: run 02 and check
# the printed case IDs against your real filenames/folders.
# Example: file "video12_000345.jpg"  ->  case "video12".
# If the case is a folder name instead, use e.g.  r"(?P<case>[^/]+)/[^/]+$"
CASE_REGEX = r"(?P<case>[^/]+?)[_-]\d+\.\w+$"

RESIZE = 256            # stored size (train with RandomCrop(224))
JPEG_QUALITY = 90
LAPGYN4_MAX = 40000     # max LapGyn4 frames kept for SSL pretraining
NEG_STRIDE = 5          # optional training-time thinning of no-pathology frames
SPLIT_SEED = 42
OUTER_FOLDS = 7         # fold 0 -> test (~14%), fold 1 -> val (~14%), rest train
CV_FOLDS = 5            # optional extra 5-fold case-wise CV column
NUM_WORKERS = max(1, (os.cpu_count() or 4) - 2)
# -----------------------------------------------------------------------


def list_images(root: Path):
    return sorted(p for p in root.rglob("*") if p.suffix.lower() in IMG_EXT)


def label_from_path(rel: str):
    low = rel.lower()
    if any(k in low for k in NEG_KEYWORDS):
        return 0
    if any(k in low for k in POS_KEYWORDS):
        return 1
    return None


def case_from_path(rel: str):
    m = re.search(CASE_REGEX, rel)
    return m.group("case") if m else None
