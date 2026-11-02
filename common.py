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
EXCLUDE_KEYWORDS = ["mask", "annotation", "annots", "segmentation", "thumb"]

# Label rules, applied to the lower-cased relative path. NEG is checked first
# because "no_pathology" also contains "pathology".
NEG_KEYWORDS = ["no_pathology", "no-pathology", "nopathology", "no pathology"]
POS_KEYWORDS = ["glenda_v1.5_classes", "pathology", "endometriosis"]

# Lesion frames:       "c_102_v_(video_3119.mp4)_f_185.png"  -> case 102, video 3119
# No-pathology frames: "no_pathology/frames/v_2507_s_2320-3371/f_2990.jpg" -> video 2507 only
# 02_case_table.py maps video -> case wherever a lesion filename reveals it, and
# otherwise uses the video ID as the group. Both regexes need a named group.
CASE_REGEX = r"(?:^|/)c_(?P<case>\d+)_v_"
VIDEO_REGEX = r"(?:video_|/v_)(?P<video>\d+)"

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


def ids_from_path(rel: str):
    """Return (case or None, video or None) parsed from a relative path."""
    c = re.search(CASE_REGEX, rel)
    v = re.search(VIDEO_REGEX, rel)
    return (c.group("case") if c else None, v.group("video") if v else None)


def case_from_path(rel: str):
    return ids_from_path(rel)[0]