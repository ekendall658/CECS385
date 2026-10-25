"""Step 3: resize + recompress once. Resumable (skips files already written).

Run:  python 03_preprocess.py
Output: data/processed/glenda/*.jpg, data/processed/lapgyn4/*.jpg,
        data/glenda_processed.csv, data/lapgyn4_processed.csv
After this you never touch the raw frames again.
"""
import os
import random
import sys
from multiprocessing import Pool
from pathlib import Path

import pandas as pd
from PIL import Image

from common import (JPEG_QUALITY, LAPGYN4_DIR, LAPGYN4_MAX, NEG_STRIDE,
                    NUM_WORKERS, OUT_DIR, RESIZE, SPLIT_SEED, list_images)

try:
    from tqdm import tqdm
except ImportError:  # tqdm optional
    def tqdm(x, total=None):
        return x


def convert(job):
    src, dst = job
    dst = Path(dst)
    if dst.exists():
        return True
    try:
        with Image.open(src) as im:
            im = im.convert("RGB").resize((RESIZE, RESIZE), Image.LANCZOS)
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_name(dst.name + ".tmp")
        im.save(tmp, format="JPEG", quality=JPEG_QUALITY)
        os.replace(tmp, dst)
        return True
    except Exception as e:  # corrupt/unreadable frame
        print(f"FAILED {src}: {e}")
        return False


def run(jobs):
    with Pool(NUM_WORKERS) as pool:
        return list(tqdm(pool.imap(convert, jobs, chunksize=64), total=len(jobs)))


def folder_mb(p: Path):
    return sum(f.stat().st_size for f in p.rglob("*.jpg")) / 1e6


def main():
    from common import GLENDA_DIR
    cases_csv = OUT_DIR / "glenda_cases.csv"
    if not cases_csv.exists():
        sys.exit("Run 02_case_table.py first.")

    # ---------------- GLENDA (all frames, so eval keeps the true class ratio)
    df = pd.read_csv(cases_csv).sort_values("rel_path").reset_index(drop=True)
    df["uid"] = [f"g{i:06d}" for i in range(len(df))]
    df["path"] = "processed/glenda/" + df.uid + ".jpg"
    df["src_path"] = [str(GLENDA_DIR / r) for r in df.rel_path]
    # position within (case, label) so a stride thins near-duplicates per surgery
    df["frame_idx"] = df.groupby(["case_id", "label"]).cumcount()
    # optional TRAINING-time thinning flag; never use it on val/test
    df["neg_keep"] = (df.label == 1) | (df.frame_idx % NEG_STRIDE == 0)

    print(f"Processing {len(df)} GLENDA frames with {NUM_WORKERS} workers...")
    ok = run([(s, OUT_DIR / p) for s, p in zip(df.src_path, df.path)])
    df = df[ok]
    df.to_csv(OUT_DIR / "glenda_processed.csv", index=False)
    print(f"GLENDA done: {len(df)} frames, {folder_mb(OUT_DIR / 'processed/glenda'):.0f} MB")

    # ---------------- LapGyn4 (random subsample, SSL pretraining only)
    if not LAPGYN4_DIR.exists():
        print(f"LAPGYN4_DIR not found ({LAPGYN4_DIR}); skipping LapGyn4.")
        return
    files = list_images(LAPGYN4_DIR)
    print(f"LapGyn4: {len(files)} images found")
    if len(files) > LAPGYN4_MAX:
        files = sorted(random.Random(SPLIT_SEED).sample(files, LAPGYN4_MAX))
    lg = pd.DataFrame({"src_path": [str(f) for f in files]})
    lg["uid"] = [f"l{i:06d}" for i in range(len(lg))]
    lg["path"] = "processed/lapgyn4/" + lg.uid + ".jpg"
    print(f"Processing {len(lg)} LapGyn4 frames...")
    ok = run([(s, OUT_DIR / p) for s, p in zip(lg.src_path, lg.path)])
    lg = lg[ok]
    lg.to_csv(OUT_DIR / "lapgyn4_processed.csv", index=False)
    print(f"LapGyn4 done: {len(lg)} frames, {folder_mb(OUT_DIR / 'processed/lapgyn4'):.0f} MB")


if __name__ == "__main__":
    main()
