"""Step 4: create FROZEN splits.

Run:  python 04_make_splits.py          (refuses to overwrite existing splits)
      python 04_make_splits.py --force  (only if you really mean it)

Output:
  data/splits.csv    columns: uid, path, label, case_id, frame_idx, neg_keep,
                     split_case   (train/val/test, whole surgeries held out)  <- primary
                     split_random (frame-level, SAME per-class sizes)         <- RQ3 only
                     cv_fold      (0..4, case-wise, optional extra CV)
  data/ssl_pool.csv  unlabeled pretraining pool: GLENDA frames from TRAIN cases
                     only + LapGyn4 subsample (val/test cases never seen by SSL)
"""
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from common import CV_FOLDS, OUT_DIR, OUTER_FOLDS, SPLIT_SEED


def report(df, col):
    print(f"\n--- {col} ---")
    t = df.groupby(col).agg(frames=("label", "size"), lesion=("label", "sum"),
                            cases=("case_id", "nunique"))
    t["lesion_%"] = (100 * t.lesion / t.frames).round(2)
    t["neg_groups"] = df[df.label == 0].groupby(col).case_id.nunique()
    print(t.loc[["train", "val", "test"]].fillna(0))
    if col == "split_case":
        low = t.loc[["val", "test"], "neg_groups"].fillna(0)
        if (low < 3).any():
            print("WARNING: val or test has fewer than 3 no-pathology videos/groups, so "
                  "specificity there depends on a handful of videos. Prefer --cv_fold runs "
                  "(cv_fold column) or report this as a limitation.")


def main():
    out = OUT_DIR / "splits.csv"
    if out.exists() and "--force" not in sys.argv:
        sys.exit(f"{out} already exists. Splits are frozen; use --force to overwrite.")

    df = pd.read_csv(OUT_DIR / "glenda_processed.csv")
    y, g = df.label.values, df.case_id.values

    # ---- case-wise train/val/test (stratified by label, grouped by surgery)
    fold = np.full(len(df), -1)
    sgkf = StratifiedGroupKFold(OUTER_FOLDS, shuffle=True, random_state=SPLIT_SEED)
    for k, (_, idx) in enumerate(sgkf.split(df, y, g)):
        fold[idx] = k
    df["split_case"] = np.select([fold == 0, fold == 1], ["test", "val"], "train")

    # ---- optional case-wise k-fold (a 1-split test set of ~50 lesions is noisy)
    cv = np.full(len(df), -1)
    sgkf = StratifiedGroupKFold(CV_FOLDS, shuffle=True, random_state=SPLIT_SEED)
    for k, (_, idx) in enumerate(sgkf.split(df, y, g)):
        cv[idx] = k
    df["cv_fold"] = cv

    # ---- random frame-level split with identical per-class split sizes (RQ3)
    rng = np.random.default_rng(SPLIT_SEED)
    rand = np.empty(len(df), dtype=object)
    for lab in (0, 1):
        idx = rng.permutation(np.where(df.label.values == lab)[0])
        start = 0
        for s in ("train", "val", "test"):
            n = int(((df.label == lab) & (df.split_case == s)).sum())
            rand[idx[start:start + n]] = s
            start += n
    df["split_random"] = rand

    # ---- integrity checks
    sets = {s: set(df.case_id[df.split_case == s]) for s in ("train", "val", "test")}
    assert not (sets["train"] & sets["val"]) and not (sets["train"] & sets["test"]) \
        and not (sets["val"] & sets["test"]), "case leakage in split_case!"
    assert (df.split_random.notna()).all()

    cols = ["uid", "path", "label", "case_id", "frame_idx", "neg_keep",
            "split_case", "split_random", "cv_fold"]
    df[cols].to_csv(out, index=False)

    report(df, "split_case")
    report(df, "split_random")

    # leakage preview for RQ3
    rtr = set(df.case_id[df.split_random == "train"])
    rte = df[df.split_random == "test"]
    print(f"\nRandom split: {100 * rte.case_id.isin(rtr).mean():.1f}% of test frames come "
          f"from a surgery that also appears in train (case-wise split: 0%).")

    # ---- SSL pool: no val/test surgeries
    pool = [df.loc[df.split_case == "train", ["uid", "path"]].assign(source="glenda")]
    lg = OUT_DIR / "lapgyn4_processed.csv"
    if lg.exists():
        pool.append(pd.read_csv(lg)[["uid", "path"]].assign(source="lapgyn4"))
    else:
        print("\n(no lapgyn4_processed.csv; SSL pool is GLENDA-train only)")
    pool = pd.concat(pool, ignore_index=True)
    pool.to_csv(OUT_DIR / "ssl_pool.csv", index=False)
    print(f"\nSSL pool: {len(pool)} frames  {pool.source.value_counts().to_dict()}")
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()