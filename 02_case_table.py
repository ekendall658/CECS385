"""Step 2: build the frame -> (label, case_id) table for GLENDA and sanity-check it.

Run:  python 02_case_table.py
Output: data/glenda_cases.csv, data/case_summary.csv
If labels or case IDs can't be parsed, it prints examples and exits so you can
adjust NEG/POS_KEYWORDS or CASE_REGEX in common.py, then rerun.
"""
import sys
from collections import Counter

import pandas as pd

from common import (CASE_REGEX, EXCLUDE_KEYWORDS, GLENDA_DIR, OUT_DIR,
                    VIDEO_REGEX, ids_from_path, label_from_path, list_images)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if not GLENDA_DIR.exists():
        sys.exit(f"GLENDA_DIR not found: {GLENDA_DIR.resolve()}  (edit common.py)")
    files = list_images(GLENDA_DIR)
    if not files:
        sys.exit(f"No images found under {GLENDA_DIR.resolve()}")

    rels = [f.relative_to(GLENDA_DIR).as_posix() for f in files]
    print(f"{len(rels)} image files under {GLENDA_DIR}")
    print("\nFolder layout (first two path levels):")
    for k, v in Counter("/".join(r.split("/")[:2]) for r in rels).most_common(15):
        print(f"  {v:7d}  {k}")
    print("\nSample paths:")
    for r in rels[:: max(1, len(rels) // 6)][:6]:
        print("  ", r)

    kept = [r for r in rels if not any(k in r.lower() for k in EXCLUDE_KEYWORDS)]
    print(f"\n{len(rels) - len(kept)} files excluded by EXCLUDE_KEYWORDS")

    rows, bad_label, bad_case = [], [], []
    for r in kept:
        lab = label_from_path(r)
        case, video = ids_from_path(r)
        if lab is None:
            bad_label.append(r)
        elif case is None and video is None:
            bad_case.append(r)
        else:
            rows.append({"rel_path": r, "label": lab, "case_raw": case, "video_id": video})
    if bad_label or bad_case:
        print(f"\nPROBLEM: {len(bad_label)} files with no label, {len(bad_case)} with no case/video ID")
        for r in (bad_label[:8] + bad_case[:8]):
            print("   ", r)
        print(f"\nCASE_REGEX:  {CASE_REGEX!r}\nVIDEO_REGEX: {VIDEO_REGEX!r}\nFix common.py and rerun.")
        sys.exit(1)

    df = pd.DataFrame(rows).sort_values("rel_path").reset_index(drop=True)

    # Group = case when known; else the case that video belongs to (learned from
    # filenames that carry both); else the video itself. Keeps a patient's videos together.
    both = df.dropna(subset=["case_raw", "video_id"])
    v2c = both.groupby("video_id").case_raw.agg(lambda x: sorted(set(x)))
    multi = v2c[v2c.map(len) > 1]
    if len(multi):
        print(f"WARNING: {len(multi)} videos map to more than one case, e.g. {multi.head(3).to_dict()}")
    v2c = v2c.map(lambda x: x[0]).to_dict()

    def group(row):
        if pd.notna(row.case_raw):
            return "c" + row.case_raw, "case"
        if row.video_id in v2c:
            return "c" + v2c[row.video_id], "video->case"
        return "v" + row.video_id, "video"

    g = df.apply(group, axis=1, result_type="expand")
    df["case_id"], df["group_source"] = g[0], g[1]
    df.to_csv(OUT_DIR / "glenda_cases.csv", index=False)

    neg = df[df.label == 0]
    print("\n--- how no-pathology frames were grouped ---")
    print(neg.group_source.value_counts().to_string())
    print(f"no-pathology videos: {neg.video_id.nunique()}  | lesion-frame videos: "
          f"{df[df.label == 1].video_id.nunique()}  | videos in both: "
          f"{len(set(neg.video_id) & set(df[df.label == 1].video_id))}")

    per_case = df.groupby("case_id").agg(
        frames=("label", "size"), lesion_frames=("label", "sum"))
    per_case["has_lesion"] = per_case.lesion_frames > 0
    per_case["has_neg"] = per_case.frames - per_case.lesion_frames > 0
    per_case.to_csv(OUT_DIR / "case_summary.csv")

    n1, n0 = int((df.label == 1).sum()), int((df.label == 0).sum())
    print("\n================ SUMMARY ================")
    print(f"frames: {len(df)}  | lesion: {n1}  | no-pathology: {n0}")
    print(f"majority-class accuracy: {n0 / len(df):.3%}")
    print(f"unique case IDs: {len(per_case)}")
    print(f"  cases with lesion frames: {int(per_case.has_lesion.sum())}")
    print(f"  cases with no-pathology frames: {int(per_case.has_neg.sum())}")
    both = int((per_case.has_lesion & per_case.has_neg).sum())
    print(f"  cases with BOTH: {both}")
    print(f"frames/case: median {per_case.frames.median():.0f}, "
          f"min {per_case.frames.min()}, max {per_case.frames.max()}")
    print("\nExpected from the paper: ~373 lesion frames from 102 cases, ~13,438 no-pathology.")
    print("Compare against the above. Big mismatches mean the regex/labels are wrong.")
    if both < 0.5 * max(1, int(per_case.has_lesion.sum())):
        print("\nWARNING: lesion and no-pathology frames come mostly from DIFFERENT cases.")
        print("A case-wise split then lets the model learn 'which video is this' instead of")
        print("'is there a lesion'. Note it as a limitation or investigate further.")
    if len(per_case) > 0.5 * len(df):
        print("\nWARNING: nearly every frame has its own case ID. The regex is probably")
        print("capturing the frame number. Fix CASE_REGEX before continuing.")


if __name__ == "__main__":
    main()