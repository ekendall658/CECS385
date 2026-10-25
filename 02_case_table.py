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
                    case_from_path, label_from_path, list_images)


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
        lab, case = label_from_path(r), case_from_path(r)
        if lab is None:
            bad_label.append(r)
        elif case is None:
            bad_case.append(r)
        else:
            rows.append({"rel_path": r, "label": lab, "case_id": case})
    if bad_label or bad_case:
        print(f"\nPROBLEM: {len(bad_label)} files with no label, {len(bad_case)} with no case ID")
        for r in (bad_label[:8] + bad_case[:8]):
            print("   ", r)
        print(f"\nCASE_REGEX is currently: {CASE_REGEX!r}. Fix common.py and rerun.")
        sys.exit(1)

    df = pd.DataFrame(rows).sort_values("rel_path").reset_index(drop=True)
    df.to_csv(OUT_DIR / "glenda_cases.csv", index=False)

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
