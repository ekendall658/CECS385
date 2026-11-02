"""Check whether lesion vs no-pathology frames differ in trivial ways (image size,
format, brightness, black borders, tiny-thumbnail appearance).

Run after 02:  python check_shortcuts.py
If a classifier on 16x16 thumbnails + image size separates the classes well on
UNSEEN videos/cases, a source shortcut exists and must be reported/mitigated.
"""
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, cross_val_predict

from common import GLENDA_DIR, OUT_DIR, SPLIT_SEED

N_PER_CLASS = 300

df = pd.read_csv(OUT_DIR / "glenda_cases.csv")
rng = np.random.default_rng(SPLIT_SEED)
parts = [d.iloc[rng.choice(len(d), min(N_PER_CLASS, len(d)), replace=False)]
         for _, d in df.groupby("label")]
s = pd.concat(parts).reset_index(drop=True)

rows, X = [], []
for r in s.itertuples():
    with Image.open(GLENDA_DIR / r.rel_path) as im:
        w, h = im.size
        rgb = im.convert("RGB")
    a = np.asarray(rgb.resize((16, 16)), dtype=np.float32) / 255
    g = np.asarray(rgb.convert("L").resize((64, 64)), dtype=np.float32)
    rows.append({"label": r.label, "w": w, "h": h, "ext": r.rel_path.rsplit(".", 1)[-1].lower(),
                 "brightness": g.mean(), "black_frac": (g < 12).mean()})
    X.append(np.concatenate([a.ravel(), [w / 1000, h / 1000]]))
m = pd.DataFrame(rows)

for lab, name in ((1, "LESION"), (0, "NO-PATHOLOGY")):
    d = m[m.label == lab]
    print(f"\n=== {name} (n={len(d)}) ===")
    print("sizes:", d.assign(sz=d.w.astype(str) + "x" + d.h.astype(str)).sz.value_counts().head(4).to_dict())
    print("formats:", d.ext.value_counts().to_dict())
    print(f"brightness {d.brightness.mean():.1f} +/- {d.brightness.std():.1f} | "
          f"black-pixel fraction {d.black_frac.mean():.3f}")

X, y, groups = np.array(X), s.label.values, s.case_id.values
p = cross_val_predict(LogisticRegression(max_iter=2000, C=0.5), X, y, groups=groups,
                      cv=GroupKFold(5), method="predict_proba")[:, 1]
auc = roc_auc_score(y, p)
print(f"\nGroup-held-out AUC from 16x16 thumbnails + image size only: {auc:.3f}")
print("  ~0.5 = no easy shortcut | >0.8 = classes are trivially separable by source cues")