"""Analysis of the 2x2 (architecture x pretraining) results. No GPU needed.

Reads, for every run in runs/:  metrics.json  and  test_preds.csv
(only the primary case-wise split, 100% labels, is used).

Run:
    python analyze.py --runs_dir runs --out results
    (Colab: --runs_dir /content/drive/MyDrive/endo_results/runs --out /content/drive/MyDrive/endo_results/analysis)

Outputs in --out:
    report.txt, cell_summary.csv, anova.csv, bootstrap_contrasts.csv,
    fig_interaction.png, fig_pr_curves.png, fig_per_class_recall.png

What it does
 1. Cell table: mean +/- SD over seeds (macro-F1, lesion recall, no-lesion recall, PR-AUC)
    next to the majority-class baseline.
 2. Two-way ANOVA (architecture x pretraining, with interaction) on seed-level metrics.
    NOTE: this treats seeds as replicates on ONE fixed test set, so it ignores
    test-set sampling uncertainty. Use the bootstrap for the main conclusions.
 3. Two-level bootstrap: each replicate (a) resamples whole test CASES with replacement
    (frames from one surgery are near-duplicates, so frames are never resampled
    individually) and (b) resamples seeds within each cell. The same case resample is used
    for every cell, so differences are paired. Gives 95% percentile CIs and bootstrap
    p-values for 7 planned contrasts, Holm-Bonferroni corrected.
Limitation to state in the report: fine-tuning seeds all start from ONE pretraining
checkpoint per architecture, so pretraining-run variance is not measured.
"""
import argparse
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve

ARCHS = ["resnet18", "deit_tiny"]
INITS = ["imagenet", "ssl"]
NICE = {"resnet18": "ResNet-18", "deit_tiny": "DeiT-Tiny", "imagenet": "ImageNet", "ssl": "SSL (DINO)"}
COL = {"resnet18": "#1B6B35", "deit_tiny": "#6CC070"}
MARK = {"resnet18": "o", "deit_tiny": "s"}


# ------------------------------------------------------------------ loading
def load_runs(runs_dir):
    recs, P, ref = [], [], None
    for d in sorted(glob.glob(os.path.join(runs_dir, "*"))):
        name = os.path.basename(d)
        parts = name.split("__")
        if name.startswith(("smoke", "majority")) or len(parts) != 5:
            continue
        arch, init, split, frac, seed = parts
        if split != "case" or frac != "frac100" or arch not in ARCHS or init not in INITS:
            continue
        mj, tp = os.path.join(d, "metrics.json"), os.path.join(d, "test_preds.csv")
        if not (os.path.exists(mj) and os.path.exists(tp)):
            print(f"WARNING: {name} is missing metrics.json or test_preds.csv; skipped")
            continue
        m = json.load(open(mj))["test_at_0.5"]
        pr = pd.read_csv(tp)
        if ref is None:
            ref = pr[["uid", "case_id", "label"]].reset_index(drop=True)
        elif not (pr.uid.values == ref.uid.values).all():
            raise SystemExit(f"{name}: test frames differ from the other runs; splits must be identical.")
        recs.append(dict(arch=arch, init=init, seed=int(seed.replace("seed", "")),
                         macro_f1=m["macro_f1"], recall_lesion=m["recall_lesion"],
                         recall_no_lesion=m["recall_no_lesion"], pr_auc=m["pr_auc"],
                         precision_lesion=m["precision_lesion"], accuracy=m["accuracy"]))
        P.append(pr.p_lesion.values.astype(float))
    if not recs:
        raise SystemExit(f"No usable runs found under {runs_dir}")
    return pd.DataFrame(recs), np.array(P), ref


# ------------------------------------------------------------------ helpers
def macro_f1_from(y, pred):
    tp = np.sum((pred == 1) & (y == 1)); fp = np.sum((pred == 1) & (y == 0))
    fn = np.sum((pred == 0) & (y == 1)); tn = np.sum((pred == 0) & (y == 0))
    f_pos = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    f_neg = 2 * tn / (2 * tn + fn + fp) if (2 * tn + fn + fp) else 0.0
    return (f_pos + f_neg) / 2


def holm(pvals):
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def cell_masks(df):
    return {(a, i): np.where((df.arch == a) & (df.init == i))[0] for a in ARCHS for i in INITS}


# ------------------------------------------------------------------ ANOVA
def run_anova(df, metric):
    try:
        import statsmodels.api as sm
        from statsmodels.formula.api import ols
    except ImportError:
        return None
    model = ols(f"{metric} ~ C(arch) * C(init)", data=df).fit()
    tab = sm.stats.anova_lm(model, typ=2)
    ss_res = tab.loc["Residual", "sum_sq"]
    tab["partial_eta_sq"] = tab["sum_sq"] / (tab["sum_sq"] + ss_res)
    tab.loc["Residual", "partial_eta_sq"] = np.nan
    tab.index = [i.replace("C(arch)", "architecture").replace("C(init)", "pretraining") for i in tab.index]
    tab.insert(0, "metric", metric)
    return tab


# ------------------------------------------------------------------ bootstrap
CONTRASTS = [
    ("Pretraining main effect (SSL - ImageNet)",
     lambda c: 0.5 * ((c[("resnet18", "ssl")] - c[("resnet18", "imagenet")]) +
                      (c[("deit_tiny", "ssl")] - c[("deit_tiny", "imagenet")]))),
    ("Architecture main effect (DeiT - ResNet)",
     lambda c: 0.5 * ((c[("deit_tiny", "imagenet")] - c[("resnet18", "imagenet")]) +
                      (c[("deit_tiny", "ssl")] - c[("resnet18", "ssl")]))),
    ("Interaction ((SSL-IN | DeiT) - (SSL-IN | ResNet))",
     lambda c: (c[("deit_tiny", "ssl")] - c[("deit_tiny", "imagenet")]) -
               (c[("resnet18", "ssl")] - c[("resnet18", "imagenet")])),
    ("SSL - ImageNet | ResNet-18", lambda c: c[("resnet18", "ssl")] - c[("resnet18", "imagenet")]),
    ("SSL - ImageNet | DeiT-Tiny", lambda c: c[("deit_tiny", "ssl")] - c[("deit_tiny", "imagenet")]),
    ("DeiT - ResNet | ImageNet", lambda c: c[("deit_tiny", "imagenet")] - c[("resnet18", "imagenet")]),
    ("DeiT - ResNet | SSL", lambda c: c[("deit_tiny", "ssl")] - c[("resnet18", "ssl")]),
]


def bootstrap(df, P, ref, B, seed, resample_seeds=True):
    rng = np.random.default_rng(seed)
    y = ref.label.values.astype(int)
    cases = ref.case_id.values
    uniq = pd.unique(cases)
    grp = [np.where(cases == g)[0] for g in uniq]
    G, R = len(uniq), len(df)
    masks = cell_masks(df)
    for k, v in masks.items():
        if len(v) == 0:
            raise SystemExit(f"No runs for cell {k}; the 2x2 is incomplete.")
    out = {m: {"cells": {k: [] for k in masks}, "contrasts": [[] for _ in CONTRASTS]}
           for m in ("macro_f1", "pr_auc")}
    extra_h1 = {m: [] for m in out}
    preds = (P >= 0.5).astype(int)
    kept = 0
    while kept < B:
        idx = np.concatenate([grp[i] for i in rng.integers(0, G, G)])
        yb = y[idx]
        if yb.sum() == 0 or yb.sum() == len(yb):
            continue                                   # need both classes in the resample
        vals = {"macro_f1": np.empty(R), "pr_auc": np.empty(R)}
        for r in range(R):
            vals["macro_f1"][r] = macro_f1_from(yb, preds[r][idx])
            vals["pr_auc"][r] = average_precision_score(yb, P[r][idx])
        for m in out:
            cv = {}
            for k, ids in masks.items():
                pick = rng.choice(ids, len(ids), replace=True) if resample_seeds else ids
                cv[k] = vals[m][pick].mean()
                out[m]["cells"][k].append(cv[k])
            for j, (_, fn) in enumerate(CONTRASTS):
                out[m]["contrasts"][j].append(fn(cv))
            extra_h1[m].append(abs(CONTRASTS[0][1](cv)) - abs(CONTRASTS[1][1](cv)))
        kept += 1
    return out, extra_h1


def summarize_contrasts(out, B):
    rows = []
    for m, d in out.items():
        pvals = []
        for j, (name, _) in enumerate(CONTRASTS):
            x = np.array(d["contrasts"][j])
            p = 2 * min(np.mean(x <= 0), np.mean(x >= 0))
            p = max(p, 1.0 / (B + 1))
            pvals.append(p)
            rows.append(dict(metric=m, contrast=name, estimate=x.mean(),
                             ci_low=np.percentile(x, 2.5), ci_high=np.percentile(x, 97.5), p_boot=p))
        adj = holm(pvals)
        for j in range(len(CONTRASTS)):
            rows[-len(CONTRASTS) + j]["p_holm"] = adj[j]
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ figures
def fig_interaction(df, boot, baseline, out_path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, (m, label, base, base_lab) in zip(
            axes, [("macro_f1", "Macro-F1 (threshold 0.5)", baseline["macro_f1"], "majority-class baseline"),
                   ("pr_auc", "PR-AUC", baseline["pr_auc"], "chance (prevalence)")]):
        for ai, a in enumerate(ARCHS):
            xs, means, lo, hi = [], [], [], []
            for ii, i in enumerate(INITS):
                x = np.array(boot[m]["cells"][(a, i)])
                v = df[(df.arch == a) & (df.init == i)][m].values
                xpos = ii + (ai - 0.5) * 0.08
                ax.scatter([xpos] * len(v) + np.random.default_rng(0).normal(0, 0.012, len(v)), v,
                           color=COL[a], alpha=0.35, s=25, zorder=2)
                xs.append(xpos); means.append(v.mean())
                lo.append(v.mean() - np.percentile(x, 2.5)); hi.append(np.percentile(x, 97.5) - v.mean())
            ax.errorbar(xs, means, yerr=[lo, hi], color=COL[a], marker=MARK[a], ms=10, lw=2.5,
                        capsize=5, label=NICE[a], zorder=3, markeredgecolor="#1B6B35")
        ax.axhline(base, color="gray", ls="--", lw=1.3, label=base_lab)
        ax.set_xticks(range(len(INITS))); ax.set_xticklabels([NICE[i] for i in INITS], fontsize=13)
        ax.set_xlim(-0.4, 1.4); ax.set_ylabel(label, fontsize=13)
        ax.set_title(label, fontsize=15, fontweight="bold")
        ax.spines[["top", "right"]].set_visible(False)
        lo_, hi_ = ax.get_ylim()
        if m == "pr_auc":
            # right pane: add headroom and put the legend along the top, clear of the data
            ax.set_ylim(lo_, hi_ + 0.28 * (hi_ - lo_))
            ax.legend(frameon=False, fontsize=11, loc="upper center", ncol=3,
                      bbox_to_anchor=(0.5, 1.0), columnspacing=1.2, handletextpad=0.5)
        else:
            ax.legend(frameon=False, fontsize=11)
    fig.suptitle("Architecture x pretraining (mean, 95% CI over test cases and seeds; dots = seeds)", fontsize=12)
    fig.tight_layout(); fig.savefig(out_path, dpi=200, facecolor="white"); plt.close(fig)


def fig_pr(df, P, ref, out_path):
    y = ref.label.values.astype(int)
    grid = np.linspace(0, 1, 101)
    fig, ax = plt.subplots(figsize=(7, 5.5))
    styles = {("resnet18", "imagenet"): ("#1B6B35", "-"), ("resnet18", "ssl"): ("#1B6B35", "--"),
              ("deit_tiny", "imagenet"): ("#6CC070", "-"), ("deit_tiny", "ssl"): ("#6CC070", "--")}
    for (a, i), ids in cell_masks(df).items():
        curves = []
        for r in ids:
            prec, rec, _ = precision_recall_curve(y, P[r])
            curves.append([prec[rec >= g].max() if (rec >= g).any() else 0.0 for g in grid])
        c, ls = styles[(a, i)]
        ax.plot(grid, np.mean(curves, 0), color=c, ls=ls, lw=2.5, label=f"{NICE[a]} + {NICE[i]}")
    ax.axhline(y.mean(), color="gray", ls=":", lw=1.3, label="chance")
    ax.set_xlabel("Recall (lesion)", fontsize=13); ax.set_ylabel("Precision (lesion)", fontsize=13)
    ax.set_title("Precision-recall, mean over seeds", fontsize=15, fontweight="bold")
    ax.set_ylim(0, 1.02); ax.spines[["top", "right"]].set_visible(False); ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(out_path, dpi=200, facecolor="white"); plt.close(fig)


def fig_recall(summary, out_path):
    fig, ax = plt.subplots(figsize=(9, 5))
    labels = [f"{NICE[a]}\n{NICE[i]}" for a in ARCHS for i in INITS]
    x = np.arange(len(labels)); w = 0.36
    les = [summary.loc[(a, i), ("recall_lesion", "mean")] for a in ARCHS for i in INITS]
    les_sd = [summary.loc[(a, i), ("recall_lesion", "std")] for a in ARCHS for i in INITS]
    neg = [summary.loc[(a, i), ("recall_no_lesion", "mean")] for a in ARCHS for i in INITS]
    neg_sd = [summary.loc[(a, i), ("recall_no_lesion", "std")] for a in ARCHS for i in INITS]
    ax.bar(x - w / 2, les, w, yerr=les_sd, color="#1B6B35", capsize=4, label="Lesion recall")
    ax.bar(x + w / 2, neg, w, yerr=neg_sd, color="#9ED9A8", edgecolor="#1B6B35", capsize=4,
           label="No-lesion recall (specificity)")
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=11); ax.set_ylim(0, 1.1)
    ax.set_ylabel("Recall (mean +/- SD over seeds)", fontsize=12)
    ax.set_title("Per-class recall at threshold 0.5", fontsize=15, fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False); ax.legend(frameon=False, loc="lower left")
    fig.tight_layout(); fig.savefig(out_path, dpi=200, facecolor="white"); plt.close(fig)


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs_dir", default="runs")
    ap.add_argument("--out", default="results")
    ap.add_argument("--B", type=int, default=1000, help="bootstrap replicates")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no_seed_resample", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    df, P, ref = load_runs(args.runs_dir)
    y = ref.label.values.astype(int)
    lines = []
    def say(s=""):
        print(s); lines.append(s)

    say(f"Runs used: {len(df)}  | test frames: {len(ref)} ({int(y.sum())} lesion) | "
        f"test cases: {ref.case_id.nunique()}")
    counts = df.groupby(["arch", "init"]).size()
    say("Seeds per cell:\n" + counts.to_string())
    if (counts != 5).any() or len(counts) != 4:
        say("WARNING: expected 4 cells with 5 seeds each.")

    base = dict(macro_f1=macro_f1_from(y, np.zeros_like(y)), pr_auc=y.mean())
    say(f"\nMajority-class baseline: macro-F1 {base['macro_f1']:.3f}, lesion recall 0.000, "
        f"PR-AUC {base['pr_auc']:.3f} (= prevalence), accuracy {1 - y.mean():.3f}")

    mets = ["macro_f1", "recall_lesion", "recall_no_lesion", "pr_auc"]
    summary = df.groupby(["arch", "init"])[mets].agg(["mean", "std", "count"])
    flat = summary.copy(); flat.columns = ["_".join(c) for c in flat.columns]
    flat.round(4).to_csv(os.path.join(args.out, "cell_summary.csv"))
    say("\n=== Cell summary (mean +/- SD over seeds) ===")
    for a in ARCHS:
        for i in INITS:
            r = summary.loc[(a, i)]
            say(f"{NICE[a]:10s} + {NICE[i]:11s} | " + " | ".join(
                f"{m}: {r[(m, 'mean')]:.3f} +/- {r[(m, 'std')]:.3f}" for m in mets))

    say("\n=== Two-way ANOVA on seed-level metrics (seeds = replicates on one fixed test set) ===")
    tabs = [run_anova(df, m) for m in ("macro_f1", "pr_auc")]
    if tabs[0] is None:
        say("statsmodels is not installed: pip install statsmodels   (ANOVA skipped)")
    else:
        anova = pd.concat(tabs)
        anova.round(4).to_csv(os.path.join(args.out, "anova.csv"))
        say(anova.round(4).to_string())

    say(f"\n=== Bootstrap: {args.B} replicates, resampling test cases"
        f"{'' if args.no_seed_resample else ' and seeds'} ===")
    boot, h1 = bootstrap(df, P, ref, args.B, args.seed, not args.no_seed_resample)
    res = summarize_contrasts(boot, args.B)
    res.round(4).to_csv(os.path.join(args.out, "bootstrap_contrasts.csv"), index=False)
    for m in ("macro_f1", "pr_auc"):
        say(f"\n-- {m} (95% percentile CI; p Holm-corrected over 7 contrasts) --")
        for r in res[res.metric == m].itertuples():
            say(f"{r.contrast:52s} {r.estimate:+.3f}  [{r.ci_low:+.3f}, {r.ci_high:+.3f}]  "
                f"p_boot={r.p_boot:.3f}  p_holm={r.p_holm:.3f}")
        say(f"H1 check: P(|pretraining effect| > |architecture effect|) = {np.mean(np.array(h1[m]) > 0):.2f}")

    fig_interaction(df, boot, base, os.path.join(args.out, "fig_interaction.png"))
    fig_pr(df, P, ref, os.path.join(args.out, "fig_pr_curves.png"))
    fig_recall(summary, os.path.join(args.out, "fig_per_class_recall.png"))
    say("\nCaveats: all seeds in a cell fine-tune from ONE pretraining checkpoint per architecture "
        "(pretraining variance is not measured); the test set has few no-lesion videos; "
        "ANOVA p-values ignore test-set sampling. Describe small differences as inconclusive.")
    open(os.path.join(args.out, "report.txt"), "w").write("\n".join(lines))
    print(f"\nSaved everything to {args.out}/")


if __name__ == "__main__":
    main()
