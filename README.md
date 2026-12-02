Architecture or Pretraining? Endometriosis Identification in Gynecologic Laparoscopy

Code for the individual research project (CECS 385 / DATA 375) "Architecture or Pretraining? A Controlled Factorial Study of Architecture Selection versus Self-Supervised Pretraining for Endometriosis Identification in Gynecologic Laparoscopy."

Author: Ella Kendall

Research question

Does self-supervised pretraining on unlabeled laparoscopic frames improve endometriosis lesion identification more than choosing a convolutional network over a vision transformer?

A 2×2 factorial design crosses two factors:

	ImageNet weights	DINO-style continued pretraining
ResNet-18	cell 1	cell 2
DeiT-Tiny	cell 3	cell 4

Each cell is fine-tuned with 5 seeds under one identical recipe and evaluated on held-out surgeries with macro-F1, lesion recall and PR-AUC. Effects are estimated with a two-way ANOVA and a case-level bootstrap with Holm correction.

Scope note: a label-fraction sweep and a random-vs-case-wise split comparison were planned but dropped for time. train.py still supports --label_frac and --split random, but they were not run and are not reported.

Data (not included)

The datasets are not in this repository. Their licenses do not allow redistribution, so obtain them yourself and point the code at them.

GLENDA v1.5: labeled frames (lesion frames from endometriosis surgeries and "no pathology" frames). Used for all fine-tuning and evaluation. Annotation masks are excluded.
LapGyn4 v1.2: unlabeled gynecologic laparoscopy images. Used only for self-supervised pretraining (40,000 sampled, 25,000 used).

Please cite and follow the terms of both datasets (see References in the report).

Repository layout
File	Purpose
common.py	Shared config: dataset paths, path-parsing regexes, image size, seeds, split settings
02_case_table.py	Lists GLENDA images, assigns labels, and builds case/video group IDs
03_preprocess.py	Resizes and recompresses frames once (256×256 JPEG); samples LapGyn4
04_make_splits.py	Creates the frozen case-wise train/val/test split and the SSL pool
check_shortcuts.py	Checks whether classes are separable by trivial cues (image size, thumbnails)
pretrain_ssl.py	Self-supervised continued pretraining (DINO for both architectures; MoCo v2 also implemented but not used)
train.py	Shared fine-tuning and evaluation script used for every cell
analyze.py	ANOVA, bootstrap contrasts, summary tables and figures
endo_colab_runner.ipynb	Colab notebook that runs the full pipeline on a GPU
Setup

Python 3.10+ and a CUDA GPU are recommended for training. Preprocessing and analysis run on CPU.

bash
pip install torch torchvision timm scikit-learn pandas numpy pillow matplotlib statsmodels tqdm
Reproducing the results

Set the data locations first, either by editing common.py or with environment variables:

bash
export GLENDA_DIR=/path/to/GLENDA
export LAPGYN4_DIR=/path/to/LapGyn4
1. Data pipeline (CPU)
bash
python 02_case_table.py     # labels + group IDs -> data/glenda_cases.csv
python check_shortcuts.py   # optional sanity check (reported AUC: 0.44)
python 03_preprocess.py     # resized frames -> data/processed/
python 04_make_splits.py    # frozen splits -> data/splits.csv, data/ssl_pool.csv

04_make_splits.py refuses to overwrite an existing split unless you pass --force. Splits are grouped by surgery/video (117 groups) with StratifiedGroupKFold (7 folds, seed 42), so no surgery appears in more than one of train, val and test. The test set has 1,896 frames, of which 53 are lesion frames from 17 groups, plus 3 lesion-free videos.

2. Self-supervised pretraining (GPU, one run per architecture)
bash
python pretrain_ssl.py --arch resnet18  --method dino --epochs 30 --max_images 25000
python pretrain_ssl.py --arch deit_tiny --method dino --epochs 30 --max_images 25000

Both start from ImageNet weights and continue pretraining on the 25,000-frame pool. Checkpoints are written to ckpt/ (a non-default method gets its own suffix, e.g. ssl_resnet18_dino.pt). Progress is saved every epoch and resumed automatically after a disconnect unless --fresh is given.

3. Fine-tuning (GPU, 5 seeds × 4 cells)
bash
for seed in 0 1 2 3 4; do
  python train.py --arch resnet18  --init imagenet                   --seed $seed
  python train.py --arch deit_tiny --init imagenet                   --seed $seed
  python train.py --arch resnet18  --init ckpt/ssl_resnet18_dino.pt  --seed $seed
  python train.py --arch deit_tiny --init ckpt/ssl_deit_tiny.pt      --seed $seed
done
python train.py --majority_baseline

Use the actual checkpoint filenames that pretrain_ssl.py wrote to ckpt/. Fixed recipe for all runs: class-weighted cross-entropy, AdamW (lr 1e-4, weight decay 0.05), 15 epochs, batch size 64, best epoch chosen by validation PR-AUC, threshold 0.5 for macro-F1. Each run writes metrics.json and test_preds.csv to runs/<arch>__<init>__<split>__fracNN__seedN/.

4. Analysis (CPU)
bash
python analyze.py --runs_dir runs --out results

Outputs in results/: report.txt, cell_summary.csv, anova.csv, bootstrap_contrasts.csv, fig_interaction.png, fig_pr_curves.png, fig_per_class_recall.png.

Running on Colab

endo_colab_runner.ipynb mounts Google Drive, clones this repo, unpacks the processed data, symlinks runs/ and ckpt/ to Drive (so results survive disconnects), and runs steps 2–4. Edit REPO_URL, DATA_ZIP and DRIVE_OUT in the first cells. Skip the label-fraction and random-split cells. Reference timings on a T4: about 22 minutes per fine-tuning run and about 10 minutes per DINO epoch.

Main results

Test performance at threshold 0.5, mean over 5 seeds (the baseline predicts "no lesion" for every frame):

Cell	Macro-F1	Lesion recall	PR-AUC
Majority-class baseline	0.493	0.000	0.028
ResNet-18 + ImageNet	0.364	0.947	0.502
ResNet-18 + SSL	0.413	0.925	0.593
DeiT-Tiny + ImageNet	0.502	0.842	0.280
DeiT-Tiny + SSL	0.287	0.955	0.282

No contrast survived Holm correction (all adjusted p ≥ 0.28). Pretraining changed macro-F1 by −0.055 (95% CI −0.145 to +0.039) and architecture by +0.004 (−0.054 to +0.068). I found no evidence that continued pretraining matters more than architecture choice.

Limitations
Only 3 lesion-free videos in the test set, so no-lesion recall rests on very few surgeries.
One pretraining run per architecture, so pretraining variance is not measured.
Large seed-to-seed variation, and results are not bit-for-bit reproducible across sessions or hardware (non-deterministic GPU kernels).
One dataset family, with no external validation. This is a research prototype and is not a clinical tool.
AI use

AI assistance was used for code, debugging and drafting; see the AI Use Statement in the report.

License and citation

Code: add your preferred license here (for example MIT). Datasets remain under their own licenses. Cite the report as: E. Kendall, "Architecture or Pretraining? A Controlled Factorial Study of Architecture Selection versus Self-Supervised Pretraining for Endometriosis Identification in Gynecologic Laparoscopy," CECS 385 / DATA 375 project report, 2026.
