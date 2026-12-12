"""Multi-site validation of a dermoscopy malignancy classifier on HAM10000.

Task: malignant (melanoma, basal cell carcinoma, actinic keratosis / Bowen's) vs benign.
Sites: the four acquisition sources recorded in the HAM10000 metadata
(rosendahl = Queensland, Australia; vidir_modern, vidir_molemax, vienna_dias = Vienna, Austria).

Protocols, each run for every preprocessing variant:
  naive   image-level random 80/20 split, ignores that one lesion has several images (5 seeds)
  grouped lesion-grouped 5-fold CV over all sites pooled (5 seeds); a lesion never spans train/test
  loso    leave-one-site-out: train on three sources, test on the unseen fourth

The head is standardisation + L2 logistic regression (class-balanced) on frozen embeddings;
C is chosen by lesion-grouped inner CV on the training part only.
Intervals are 95% bootstrap CIs that resample lesions (1000 draws).

usage: python scripts/02_eval_derm.py <data_dir>
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import GroupKFold, GridSearchCV, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DATA = sys.argv[1]
OUT = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(OUT, exist_ok=True)
MALIGNANT = {"mel", "bcc", "akiec"}
SITES = ["rosendahl", "vidir_modern", "vidir_molemax", "vienna_dias"]
SITE_LABEL = {"rosendahl": "Queensland (Rosendahl)", "vidir_modern": "Vienna (ViDIR modern)",
              "vidir_molemax": "Vienna (MoleMax)", "vienna_dias": "Vienna (DIAS)"}
VARIANTS = ["raw", "colour_constancy", "hair_removal_colour_constancy"]
SEEDS = [0, 1, 2, 3, 4]
B = 1000

meta = pd.read_csv(os.path.join(DATA, "HAM10000_metadata.tab"), sep=None, engine="python")
meta["y"] = meta["dx"].isin(MALIGNANT).astype(int)


def model():
    pipe = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=3000))
    return pipe


def fit(X, y, groups):
    gs = GridSearchCV(model(), {"logisticregression__C": [0.003, 0.01, 0.03, 0.1]},
                      scoring="roc_auc", cv=GroupKFold(3), n_jobs=-1)
    gs.fit(X, y, groups=groups)
    return gs.best_estimator_


def ece(y, p, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    return float(sum(abs(p[idx == b].mean() - y[idx == b].mean()) * (idx == b).mean()
                     for b in range(bins) if (idx == b).any()))


def boot_ci(y, p, lesions, rng):
    uniq = np.unique(lesions)
    pos = {u: np.where(lesions == u)[0] for u in uniq}
    vals = []
    for _ in range(B):
        take = np.concatenate([pos[u] for u in rng.choice(uniq, len(uniq))])
        if y[take].min() != y[take].max():
            vals.append(roc_auc_score(y[take], p[take]))
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def summarise(y, p, lesions, rng):
    return {"n": int(len(y)), "n_pos": int(y.sum()), "auroc": float(roc_auc_score(y, p)),
            "auroc_ci95": boot_ci(y, p, lesions, rng),
            "bal_acc": float(balanced_accuracy_score(y, p >= 0.5)), "ece": ece(y, p)}


results = {"task": "malignant (mel, bcc, akiec) vs benign", "sites": SITE_LABEL, "variants": {}}
for v in VARIANTS:
    d = np.load(os.path.join(DATA, f"emb_derm_{v}.npz"))
    m = meta.set_index("image_id").loc[d["ids"]].reset_index()
    X, y, les, site = d["X"], m["y"].values, m["lesion_id"].values, m["dataset"].values
    rng = np.random.default_rng(2026)
    R = {}

    # naive image-level split
    aucs = []
    for s in SEEDS:
        tr, te = train_test_split(np.arange(len(y)), test_size=0.2, stratify=y, random_state=s)
        clf = fit(X[tr], y[tr], les[tr])
        aucs.append(roc_auc_score(y[te], clf.predict_proba(X[te])[:, 1]))
    leaked = [len(set(les[te]) & set(les[tr])) for tr, te in
              [train_test_split(np.arange(len(y)), test_size=0.2, stratify=y, random_state=s) for s in SEEDS]]
    R["naive"] = {"auroc_mean": float(np.mean(aucs)), "auroc_sd": float(np.std(aucs)),
                  "lesions_in_both_train_and_test_mean": float(np.mean(leaked))}

    # lesion-grouped pooled CV; keep out-of-fold predictions per site for the "seen site" reference
    aucs, oof_all = [], []
    for s in SEEDS:
        perm = np.random.default_rng(s).permutation(len(y))
        oof = np.zeros(len(y))
        for tr, te in GroupKFold(5).split(X[perm], y[perm], les[perm]):
            tr, te = perm[tr], perm[te]
            oof[te] = fit(X[tr], y[tr], les[tr]).predict_proba(X[te])[:, 1]
        aucs.append(roc_auc_score(y, oof))
        oof_all.append(oof)
    oof = np.mean(oof_all, axis=0)
    R["grouped"] = {"auroc_mean": float(np.mean(aucs)), "auroc_sd": float(np.std(aucs)),
                    "per_site_seen": {st: summarise(y[site == st], oof[site == st], les[site == st], rng)
                                      for st in SITES}}

    # leave-one-site-out
    R["loso"] = {}
    for st in SITES:
        tr, te = site != st, site == st
        p = fit(X[tr], y[tr], les[tr]).predict_proba(X[te])[:, 1]
        R["loso"][st] = summarise(y[te], p, les[te], rng)
    R["loso_mean_auroc"] = float(np.mean([R["loso"][st]["auroc"] for st in SITES]))
    results["variants"][v] = R
    print(v, "naive", round(R["naive"]["auroc_mean"], 3), "grouped", round(R["grouped"]["auroc_mean"], 3),
          "loso", {st: round(R["loso"][st]["auroc"], 3) for st in SITES}, flush=True)

with open(os.path.join(OUT, "derm_results.json"), "w") as f:
    json.dump(results, f, indent=1)
print("wrote results/derm_results.json")
