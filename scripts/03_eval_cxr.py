"""Radiologic track: paediatric chest X-ray pneumonia detection (PneumoniaMNIST, 128 px).

Compares raw images with CLAHE contrast enhancement, using the same frozen backbone and
logistic head as the dermoscopy track. C is chosen on the official validation split and the
official test split is scored once. PneumoniaMNIST comes from a single hospital, so this track
tests preprocessing only; it cannot measure cross-site generalisation.

usage: python scripts/03_eval_cxr.py <data_dir>   (pneumoniamnist_128.npz is downloaded there)
"""
import json
import os
import sys

import cv2
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from medcv.backbone import Backbone, embed  # noqa: E402
from medcv.preprocess import clahe, to_tensor_batch  # noqa: E402

DATA = sys.argv[1]
OUT = os.path.join(os.path.dirname(__file__), "..", "results")
path = os.path.join(DATA, "pneumoniamnist_128.npz")
if not os.path.exists(path):
    from medmnist import PneumoniaMNIST
    PneumoniaMNIST(split="train", download=True, size=128, root=DATA)
D = np.load(path)
model = Backbone()
VARIANTS = {"raw": lambda g: g, "clahe": clahe}


def features(imgs, fn):
    out = []
    for s in range(0, len(imgs), 128):
        batch = [cv2.cvtColor(cv2.resize(fn(g), (224, 224), interpolation=cv2.INTER_LINEAR),
                              cv2.COLOR_GRAY2RGB) for g in imgs[s:s + 128]]
        out.append(embed(model, to_tensor_batch(batch)))
    return np.concatenate(out)


rng = np.random.default_rng(2026)
res = {"dataset": "PneumoniaMNIST (128 px)", "n": {k: int(len(D[f"{k}_labels"])) for k in ["train", "val", "test"]},
       "variants": {}}
for name, fn in VARIANTS.items():
    F = {k: features(D[f"{k}_images"], fn) for k in ["train", "val", "test"]}
    y = {k: D[f"{k}_labels"].ravel() for k in ["train", "val", "test"]}
    best = max([0.003, 0.01, 0.03, 0.1], key=lambda C: roc_auc_score(
        y["val"], make_pipeline(StandardScaler(), LogisticRegression(C=C, class_weight="balanced", max_iter=3000))
        .fit(F["train"], y["train"]).predict_proba(F["val"])[:, 1]))
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=best, class_weight="balanced", max_iter=3000))
    clf.fit(np.vstack([F["train"], F["val"]]), np.concatenate([y["train"], y["val"]]))
    p = clf.predict_proba(F["test"])[:, 1]
    boots = [roc_auc_score(y["test"][i], p[i]) for i in
             (rng.integers(0, len(p), len(p)) for _ in range(1000))]
    res["variants"][name] = {"C": best, "auroc": float(roc_auc_score(y["test"], p)),
                             "auroc_ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
                             "bal_acc": float(balanced_accuracy_score(y["test"], p >= 0.5))}
    print(name, res["variants"][name], flush=True)

with open(os.path.join(OUT, "cxr_results.json"), "w") as f:
    json.dump(res, f, indent=1)
