"""Export a stratified random set of PneumoniaMNIST TEST images (never used for training) as PNG files for
the validation page's demo, keeping the test split's class ratio.

usage: python scripts/08_demo_set.py <data_dir> [n]   (default n = 80)
"""
import json
import os
import sys

import cv2
import numpy as np

DATA = sys.argv[1]
N = int(sys.argv[2]) if len(sys.argv) > 2 else 80
ROOT = os.path.join(os.path.dirname(__file__), "..")
OUT = os.path.join(ROOT, "docs", "samples", "cxr_set")
os.makedirs(OUT, exist_ok=True)
D = np.load(os.path.join(DATA, "pneumoniamnist_128.npz"))
y = D["test_labels"].ravel()
rng = np.random.default_rng(2026)
n_pos = round(N * y.mean())
idx = np.concatenate([rng.choice(np.where(y == 1)[0], n_pos, replace=False),
                      rng.choice(np.where(y == 0)[0], N - n_pos, replace=False)])
manifest = []
for i in sorted(idx):
    fn = f"test_{i:03d}.png"
    cv2.imwrite(os.path.join(OUT, fn), D["test_images"][i])
    manifest.append({"file": f"cxr_set/{fn}", "label": int(y[i])})
json.dump(manifest, open(os.path.join(OUT, "manifest.json"), "w"))
print(f"{len(manifest)} images, {n_pos} pneumonia, {N - n_pos} normal")
