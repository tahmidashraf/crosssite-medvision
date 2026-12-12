"""Copy a few HAM10000 images (resized to 300 px) into docs/samples for the web demo.

One benign and one malignant image per site where possible, fixed seed. These images were part
of the demo model's training data, so the demo shows how the model behaves, not its accuracy.

usage: python scripts/06_samples.py <data_dir>
"""
import glob
import json
import os
import sys

import cv2
import pandas as pd

DATA = sys.argv[1]
ROOT = os.path.join(os.path.dirname(__file__), "..")
OUT = os.path.join(ROOT, "docs", "samples")
os.makedirs(OUT, exist_ok=True)
LAB = {"mel": "Melanoma", "bcc": "Basal cell carcinoma", "akiec": "Actinic keratosis",
       "nv": "Melanocytic naevus", "bkl": "Benign keratosis", "df": "Dermatofibroma", "vasc": "Vascular lesion"}
SITE = {"rosendahl": "Queensland", "vidir_modern": "Vienna, ViDIR", "vidir_molemax": "Vienna, MoleMax",
        "vienna_dias": "Vienna, DIAS"}
meta = pd.read_csv(os.path.join(DATA, "HAM10000_metadata.tab"), sep=None, engine="python")
paths = {os.path.splitext(os.path.basename(p))[0]: p
         for p in glob.glob(os.path.join(DATA, "**", "ISIC_*.jpg"), recursive=True)}
picks = []
for site in ["rosendahl", "vidir_modern", "vienna_dias"]:
    for dxs in (["mel"], ["nv"]):
        row = meta[(meta.dataset == site) & meta.dx.isin(dxs)].sample(1, random_state=7).iloc[0]
        picks.append(row)
manifest = []
for r in picks:
    im = cv2.imread(paths[r.image_id])
    h, w = im.shape[:2]
    im = cv2.resize(im, (300, round(300 * h / w)), interpolation=cv2.INTER_AREA)
    cv2.imwrite(os.path.join(OUT, f"{r.image_id}.jpg"), im, [cv2.IMWRITE_JPEG_QUALITY, 90])
    manifest.append({"file": f"{r.image_id}.jpg", "dx": r.dx, "dx_label": LAB[r.dx], "site": SITE[r.dataset]})
json.dump(manifest, open(os.path.join(OUT, "samples.json"), "w"), indent=1)
print(manifest)
