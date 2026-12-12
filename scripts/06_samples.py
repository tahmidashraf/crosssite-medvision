"""Copy a few HAM10000 images (resized to 300 px wide) into docs/samples/derm for the web demo and
store the Python pipeline's prediction for each, so the page can show browser/Python agreement.

These images were part of the demo model's training data (it is trained on all four sites), so the
demo shows how the model behaves, not its accuracy.

usage: python scripts/06_samples.py <data_dir>
"""
import glob
import json
import os
import shutil
import sys

import cv2
import onnxruntime as ort
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from medcv.preprocess import center_resize, shades_of_gray, to_tensor_batch  # noqa: E402

DATA = sys.argv[1]
ROOT = os.path.join(os.path.dirname(__file__), "..")
OUT = os.path.join(ROOT, "docs", "samples", "derm")
for old in glob.glob(os.path.join(ROOT, "docs", "samples", "ISIC_*.jpg")) + \
        [os.path.join(ROOT, "docs", "samples", "samples.json")]:
    if os.path.exists(old):
        os.remove(old)
os.makedirs(OUT, exist_ok=True)
LAB = {"mel": "Melanoma", "bcc": "Basal cell carcinoma", "akiec": "Actinic keratosis",
       "nv": "Melanocytic naevus", "bkl": "Benign keratosis", "df": "Dermatofibroma", "vasc": "Vascular lesion"}
MAL = {"mel", "bcc", "akiec"}
SITE = {"rosendahl": "Queensland, Australia", "vidir_modern": "Vienna, ViDIR",
        "vidir_molemax": "Vienna, MoleMax", "vienna_dias": "Vienna, DIAS"}
meta = pd.read_csv(os.path.join(DATA, "HAM10000_metadata.tab"), sep=None, engine="python")
paths = {os.path.splitext(os.path.basename(p))[0]: p
         for p in glob.glob(os.path.join(DATA, "**", "ISIC_*.jpg"), recursive=True)}
plan = [("rosendahl", "mel"), ("rosendahl", "nv"), ("rosendahl", "bcc"), ("vidir_modern", "mel"),
        ("vidir_modern", "nv"), ("vidir_modern", "bkl"), ("vienna_dias", "mel"), ("vienna_dias", "nv")]
sess = ort.InferenceSession(os.path.join(ROOT, "docs", "model", "derm_malignancy.onnx"),
                            providers=["CPUExecutionProvider"])
manifest = []
for site, dx in plan:
    r = meta[(meta.dataset == site) & (meta.dx == dx)].sample(1, random_state=7).iloc[0]
    im = cv2.imread(paths[r.image_id])
    h, w = im.shape[:2]
    im = cv2.resize(im, (300, round(300 * h / w)), interpolation=cv2.INTER_AREA)
    fn = f"{r.image_id}.jpg"
    cv2.imwrite(os.path.join(OUT, fn), im, [cv2.IMWRITE_JPEG_QUALITY, 92])
    rgb = cv2.cvtColor(cv2.imread(os.path.join(OUT, fn)), cv2.COLOR_BGR2RGB)
    p = float(sess.run(None, {"image": to_tensor_batch([center_resize(shades_of_gray(rgb), 224)])})[0][0, 0])
    manifest.append({"file": f"derm/{fn}", "dx": dx, "label": LAB[dx], "malignant": dx in MAL,
                     "site": SITE[site], "age": None if pd.isna(r.age) else int(r.age), "sex": r.sex,
                     "localization": r.localization, "confirmation": r.dx_type, "p_reference": round(p, 4)})
json.dump(manifest, open(os.path.join(OUT, "samples.json"), "w"), indent=1)
print(json.dumps(manifest, indent=1))
