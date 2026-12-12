"""Assets for the overview-page animation: real HAM10000 thumbnails from every site (raw and colour-corrected)
and occlusion explanation maps computed with the deployed ONNX model.

Writes docs/assets/anim/{thumb_*.jpg, cc_*.jpg, heat_*.png} and docs/assets/anim/anim.json.
Thumbnails are CC BY-NC 4.0 (HAM10000).

usage: python scripts/09_anim_assets.py <data_dir>
"""
import glob
import json
import os
import sys

import cv2
import numpy as np
import onnxruntime as ort
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from medcv.preprocess import center_resize, shades_of_gray, to_tensor_batch  # noqa: E402

DATA = sys.argv[1]
ROOT = os.path.join(os.path.dirname(__file__), "..")
OUT = os.path.join(ROOT, "docs", "assets", "anim")
os.makedirs(OUT, exist_ok=True)
meta = pd.read_csv(os.path.join(DATA, "HAM10000_metadata.tab"), sep=None, engine="python")
paths = {os.path.splitext(os.path.basename(p))[0]: p
         for p in glob.glob(os.path.join(DATA, "**", "ISIC_*.jpg"), recursive=True)}
sess = ort.InferenceSession(os.path.join(ROOT, "docs", "model", "derm_malignancy.onnx"), providers=["CPUExecutionProvider"])
SITES = ["rosendahl", "vidir_modern", "vidir_molemax", "vienna_dias"]
PLAN = {"rosendahl": ["mel", "nv", "bcc", "bkl"], "vidir_modern": ["mel", "nv", "bkl", "nv"],
        "vidir_molemax": ["nv", "nv", "mel", "bkl"], "vienna_dias": ["mel", "nv", "nv", "mel"]}
LAB = {"mel": "Melanoma", "bcc": "Basal cell carcinoma", "nv": "Naevus", "bkl": "Benign keratosis"}


def occlusion(t, base, patch=40, stride=16):
    heat, cnt = np.zeros((224, 224)), np.zeros((224, 224))
    pos = [(x, y) for y in range(0, 224 - patch + 1, stride) for x in range(0, 224 - patch + 1, stride)]
    for i in range(0, len(pos), 24):
        chunk = pos[i:i + 24]
        b = np.repeat(t, len(chunk), axis=0)
        for k, (x, y) in enumerate(chunk):
            b[k, :, y:y + patch, x:x + patch] = 0
        pr = sess.run(None, {"image": b})[0][:, 0]
        for k, (x, y) in enumerate(chunk):
            heat[y:y + patch, x:x + patch] += base - pr[k]
            cnt[y:y + patch, x:x + patch] += 1
    return heat / np.maximum(cnt, 1)


items = []
for si, site in enumerate(SITES):
    used = set()
    for j, dx in enumerate(PLAN[site]):
        pool = meta[(meta.dataset == site) & (meta.dx == dx) & ~meta.image_id.isin(used)]
        r = pool.sample(1, random_state=31 + j).iloc[0]
        used.add(r.image_id)
        rgb = cv2.cvtColor(cv2.imread(paths[r.image_id]), cv2.COLOR_BGR2RGB)
        sq = center_resize(rgb, 224)
        cc = center_resize(shades_of_gray(rgb), 224)
        name = f"{si}_{j}"
        cv2.imwrite(os.path.join(OUT, f"thumb_{name}.jpg"), cv2.cvtColor(cv2.resize(sq, (160, 160), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 86])
        cv2.imwrite(os.path.join(OUT, f"cc_{name}.jpg"), cv2.cvtColor(cv2.resize(cc, (160, 160), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 86])
        it = {"name": name, "site": site, "dx": dx, "label": LAB[dx], "malignant": dx in ("mel", "bcc")}
        if j == 0:  # one explained case per site
            t = to_tensor_batch([cc])
            p = float(sess.run(None, {"image": t})[0][0, 0])
            h = occlusion(t, p)
            m = max(np.abs(h).max(), 1e-6)
            v = h / m
            rgba = np.zeros((224, 224, 4), np.uint8)
            rgba[..., 0] = np.where(v > 0, 230, 37)
            rgba[..., 1] = np.where(v > 0, 57, 99)
            rgba[..., 2] = np.where(v > 0, 70, 235)
            rgba[..., 3] = (np.clip(np.abs(v), 0, 1) * 210).astype(np.uint8)
            cv2.imwrite(os.path.join(OUT, f"heat_{name}.png"), cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA))
            it.update({"p": round(p, 4), "heat": True, "max_change": round(float(m), 4)})
        items.append(it)
        print(site, dx, it.get("p", ""))
json.dump(items, open(os.path.join(OUT, "anim.json"), "w"), indent=1)
print(len(items), "items;", sum(os.path.getsize(os.path.join(OUT, f)) for f in os.listdir(OUT)) // 1024, "KB")
