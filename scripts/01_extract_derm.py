"""Embed every HAM10000 dermoscopy image under each preprocessing variant.

usage: python scripts/01_extract_derm.py <data_dir>
<data_dir> holds HAM10000_metadata.tab and the unzipped images (any sub-folder).
Writes <data_dir>/emb_derm_<variant>.npz with arrays `ids` and `X` (N x 576).
"""
import glob
import os
import sys
import time

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from medcv.backbone import Backbone, embed  # noqa: E402
from medcv.preprocess import DERM_VARIANTS, center_resize, to_tensor_batch  # noqa: E402

DATA = sys.argv[1]
meta = pd.read_csv(os.path.join(DATA, "HAM10000_metadata.tab"), sep=None, engine="python")
paths = {os.path.splitext(os.path.basename(p))[0]: p
         for p in glob.glob(os.path.join(DATA, "**", "ISIC_*.jpg"), recursive=True)}
ids = [i for i in meta["image_id"] if i in paths]
print(f"{len(ids)} of {len(meta)} images found", flush=True)

model = Backbone()
BS = 64
for name, fn in DERM_VARIANTS.items():
    out = os.path.join(DATA, f"emb_derm_{name.replace('+', '_')}.npz")
    if os.path.exists(out):
        print("skip", out)
        continue
    t0, feats = time.time(), []
    for s in range(0, len(ids), BS):
        imgs = []
        for i in ids[s:s + BS]:
            im = cv2.cvtColor(cv2.imread(paths[i]), cv2.COLOR_BGR2RGB)
            imgs.append(center_resize(fn(im), 224))
        feats.append(embed(model, to_tensor_batch(imgs)))
        if s % 1280 == 0:
            print(f"  {name}: {s}/{len(ids)}  {time.time() - t0:.0f}s", flush=True)
    np.savez_compressed(out, ids=np.array(ids), X=np.concatenate(feats).astype(np.float32))
    print(f"{name}: done in {time.time() - t0:.0f}s", flush=True)
