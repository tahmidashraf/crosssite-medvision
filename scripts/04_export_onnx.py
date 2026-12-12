"""Train the final dermoscopy head on all four sites and export backbone + head as one ONNX model
for the in-browser demo.

The exported graph takes a float32 tensor (N, 3, 224, 224) that has already been colour-corrected,
centre-cropped, resized and ImageNet-normalised (the web page does this in JavaScript), and returns
the probability of a malignant lesion.

usage: python scripts/04_export_onnx.py <data_dir> [variant]   (default variant: colour_constancy)
"""
import json
import os
import sys

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from medcv.backbone import Backbone  # noqa: E402

DATA = sys.argv[1]
VARIANT = sys.argv[2] if len(sys.argv) > 2 else "colour_constancy"
ROOT = os.path.join(os.path.dirname(__file__), "..")

meta = pd.read_csv(os.path.join(DATA, "HAM10000_metadata.tab"), sep=None, engine="python")
d = np.load(os.path.join(DATA, f"emb_derm_{VARIANT}.npz"))
m = meta.set_index("image_id").loc[d["ids"]]
X, y = d["X"], m["dx"].isin({"mel", "bcc", "akiec"}).astype(int).values

C = 0.01
sc = StandardScaler().fit(X)
lr = LogisticRegression(C=C, class_weight="balanced", max_iter=3000).fit(sc.transform(X), y)
w = (lr.coef_[0] / sc.scale_).astype(np.float32)
b = np.float32(lr.intercept_[0] - np.sum(lr.coef_[0] * sc.mean_ / sc.scale_))


class Full(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.bb = Backbone()
        self.head = torch.nn.Linear(576, 1)
        with torch.no_grad():
            self.head.weight.copy_(torch.from_numpy(w)[None])
            self.head.bias.fill_(float(b))

    def forward(self, x):
        return torch.sigmoid(self.head(self.bb(x)))


net = Full().eval()
x = torch.randn(1, 3, 224, 224)
out = os.path.join(ROOT, "docs", "model", "derm_malignancy.onnx")
os.makedirs(os.path.dirname(out), exist_ok=True)
torch.onnx.export(net, x, out, input_names=["image"], output_names=["p_malignant"],
                  dynamic_axes={"image": {0: "n"}, "p_malignant": {0: "n"}}, opset_version=17,
                  dynamo=False)

# check the exported model against PyTorch on real embeddings' source images is done in the
# web check; here compare on random input
import onnxruntime as ort  # noqa: E402
s = ort.InferenceSession(out, providers=["CPUExecutionProvider"])
diff = abs(s.run(None, {"image": x.numpy()})[0] - net(x).detach().numpy()).max()
print(f"exported {out} ({os.path.getsize(out) / 1e6:.1f} MB), max |onnx - torch| = {diff:.2e}")
json.dump({"variant": VARIANT, "C": C, "n_train": int(len(y)), "n_malignant": int(y.sum()),
           "trained_on": "all four HAM10000 acquisition sources"},
          open(os.path.join(ROOT, "docs", "model", "model_card.json"), "w"), indent=1)
