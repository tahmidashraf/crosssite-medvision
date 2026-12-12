"""Train the chest X-ray pneumonia head on PneumoniaMNIST (train + validation) and export backbone +
head as one ONNX model, plus a few official test images for the web demo.

The model expects what the web page produces: a grayscale image, centre-cropped, area-resized to
128 x 128 (the PneumoniaMNIST resolution), bilinearly resized to 224 x 224, copied to three channels
and ImageNet-normalised. The regularisation strength is the one selected on the validation split in
results/cxr_results.json (raw images).

usage: python scripts/07_export_cxr_onnx.py <data_dir>
"""
import json
import os
import sys

import cv2
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from medcv.backbone import Backbone, embed  # noqa: E402
from medcv.preprocess import to_tensor_batch  # noqa: E402

DATA = sys.argv[1]
ROOT = os.path.join(os.path.dirname(__file__), "..")
D = np.load(os.path.join(DATA, "pneumoniamnist_128.npz"))
C = json.load(open(os.path.join(ROOT, "results", "cxr_results.json")))["variants"]["raw"]["C"]
bb = Backbone()


def prep(g):
    return cv2.cvtColor(cv2.resize(g, (224, 224), interpolation=cv2.INTER_LINEAR), cv2.COLOR_GRAY2RGB)


def feats(imgs):
    return np.concatenate([embed(bb, to_tensor_batch([prep(g) for g in imgs[s:s + 128]]))
                           for s in range(0, len(imgs), 128)])


Xtr = feats(np.concatenate([D["train_images"], D["val_images"]]))
ytr = np.concatenate([D["train_labels"], D["val_labels"]]).ravel()
Xte, yte = feats(D["test_images"]), D["test_labels"].ravel()
sc = StandardScaler().fit(Xtr)
lr = LogisticRegression(C=C, class_weight="balanced", max_iter=3000).fit(sc.transform(Xtr), ytr)
p_te = lr.predict_proba(sc.transform(Xte))[:, 1]
print(f"C={C}  test AUROC={roc_auc_score(yte, p_te):.4f}")
w = (lr.coef_[0] / sc.scale_).astype(np.float32)
b = float(lr.intercept_[0] - np.sum(lr.coef_[0] * sc.mean_ / sc.scale_))


class Full(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.bb = Backbone()
        self.head = torch.nn.Linear(576, 1)
        with torch.no_grad():
            self.head.weight.copy_(torch.from_numpy(w)[None])
            self.head.bias.fill_(b)

    def forward(self, x):
        return torch.sigmoid(self.head(self.bb(x)))


net = Full().eval()
out = os.path.join(ROOT, "docs", "model", "cxr_pneumonia.onnx")
x = torch.randn(1, 3, 224, 224)
torch.onnx.export(net, x, out, input_names=["image"], output_names=["p_pneumonia"],
                  dynamic_axes={"image": {0: "n"}, "p_pneumonia": {0: "n"}}, opset_version=17, dynamo=False)

# sample images: three normal and three pneumonia cases from the official TEST split (never trained on)
sdir = os.path.join(ROOT, "docs", "samples", "cxr")
os.makedirs(sdir, exist_ok=True)
rng = np.random.default_rng(11)
manifest = []
for lab, name in [(0, "Normal"), (1, "Pneumonia")]:
    for i in rng.choice(np.where(yte == lab)[0], 3, replace=False):
        fn = f"pneumoniamnist_test_{i:03d}.png"
        cv2.imwrite(os.path.join(sdir, fn), D["test_images"][i])
        manifest.append({"file": f"cxr/{fn}", "label": name, "p_reference": round(float(p_te[i]), 4),
                         "split": "PneumoniaMNIST official test split (not used for training)"})
json.dump(manifest, open(os.path.join(sdir, "samples.json"), "w"), indent=1)
json.dump({"task": "pneumonia vs normal, paediatric chest X-ray", "C": C, "n_train": int(len(ytr)),
           "test_auroc": float(roc_auc_score(yte, p_te))},
          open(os.path.join(ROOT, "docs", "model", "cxr_model_card.json"), "w"), indent=1)
print(manifest)
