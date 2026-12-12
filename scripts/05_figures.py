"""Figures for the README and the project page, built only from results/*.json."""
import json
import os
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
R = json.load(open(os.path.join(ROOT, "results", "derm_results.json")))
X = json.load(open(os.path.join(ROOT, "results", "cxr_results.json")))
ASSETS = os.path.join(ROOT, "docs", "assets")
os.makedirs(ASSETS, exist_ok=True)
SITES = ["rosendahl", "vidir_modern", "vidir_molemax", "vienna_dias"]
VLAB = {"raw": "Raw", "colour_constancy": "Colour constancy",
        "hair_removal_colour_constancy": "Hair removal + colour constancy"}
COL = {"raw": "#6b7280", "colour_constancy": "#2563eb", "hair_removal_colour_constancy": "#d97706"}
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})

# Fig 1: per-site AUROC, seen in training vs unseen (LOSO), raw vs best preprocessing
fig, ax = plt.subplots(figsize=(7.2, 3.4))
off = {"raw": -0.2, "colour_constancy": 0.0, "hair_removal_colour_constancy": 0.2}
for v in VLAB:
    for i, st in enumerate(SITES):
        seen = R["variants"][v]["grouped"]["per_site_seen"][st]
        loso = R["variants"][v]["loso"][st]
        x = i + off[v]
        ax.plot([x, x], loso["auroc_ci95"], color=COL[v], lw=1.2)
        ax.scatter(x, loso["auroc"], color=COL[v], s=28, zorder=3, label=VLAB[v] if i == 0 else None)
        ax.scatter(x, seen["auroc"], facecolor="white", edgecolor=COL[v], s=28, zorder=3)
ax.set_xticks(range(4))
ax.set_xticklabels([R["sites"][s].replace(" (", "\n(") for s in SITES])
ax.set_ylabel("AUROC")
ax.set_title("Filled: site unseen in training (leave-one-site-out, 95% CI).  Open: site seen in training.",
             fontsize=8.5, loc="left")
ax.legend(frameon=False, fontsize=8, loc="lower left", ncol=3)
fig.tight_layout()
fig.savefig(os.path.join(ASSETS, "fig_sites.png"), dpi=200)

# Fig 2: how the evaluation protocol changes the headline number
fig, ax = plt.subplots(figsize=(7.2, 2.8))
prot = [("naive", "Random image split"), ("grouped", "Lesion-grouped CV"), ("loso", "Leave-one-site-out")]
w = 0.26
for j, v in enumerate(VLAB):
    vals = [R["variants"][v]["naive"]["auroc_mean"], R["variants"][v]["grouped"]["auroc_mean"],
            R["variants"][v]["loso_mean_auroc"]]
    bars = ax.bar([i + (j - 1) * w for i in range(3)], vals, w, color=COL[v], label=VLAB[v])
    for bar, val in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.004, f"{val:.3f}", ha="center", fontsize=7)
ax.set_xticks(range(3))
ax.set_xticklabels([p[1] for p in prot])
ax.set_ylim(0.6, 1.0)
ax.set_ylabel("Mean AUROC")
ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper right")
fig.tight_layout()
fig.savefig(os.path.join(ASSETS, "fig_protocols.png"), dpi=200)

# Fig 3: chest X-ray preprocessing
fig, ax = plt.subplots(figsize=(3.6, 2.6))
for i, (k, lab) in enumerate([("raw", "Raw"), ("clahe", "CLAHE")]):
    r = X["variants"][k]
    ax.plot([i, i], r["auroc_ci95"], color="#2563eb")
    ax.scatter(i, r["auroc"], color="#2563eb", zorder=3)
    ax.text(i + 0.08, r["auroc"], f"{r['auroc']:.3f}", va="center", fontsize=8)
ax.set_xticks([0, 1])
ax.set_xticklabels(["Raw", "CLAHE"])
ax.set_xlim(-0.5, 1.6)
ax.set_ylabel("Test AUROC (95% CI)")
ax.set_title("PneumoniaMNIST chest X-ray", fontsize=9, loc="left")
fig.tight_layout()
fig.savefig(os.path.join(ASSETS, "fig_cxr.png"), dpi=200)

for f in ["derm_results.json", "cxr_results.json"]:
    shutil.copy(os.path.join(ROOT, "results", f), os.path.join(ROOT, "docs", f))
print("figures written to docs/assets")
