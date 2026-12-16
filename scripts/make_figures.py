"""Figures: confusion matrices + ROC (seed 42, all backbones) and DenseNet121 Grad-CAM on test images."""
import sys
from pathlib import Path

import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import confusion_matrix, roc_curve

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from benchmark import EVAL_TF, build  # noqa: E402

OUT = ROOT / "figures"; OUT.mkdir(exist_ok=True)
te = pd.read_csv(ROOT / "data" / "test.csv"); y = (te.label == "PNEUMONIA").to_numpy().astype(int)
M = ["alexnet", "densenet121", "efficientnet", "resnet"]
P = {m: np.load(ROOT / "results" / f"{m}_s42_test_probs.npy") for m in M}

fig, ax = plt.subplots(1, 4, figsize=(14, 3.4))
for a, m in zip(ax, M):
    cm = confusion_matrix(y, P[m] >= 0.5); pct = cm / cm.sum(1, keepdims=True); a.imshow(pct, cmap="Blues", vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            a.text(j, i, f"{cm[i, j]}\n{100*pct[i, j]:.0f}%", ha="center", va="center", color="white" if pct[i, j] > .5 else "black")
    a.set_xticks([0, 1], ["Normal", "Pneumonia"]); a.set_yticks([0, 1], ["Normal", "Pneumonia"]); a.set_title(m); a.set_xlabel("predicted")
ax[0].set_ylabel("true"); plt.suptitle("Official test set, seed 42, threshold 0.5"); plt.tight_layout(); plt.savefig(OUT / "pneumonia_confusion.png", dpi=110); plt.close()

plt.figure(figsize=(5, 4.2))
for m in M:
    f, t, _ = roc_curve(y, P[m]); plt.plot(f, t, label=m)
plt.plot([0, 1], [0, 1], "k:"); plt.xlabel("false positive rate"); plt.ylabel("recall (pneumonia)"); plt.title("ROC, official test, seed 42"); plt.legend(); plt.tight_layout()
plt.savefig(OUT / "pneumonia_roc.png", dpi=110); plt.close()

# Grad-CAM on the last DenseNet121 feature map; 2 examples each of TP, TN, FP, FN
model = build("densenet121"); model.load_state_dict(torch.load(ROOT / "models" / "densenet121_s42.pt")); model.eval().cuda()
pred = (P["densenet121"] >= 0.5).astype(int); rng = np.random.default_rng(0); idx = []
for t, p in ((1, 1), (0, 0), (0, 1), (1, 0)):
    c = np.where((y == t) & (pred == p))[0]; idx += list(rng.choice(c, 2, replace=False))
fig, ax = plt.subplots(2, 8, figsize=(16, 4.6))
for k, i in enumerate(idx):
    img = Image.open(ROOT / te.path[i]).convert("RGB"); x = EVAL_TF(img)[None].cuda()
    feats = model.features(x); feats.retain_grad()
    logit = model.classifier(torch.nn.functional.adaptive_avg_pool2d(torch.relu(feats), 1).flatten(1))
    logit[0, 1].backward()
    cam = torch.relu((feats.grad.mean((2, 3), keepdim=True) * feats).sum(1))[0].detach().cpu().numpy()
    cam = np.array(Image.fromarray(cam / (cam.max() + 1e-8)).resize((224, 224), Image.BILINEAR))
    lab = f"{'Pneu' if y[i] else 'Normal'} -> {'Pneu' if pred[i] else 'Normal'}"
    ax[0, k].imshow(img); ax[0, k].set_title(lab, fontsize=9); ax[1, k].imshow(img); ax[1, k].imshow(cam, cmap="jet", alpha=0.45)
    for r in (0, 1):
        ax[r, k].axis("off")
plt.suptitle("DenseNet121 Grad-CAM (true -> predicted): TP, TN, FP, FN pairs"); plt.tight_layout(); plt.savefig(OUT / "pneumonia_gradcam.png", dpi=100); plt.close()
