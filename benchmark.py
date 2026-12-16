"""Shared pneumonia benchmark: one script, same patient-grouped split, same recipe for every backbone.

    uv run python benchmark.py --model densenet121 --seed 42

Writes results/<model>_s<seed>.json and logs the run to MLflow (./mlruns).
Selection (early stopping, threshold) uses val only; test is scored once at the end.
"""
import argparse, json, time
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, matthews_corrcoef,
                             precision_score, recall_score, roc_auc_score, roc_curve)
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms as T

ROOT = Path(__file__).resolve().parent
NORM = T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
TRAIN_TF = T.Compose([T.RandomRotation(7), T.RandomResizedCrop(224, scale=(0.85, 1.0)),
                      T.ColorJitter(0.15, 0.15), T.ToTensor(), NORM])
EVAL_TF = T.Compose([T.ToTensor(), NORM])


class Xray(Dataset):
    def __init__(self, csv, tf):
        self.df, self.tf = pd.read_csv(ROOT / "data" / csv), tf

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        img = Image.open(ROOT / r.path).convert("RGB")
        return self.tf(img), int(r.label == "PNEUMONIA")


def build(name):
    if name == "alexnet":
        m = models.alexnet(weights="IMAGENET1K_V1"); m.classifier[6] = nn.Linear(4096, 2)
    elif name == "densenet121":
        m = models.densenet121(weights="IMAGENET1K_V1"); m.classifier = nn.Linear(1024, 2)
    elif name == "efficientnet":
        m = models.efficientnet_b0(weights="IMAGENET1K_V1"); m.classifier[1] = nn.Linear(1280, 2)
    elif name == "resnet":
        m = models.resnet50(weights="IMAGENET1K_V2"); m.fc = nn.Linear(2048, 2)
    else:
        raise ValueError(name)
    return m


@torch.no_grad()
def predict(model, loader, dev):
    model.eval(); ps, ys = [], []
    for x, y in loader:
        with torch.autocast("cuda", dtype=torch.float16):
            ps.append(torch.softmax(model(x.to(dev)).float(), 1)[:, 1].cpu()); ys.append(y)
    return torch.cat(ps).numpy(), torch.cat(ys).numpy()


def metrics(y, p, thr):
    pred = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
    return dict(threshold=float(thr), accuracy=accuracy_score(y, pred), recall_pneumonia=recall_score(y, pred),
                specificity=tn / (tn + fp), precision=precision_score(y, pred, zero_division=0),
                f1=f1_score(y, pred), mcc=matthews_corrcoef(y, pred), tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp))


def boot_auc(y, p, n=1000, seed=0):
    rng, vals = np.random.default_rng(seed), []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if len(set(y[i])) == 2:
            vals.append(roc_auc_score(y[i], p[i]))
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["alexnet", "densenet121", "efficientnet", "resnet"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    a = ap.parse_args()
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    dev = "cuda"
    tr = Xray("train.csv", TRAIN_TF)
    mk = lambda ds, sh: DataLoader(ds, batch_size=a.bs, shuffle=sh, num_workers=4, pin_memory=True, persistent_workers=True)
    ltr, lva, lte = mk(tr, True), mk(Xray("val.csv", EVAL_TF), False), mk(Xray("test.csv", EVAL_TF), False)
    counts = tr.df.label.value_counts()
    w = torch.tensor([len(tr) / (2 * counts["NORMAL"]), len(tr) / (2 * counts["PNEUMONIA"])], dtype=torch.float32, device=dev)
    model = build(a.model).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    crit, scaler = nn.CrossEntropyLoss(weight=w), torch.amp.GradScaler()
    best, bad, ckpt = -1.0, 0, ROOT / "models" / f"{a.model}_s{a.seed}.pt"
    ckpt.parent.mkdir(exist_ok=True)
    mlflow.set_tracking_uri(f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}"); mlflow.set_experiment("pneumonia-benchmark")
    t0 = time.time()
    with mlflow.start_run(run_name=f"{a.model}_s{a.seed}"):
        mlflow.log_params(vars(a))
        for ep in range(a.epochs):
            model.train()
            for x, y in ltr:
                x, y = x.to(dev, non_blocking=True), y.to(dev)
                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.float16):
                    loss = crit(model(x), y)
                scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            pv, yv = predict(model, lva, dev); auc = roc_auc_score(yv, pv)
            mlflow.log_metric("val_auroc", auc, step=ep); print(f"ep{ep} val_auroc={auc:.4f}", flush=True)
            if auc > best:
                best, bad = auc, 0; torch.save(model.state_dict(), ckpt)
            else:
                bad += 1
                if bad >= a.patience:
                    break
        model.load_state_dict(torch.load(ckpt)); pv, yv = predict(model, lva, dev)
        fpr, tpr, th = roc_curve(yv, pv); thr_val = float(th[np.argmax(tpr - fpr)])  # Youden J on val
        pt, yt = predict(model, lte, dev)
        res = dict(model=a.model, seed=a.seed, epochs_run=ep + 1, minutes=round((time.time() - t0) / 60, 1),
                   val_auroc=best, test_auroc=roc_auc_score(yt, pt), test_auroc_ci95=boot_auc(yt, pt),
                   at_0_5=metrics(yt, pt, 0.5), at_val_threshold=metrics(yt, pt, thr_val))
        mlflow.log_metrics({"test_auroc": res["test_auroc"], "test_f1_0_5": res["at_0_5"]["f1"]})
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / f"{a.model}_s{a.seed}.json").write_text(json.dumps(res, indent=2))
    np.save(ROOT / "results" / f"{a.model}_s{a.seed}_test_probs.npy", pt)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
