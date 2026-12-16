"""Rebuild leakage-free pneumonia splits from data/resized_originals (non-augmented, 224px).

Finding: the legacy `train/` folder contains copies of every val/test file, so the official
test set = the files in `test/`, and everything else in `train/` is the pool. The pool is split
into train/val by patient (grouped, stratified), so one patient never appears in both.
"""
import re
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "data" / "resized_originals"


def patient(name: str) -> str:
    m = re.match(r"person(\d+)_", name)
    if m:
        return f"P{m.group(1)}"
    m = re.search(r"IM-(\d+)", name)
    return f"N{m.group(1)}" if m else name


def listing(split):
    rows = [(str(p.relative_to(ROOT)), c, patient(p.name), p.name)
            for c in ("NORMAL", "PNEUMONIA") for p in sorted((D / split / c).glob("*.jpeg"))]
    return pd.DataFrame(rows, columns=["path", "label", "patient", "name"])


def main():
    legacy_train, test, val = listing("train"), listing("test"), listing("val")
    pool = legacy_train[~legacy_train.name.isin(set(test.name) | set(val.name))].copy()
    # one patient can have several files, and test patients may reappear in the pool
    shared = set(pool.patient) & set(test.patient)
    pool = pool[~pool.patient.isin(shared)]
    y = (pool.label == "PNEUMONIA").astype(int)
    sgkf = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=42)  # ~14% val
    tr_idx, va_idx = next(sgkf.split(pool, y, pool.patient))
    pool.iloc[tr_idx].assign(split="train").to_csv(ROOT / "data" / "train.csv", index=False)
    pool.iloc[va_idx].assign(split="val").to_csv(ROOT / "data" / "val.csv", index=False)
    test.assign(split="test").to_csv(ROOT / "data" / "test.csv", index=False)
    tr, va = pool.iloc[tr_idx], pool.iloc[va_idx]
    lines = ["# Pneumonia split audit", "",
             f"- legacy train folder: {len(legacy_train)} files, of which {legacy_train.name.isin(test.name).sum()} are also in test/",
             f"- patients shared between pool and official test: {len(shared)} (dropped from train/val: kept test intact)",
             "", "| split | NORMAL | PNEUMONIA | patients |", "|---|---|---|---|"]
    for n, d in (("train", tr), ("val", va), ("test", test)):
        lines.append(f"| {n} | {(d.label=='NORMAL').sum()} | {(d.label=='PNEUMONIA').sum()} | {d.patient.nunique()} |")
    assert not set(tr.patient) & set(va.patient) and not set(tr.patient) & set(test.patient)
    (ROOT / "reports" / "split_audit.md").write_text("\n".join(lines), encoding="utf8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
