"""Grouped trial-level CV evaluation of the Wi-Fi-only counting pipeline.

TRAIN partition only; the frozen test set is never touched. Per fold, the
StandardScaler and the count classifier (logreg, same recipe as activity-v1)
are refit on train-fold windows only. The persisted PCA context from the
shipped bundle is reused (it was fit on the full train split by the original
training run; identical across folds, mildly optimistic, same caveat as the
shipped model).

Outputs experiments/classroom-proto-20261201/eval-csi-count-cv.json.
"""
import json
import time
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

import phantom_heads_classroom as PHC

OUT = Path("experiments/classroom-proto-20261201")
CLASSES = ["0", "1", "2"]


def main():
    t0 = time.time()
    meta = json.loads(Path(
        "experiments/overnight-20261201/dataset/dataset-meta.json").read_text())
    ds = np.load("experiments/overnight-20261201/dataset/dataset.npz")
    reps = ("common_mode", "pca", "norm_amp")  # activity-v1 shipped CSI reps

    windows = PHC.build_windows(meta, ds, reps, split="train")
    X = np.stack([w["X_csi"] for w in windows])
    y_count = np.array([str(w["count"]) if w.get("count") is not None
                        else ("0" if w["labels"]["occ"] == "EMPTY" else None)
                        for w in windows])
    y_occ = np.array([w["labels"]["occ"] for w in windows])
    groups = np.array([w["tid"] for w in windows])
    keep = np.array([v is not None for v in y_count])
    X, y_count, y_occ, groups = X[keep], y_count[keep], y_occ[keep], groups[keep]
    print(f"windows: {len(X)} | trials: {len(set(groups))} | ctx reps: common_mode+pca+norm_amp")

    n_splits = min(5, min(len(set(groups[y_count == c])) for c in CLASSES),
                   len(set(groups)))
    n_splits = max(2, n_splits)
    gkf = GroupKFold(n_splits=n_splits)
    yp_cnt = np.empty_like(y_count)
    yp_occ = np.empty_like(y_occ)
    for tr, te in gkf.split(X, y_count, groups):
        sc = StandardScaler().fit(X[tr])
        clf = LogisticRegression(max_iter=2000, C=1.0, class_weight="balanced")
        clf.fit(sc.transform(X[tr]), y_count[tr])
        yp_cnt[te] = clf.predict(sc.transform(X[te]))
        occ = LogisticRegression(max_iter=2000, class_weight="balanced")
        occ.fit(sc.transform(X[tr]), y_occ[tr])
        yp_occ[te] = occ.predict(sc.transform(X[te]))

    ytrue = y_count.astype(int)
    ypred = yp_cnt.astype(int)
    res = dict(
        schema="phantom-classroom-eval-v1",
        created_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        evaluation="grouped trial-level CV on TRAIN partition only (GroupKFold by trial)",
        frozen_test_touched=False,
        pipeline="CSI-only: common_mode+pca+norm_amp (activity-v1 reps), StandardScaler + logreg refit per fold",
        n_windows=int(len(X)), n_trials=int(len(set(groups))), n_splits=n_splits,
        count=dict(
            classes=CLASSES,
            accuracy=round(float(accuracy_score(ytrue, ypred)), 4),
            macro_f1=round(float(f1_score(ytrue, ypred, average="macro")), 4),
            mae=round(float(np.mean(np.abs(ytrue - ypred))), 4),
            confusion_matrix=confusion_matrix(ytrue, ypred, labels=[0, 1, 2]).tolist()),
        occ=dict(
            balanced_note="EMPTY vs OCCUPIED",
            accuracy=round(float(accuracy_score(y_occ, yp_occ)), 4),
            macro_f1=round(float(f1_score(y_occ, yp_occ, average="macro")), 4)),
        caveats=[
            "PCA context reused from the shipped bundle (fit on full train split; identical across folds, mildly optimistic).",
            "Window-level metrics; occupancy decisions in the app add temporal hysteresis on top.",
            "Train partition only: two-person and transition classes have no frozen-test coverage.",
        ])
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "eval-csi-count-cv.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res["count"], indent=1))
    print("occ:", json.dumps(res["occ"]))
    print(f"-> {OUT / 'eval-csi-count-cv.json'} ({time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()
