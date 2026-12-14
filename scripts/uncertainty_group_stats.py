"""Grouped uncertainty / calibration statistics from the ARCHIVED models.

Loads the 15 archived best-epoch PI-DL state dicts
(results/trained_models/) and the fold scalers, evaluates every archived
model on its own fold's validation windows (exactly the protocol metrics),
and pools the per-window outputs:

* mean uncertainty u on correctly vs incorrectly classified windows;
* mean u per true class;
* 10-bin reliability data (confidence bin, mean confidence, accuracy);
* per-run accuracy cross-check against results/learning_fold_summary.csv.

Outputs results/uncertainty_group_stats.csv and a JSON summary.  Part of
repository v1.0.2.
"""
import csv
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from sutong_fe import learning as LR  # noqa: E402
from sutong_fe import params as P     # noqa: E402

RESULTS = os.path.join(ROOT, "results")
MODELS = os.path.join(RESULTS, "trained_models")
FEATDIR = os.path.join(ROOT, "data", "features")


def main():
    d = np.load(os.path.join(FEATDIR, "features_windows.npz"))
    X, family, sev = d["X"], d["family"], d["sev_class"]
    Xs = LR.log_transform(X)
    y = np.asarray(sev)
    groups = np.asarray(family)
    folds = LR.group_folds(groups, P.LEARNING["n_folds"])

    # sensor kernel: the archived fold_scalers.npz stores the exact W and
    # sigma_d of the protocol, so the statistics reproduce without the
    # 300 MB record archive
    scalers = np.load(os.path.join(MODELS, "fold_scalers.npz"))
    W = scalers["W"]

    rows = []          # per-window pooled rows
    run_check = []
    for fold_id, (tr, va) in enumerate(folds):
        mu, sd = scalers["mu"][fold_id], scalers["sd"][fold_id]
        Z = LR.apply_scaler(Xs, mu, sd)
        cwt, scal = LR.make_model_inputs(Z)
        for seed in (0, 1, 2):
            f = np.load(os.path.join(MODELS, f"pidl_f{fold_id}_s{seed}.npz"))
            model = LR.PIDL(W)
            model.load_state_dict({k: torch.as_tensor(f[k])
                                   for k in f.files})
            pred, conf, unc, ece, acc = LR.evaluate_pidl(
                model, cwt[va], scal[va], y[va])
            # per-window uncertainty (evaluate_pidl returns the mean only)
            alpha = model(torch.as_tensor(cwt[va], dtype=torch.float32),
                          torch.as_tensor(scal[va], dtype=torch.float32))
            S = alpha.sum(dim=1)
            u_win = (alpha.shape[1] / S).detach().numpy()
            for wi, idx in enumerate(va):
                rows.append([fold_id, seed, wi, int(y[idx]), int(pred[wi]),
                             int(pred[wi] == y[idx]), float(conf[wi]),
                             float(u_win[wi])])
            run_check.append([fold_id, seed, round(acc, 4), round(ece, 4),
                              round(float(u_win.mean()), 4)])

    # cross-check against the archived fold summary
    fs = list(csv.DictReader(open(os.path.join(
        RESULTS, "learning_fold_summary.csv"))))
    mismatch = 0
    for r in run_check:
        ref = next(q for q in fs if int(q["fold"]) == r[0]
                   and int(q["seed"]) == r[1])
        if abs(r[2] - float(ref["val_acc"])) > 1e-4:
            mismatch += 1
    print(f"archived-model accuracy cross-check: {len(run_check)} runs, "
          f"{mismatch} mismatches vs learning_fold_summary.csv")

    arr = np.array(rows)
    y_true, y_pred, correct, conf, u = (arr[:, 3], arr[:, 4], arr[:, 5],
                                         arr[:, 6], arr[:, 7])
    print(f"pooled windows: {len(arr)}")
    print(f"mean u correct  : {u[correct == 1].mean():.3f} "
          f"(n={int((correct == 1).sum())})")
    print(f"mean u incorrect: {u[correct == 0].mean():.3f} "
          f"(n={int((correct == 0).sum())})")
    for c in range(4):
        m = y_true == c
        print(f"mean u class {c}: {u[m].mean():.3f} (n={int(m.sum())})")

    # 10-bin reliability data
    edges = np.linspace(0.0, 1.0, 11)
    bin_rows = []
    ece = 0.0
    for b in range(10):
        lo, hi = edges[b], edges[b + 1]
        m = ((conf > lo) & (conf <= hi)) if b else ((conf >= lo)
                                                    & (conf <= hi))
        if m.any():
            acc_b = correct[m].mean()
            conf_b = conf[m].mean()
            w_b = m.mean()
            ece += w_b * abs(acc_b - conf_b)
            bin_rows.append([f"{lo:.1f}-{hi:.1f}", int(m.sum()),
                             round(float(conf_b), 3), round(float(acc_b), 3),
                             round(float(u[m].mean()), 3)])
            print(f"  bin {lo:.1f}-{hi:.1f}: n={int(m.sum()):4d} "
                  f"conf={conf_b:.3f} acc={acc_b:.3f} u={u[m].mean():.3f}")
    print(f"pooled ECE recomputed: {ece:.3f}")

    with open(os.path.join(RESULTS, "uncertainty_group_stats.csv"), "w",
              newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["fold", "seed", "window", "true_class", "pred_class",
                    "correct", "confidence", "uncertainty_u"])
        w.writerows(rows)

    summary = dict(
        n_windows=int(len(arr)),
        u_correct=round(float(u[correct == 1].mean()), 3),
        n_correct=int((correct == 1).sum()),
        u_incorrect=round(float(u[correct == 0].mean()), 3),
        n_incorrect=int((correct == 0).sum()),
        u_by_class={int(c): round(float(u[y_true == c].mean()), 3)
                    for c in range(4)},
        ece_pooled=round(float(ece), 3),
        reliability_bins=bin_rows,
        run_check=run_check,
        model_crosscheck_mismatches=mismatch,
    )
    with open(os.path.join(RESULTS, "uncertainty_group_summary.json"),
              "w") as fh:
        json.dump(summary, fh, indent=2)
    print("wrote results/uncertainty_group_stats.csv, "
          "uncertainty_group_summary.json")


if __name__ == "__main__":
    main()
