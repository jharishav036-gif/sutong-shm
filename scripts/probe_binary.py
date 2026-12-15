"""Binary healthy-vs-damaged logistic probe of the study (v1.0.2).

Specified exactly as documented in Section 8.3 of the revised manuscript:

* Input features: the same log-transformed, fold-standardised 387-dimensional
  window feature matrix used by every model of the learning stage, with the
  standardisation statistics fitted on the training windows of each fold
  only.
* Model: scikit-learn LogisticRegression (lbfgs solver, L2 penalty,
  C = 1.0 default, no class weighting, max_iter = 1000).
* Fold assignment: the identical scenario-level GroupKFold(5) split over
  the 13 damage groups used by the whole learning protocol - the probe is
  never trained on a family it is evaluated on.
* No epochs, no early stopping: the probe is a single deterministic fit per
  fold and is therefore isolated from the best-epoch selection of the deep
  models by construction.
* Healthy-record-split evaluation for the healthy side: the healthy state
  is a single 9-window scenario held out entirely in fold 2's validation,
  and fold 2's training split contains no healthy example, so no probe
  under the strict fold protocol can be trained on healthy windows while
  being evaluated on them.  Each of the three healthy records (3 windows
  each) is therefore held out in turn; the probe trains on the other two
  healthy records plus the fold's damaged training windows, and every
  healthy window is scored exactly once, out of record.

Outputs:
* results/binary_probe.csv - per-configuration detection counts and CIs;
* results/fold_family_composition.csv - per-fold family lists;
* results/binary_probe_summary.json - the numbers quoted in the manuscript.
"""
import csv
import json
import os
import sys

import numpy as np
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from sutong_fe import learning as LR  # noqa: E402

RESULTS = os.path.join(ROOT, "results")
FEATDIR = os.path.join(ROOT, "data", "features")


def clopper_pearson(k, n, alpha=0.05):
    """Two-sided Clopper-Pearson 95% interval."""
    lo = 0.0 if k == 0 else stats.beta.ppf(alpha / 2, k, n - k + 1)
    hi = 1.0 if k == n else stats.beta.ppf(1 - alpha / 2, k + 1, n - k)
    return lo, hi


def wilson(k, n, alpha=0.05):
    z = stats.norm.ppf(1 - alpha / 2)
    p = k / n
    denom = 1 + z ** 2 / n
    centre = (p + z ** 2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n * n)) / denom
    return centre - half, centre + half


def main():
    d = np.load(os.path.join(FEATDIR, "features_windows.npz"))
    X, family, sev = d["X"], d["family"], d["sev_class"]
    rec = d["record"]
    Xs = LR.log_transform(X)
    y_bin = (np.asarray(sev) > 0).astype(int)      # 0 healthy, 1 damaged
    y_bin = np.asarray(y_bin)
    groups = np.asarray(family)
    folds = LR.group_folds(groups, 5)

    # ------------------------------------------------ fold family composition
    codes = np.asarray(d["code"])
    fam_rows = []
    print("== fold composition (families in validation fold) ==")
    for fold_id, (tr, va) in enumerate(folds):
        va_fams = sorted({str(c) for c in codes[va]})
        tr_fams = sorted({str(c) for c in codes[tr]})
        print(f"  fold {fold_id}: val families {va_fams}  "
              f"(train: {len(tr_fams)} families)")
        fam_rows.append([fold_id, "; ".join(va_fams),
                         "; ".join(tr_fams), len(tr), len(va)])
    with open(os.path.join(RESULTS, "fold_family_composition.csv"), "w",
              newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["fold", "val_families", "train_families",
                    "n_train", "n_val"])
        w.writerows(fam_rows)

    healthy_folds = [i for i, (tr, va) in enumerate(folds)
                     if (y_bin[va] == 0).any()]
    print(f"  folds with healthy windows in validation: {healthy_folds}")

    # ------------------------------------------------ per-fold strict probe
    C_GRID = [0.01, 0.1, 1.0, 10.0, 100.0]
    rows = []
    pooled = {}
    print("\n== strict per-fold probe (train on fold train, evaluate on "
          "fold val) ==")
    for fold_id, (tr, va) in enumerate(folds):
        mu, sd = LR.fold_scaler(Xs, tr)
        Z = LR.apply_scaler(Xs, mu, sd)
        n_h_tr = int((y_bin[tr] == 0).sum())
        if n_h_tr == 0:
            print(f"  fold {fold_id}: training split contains NO healthy "
                  f"windows ({n_h_tr}) - a binary probe cannot be fitted "
                  f"under the strict fold protocol (skipped)")
            rows.append([fold_id, "strict", "", n_h_tr,
                         int((y_bin[va] == 1).sum()),
                         int((y_bin[va] == 0).sum()), "", "", "",
                         "not trainable: single-class training split"])
            continue
        for C in C_GRID:
            for cw in (None, "balanced"):
                clf = LogisticRegression(C=C, max_iter=1000,
                                         class_weight=cw)
                clf.fit(Z[tr], y_bin[tr])
                pred = clf.predict(Z[va])
                dam_ok = int(((pred == 1) & (y_bin[va] == 1)).sum())
                dam_n = int((y_bin[va] == 1).sum())
                heal_ok = int(((pred == 0) & (y_bin[va] == 0)).sum())
                heal_n = int((y_bin[va] == 0).sum())
                rows.append([fold_id, "strict", f"C={C},cw={cw}",
                             n_h_tr, dam_ok, dam_n, heal_ok, heal_n,
                             round(100 * dam_ok / dam_n, 1),
                             "" if heal_n == 0 else
                             round(100 * heal_ok / heal_n, 1)])
                if C == 1.0 and cw is None:
                    pooled.setdefault("dam_ok", 0)
                    pooled["dam_ok"] += dam_ok
                    pooled.setdefault("dam_n", 0)
                    pooled["dam_n"] += dam_n
                    print(f"  fold {fold_id} (C=1.0): damaged detected "
                          f"{dam_ok}/{dam_n} "
                          f"({100 * dam_ok / dam_n:.1f}%)")
    dam_ok_def = pooled.get("dam_ok", 0)
    dam_n_def = pooled.get("dam_n", 0)
    print(f"  -> folds 0,1,3,4 pooled (C=1.0): {dam_ok_def}/{dam_n_def} "
          f"({100 * dam_ok_def / dam_n_def:.1f}%)")

    # C-sensitivity on the four trainable folds
    print("\n== C-sensitivity, damaged windows of folds 0,1,3,4 ==")
    for C in C_GRID:
        for cw in (None, "balanced"):
            tot_ok = tot_n = 0
            for fold_id, (tr, va) in enumerate(folds):
                if int((y_bin[tr] == 0).sum()) == 0:
                    continue
                mu, sd = LR.fold_scaler(Xs, tr)
                Z = LR.apply_scaler(Xs, mu, sd)
                clf = LogisticRegression(C=C, max_iter=1000,
                                         class_weight=cw)
                clf.fit(Z[tr], y_bin[tr])
                pred = clf.predict(Z[va])
                tot_ok += int(((pred == 1) & (y_bin[va] == 1)).sum())
                tot_n += int((y_bin[va] == 1).sum())
            print(f"  C={C:6.2f} cw={str(cw):8s}: {tot_ok}/{tot_n} "
                  f"({100 * tot_ok / tot_n:.1f}%)")

    # ------------------------------------ fold-2 healthy-record-split probe
    # The healthy state is held out entirely in fold 2's validation, and
    # fold 2's training split contains no healthy example, so no probe
    # under the strict fold protocol can be trained on healthy windows
    # while being evaluated on them.  Each of the three healthy records
    # is held out in turn; the probe trains on the other two healthy
    # records plus the fold's damaged training windows; every healthy
    # window is scored exactly once, out of record.  The 54 damaged
    # validation windows of the fold are scored in every split.
    print("\n== fold 2 healthy-record-split probe ==")
    tr2, va2 = folds[2]
    mu, sd = LR.fold_scaler(Xs, tr2)
    Z = LR.apply_scaler(Xs, mu, sd)
    dam_val_mask = (y_bin[va2] == 1)
    dam_n = int(dam_val_mask.sum())
    h_recs = sorted(set(rec[va2][~dam_val_mask]))
    rows.append(["2", "healthy-record-split", "see below", 6, "", dam_n,
                 "", 9, "", ""])

    def record_split(C, cw):
        heal_scores, dam_scores = [], []
        h_ok = h_n = 0
        dam_hits = np.zeros(dam_n, dtype=int)
        for r in h_recs:
            h_tr = np.where((y_bin == 0) & (rec != r))[0]
            train_idx = np.concatenate([tr2, h_tr])
            clf = LogisticRegression(C=C, max_iter=1000, class_weight=cw)
            clf.fit(Z[train_idx], y_bin[train_idx])
            pred = clf.predict(Z[va2])
            score = clf.decision_function(Z[va2])
            hm = (~dam_val_mask) & (rec[va2] == r)
            h_ok += int(((pred == 0) & hm).sum())
            h_n += int(hm.sum())
            heal_scores.extend(score[hm])
            dam_scores.extend(score[dam_val_mask])
            dam_hits += (((pred == 1) & dam_val_mask)[dam_val_mask]).astype(int)
        return h_ok, h_n, dam_hits, heal_scores, dam_scores

    summary_cfg = {}
    for C in C_GRID:
        for cw in (None, "balanced"):
            h_ok, h_n, dam_hits, hs, ds = record_split(C, cw)
            dam_ok_split = int(dam_hits.sum())          # over 3 splits
            dam_ok_any = int((dam_hits > 0).sum())       # unique windows
            dam_ok_all = int((dam_hits == 3).sum())       # in every split
            if cw is None:
                print(f"  C={C:6.2f}: healthy {h_ok}/{h_n}, damaged "
                      f"{dam_ok_split}/162 split-instances, unique "
                      f"detected {dam_ok_any}/{dam_n}, in all splits "
                      f"{dam_ok_all}/{dam_n}")
            summary_cfg[(C, cw)] = dict(
                h_ok=h_ok, h_n=h_n, dam_ok_split=dam_ok_split,
                dam_ok_any=dam_ok_any, dam_ok_all=dam_ok_all,
                dam_n=dam_n)
            rows.append(["2", "healthy-record-split", f"C={C},cw={cw}",
                         6, dam_ok_split, 3 * dam_n, h_ok, h_n,
                         round(100 * dam_ok_split / (3 * dam_n), 1),
                         round(100 * h_ok / h_n, 1)])
    (h_ok_total, h_n_total, dam_hits_def, heal_scores,
     dam_scores) = record_split(1.0, None)
    auc = roc_auc_score(
        np.concatenate([np.zeros(len(heal_scores)),
                        np.ones(len(dam_scores))]),
        np.concatenate([heal_scores, dam_scores]))
    print(f"  AUC healthy vs damaged scores (C=1.0): {auc:.2f}")
    lo, hi = clopper_pearson(h_ok_total, h_n_total)
    print(f"  healthy CI (Clopper-Pearson 95%): "
          f"[{100 * lo:.1f}, {100 * hi:.1f}]%")

    # pooled damaged-side numbers quoted in the manuscript: unique
    # windows detected at least once on unseen families, C = 1.0
    d_ok_54 = summary_cfg[(1.0, None)]["dam_ok_any"]
    pooled_dam_ok = dam_ok_def + d_ok_54
    pooled_dam_n = dam_n_def + dam_n
    print(f"\n== pooled damaged-side (unseen families, C=1.0) ==")
    print(f"  {pooled_dam_ok}/{pooled_dam_n} "
          f"({100 * pooled_dam_ok / pooled_dam_n:.1f}%)")
    for fn, label in ((clopper_pearson, "Clopper-Pearson"),
                      (wilson, "Wilson")):
        lo, hi = fn(pooled_dam_ok, pooled_dam_n)
        print(f"  95% {label}: [{100 * lo:.1f}, {100 * hi:.1f}]%")
    for fn, label in ((clopper_pearson, "Clopper-Pearson"),
                      (wilson, "Wilson")):
        lo, hi = fn(dam_ok_def, dam_n_def)
        print(f"  folds 0/1/3/4 only 95% {label}: "
              f"[{100 * lo:.1f}, {100 * hi:.1f}]%")

    with open(os.path.join(RESULTS, "binary_probe.csv"), "w",
              newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["fold", "protocol", "configuration",
                    "n_healthy_in_train", "damaged_detected",
                    "damaged_total", "healthy_detected", "healthy_total",
                    "damaged_recall_pct", "healthy_recall_pct"])
        w.writerows(rows)

    summary = dict(
        healthy_folds=healthy_folds,
        pooled_damaged_detected=pooled_dam_ok,
        pooled_damaged_total=pooled_dam_n,
        pooled_damaged_pct=round(100 * pooled_dam_ok / pooled_dam_n, 1),
        fold_0134_detected=dam_ok_def,
        fold_0134_total=dam_n_def,
        healthy_detected=h_ok_total,
        healthy_total=h_n_total,
        auc=round(float(auc), 3),
        record_split_by_C={f"C={C},cw={cw}": dict(
            healthy_detected=summary_cfg[(C, cw)]["h_ok"],
            healthy_total=summary_cfg[(C, cw)]["h_n"],
            damaged_unique_detected=summary_cfg[(C, cw)]["dam_ok_any"],
            damaged_detected_in_all_splits=summary_cfg[(C, cw)]["dam_ok_all"],
            damaged_total=summary_cfg[(C, cw)]["dam_n"])
            for C in C_GRID for cw in (None, "balanced")},
    )
    lo, hi = clopper_pearson(pooled_dam_ok, pooled_dam_n)
    summary["pooled_dam_cp95"] = [round(100 * lo, 1), round(100 * hi, 1)]
    lo, hi = clopper_pearson(h_ok_total, h_n_total)
    summary["healthy_cp95"] = [round(100 * lo, 1), round(100 * hi, 1)]
    with open(os.path.join(RESULTS, "binary_probe_summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2)
    print(f"\nwrote {RESULTS}/binary_probe.csv, "
          f"fold_family_composition.csv, binary_probe_summary.json")


if __name__ == "__main__":
    main()
