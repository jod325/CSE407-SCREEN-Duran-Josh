#!/usr/bin/env python3
"""
train_evaluate.py  --  SCREEN stage 5: baselines, the Random Forest, and the metrics.

Reproduces the experiment in Nayal & Honig (2006):
  1. Drop the secondary drug-binding cavities (ambiguous labels, as in the paper).
  2. Baseline 1: predict that the largest cavity in each protein binds the drug.
  3. Baseline 2: predict drug binding above a cavity-volume cutoff, the cutoff
     chosen to maximise mutual information between predicted and true labels.
  4. Random Forest of unpruned trees on bootstrap samples. Each cavity is scored
     only by the trees that did not train on it (out-of-bag). The fraction of
     those trees voting "drug-binding" is its Druggability Index (DI).
  5. A single DI cutoff, again chosen by maximum mutual information, turns the
     DI values into predictions; then BER, coverage, Matthews correlation and
     the area under the ROC curve are computed once over all cavities.
  6. Permutation variable importance, and a model restricted to size and shape.

Usage:
  python train_evaluate.py --features set_a/features.csv --out outputs
Outputs (in --out):
  results.json / results.txt     every number, next to the paper's
  roc_curves.png                 ROC for the forest and both baselines
  druggability_index.png         DI of every cavity, as in the paper's Figure 3
  rank_distribution.png          cavity rank distribution, as in Figure 2
  variable_importance.png        importance of every attribute, as in Figure 5
  model.joblib                   the trained forest, for use on Set B
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import GroupShuffleSplit
import joblib

SIZE_SHAPE_PREFIXES = (
    "area", "volume", "n_vertices", "n_atoms", "n_residues", "diameter",
    "area_per_residue", "volume_per_area", "sphericity", "depth", "inertia",
    "gauss_curv", "mean_curv", "curvedness", "shape_index", "rank",
)


# ---------------------------------------------------------------- metrics

def confusion(y_true, y_pred):
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    return tp, tn, fp, fn


def metrics(y_true, y_pred):
    """Balanced error rate, coverage and Matthews correlation (paper eq. 8-10).

    Plain accuracy is not used: 92% of cavities are non-drug-binding, so
    calling every cavity negative would already score 92%.
    """
    tp, tn, fp, fn = confusion(y_true, y_pred)
    ber = 0.5 * (fn / max(fn + tp, 1) + fp / max(fp + tn, 1))
    coverage = tp / max(tp + fn, 1)
    denom = np.sqrt(float(tp + fn) * (tp + fp) * (tn + fp) * (tn + fn))
    r = (tp * tn - fp * fn) / denom if denom > 0 else 0.0
    return {"TP": tp, "TN": tn, "FP": fp, "FN": fn,
            "BER": ber, "coverage": coverage, "MCC": r}


def mutual_information(y_true, y_pred):
    """Mutual information between the predicted and the observed labels."""
    n = len(y_true)
    total = 0.0
    for a in (0, 1):
        for b in (0, 1):
            joint = np.sum((y_true == a) & (y_pred == b)) / n
            if joint <= 0:
                continue
            pa = np.sum(y_true == a) / n
            pb = np.sum(y_pred == b) / n
            total += joint * np.log(joint / (pa * pb))
    return total


def best_cutoff(y_true, score, n_steps=400):
    """The threshold on `score` that maximises mutual information with the truth."""
    lo, hi = float(np.min(score)), float(np.max(score))
    best, best_mi = lo, -1.0
    for t in np.linspace(lo, hi, n_steps):
        mi = mutual_information(y_true, (score >= t).astype(int))
        if mi > best_mi:
            best, best_mi = float(t), mi
    return best, best_mi


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--features", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--trees", type=int, default=10000)
    ap.add_argument("--importance-trees", type=int, default=1000,
                    help="smaller forest used for permutation importance, for speed")
    ap.add_argument("--repeats", type=int, default=5, help="permutation repeats")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--jobs", type=int, default=-1)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    df = pd.read_csv(args.features)
    n_all = len(df)
    n_secondary = int((df["label"] == "secondary").sum())

    # 1. Exclude the secondary drug-binding cavities: their labels are ambiguous
    #    (the paper, p. 895, removes 61 for this reason).
    df = df[df["label"] != "secondary"].reset_index(drop=True)
    y = (df["label"] == "primary").astype(int).to_numpy()
    meta = ["pdb_id", "cavity", "label", "contact_fraction"]
    X = df.drop(columns=[c for c in meta if c in df.columns])
    X = X.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    names = list(X.columns)
    Xv = X.to_numpy(dtype=float)

    res = {"cavities_described": n_all, "secondary_excluded": n_secondary,
           "training_cavities": int(len(df)), "drug_binding": int(y.sum()),
           "non_drug_binding": int((1 - y).sum()), "attributes": len(names),
           "trees": args.trees,
           "paper": {"training_cavities": 1286, "drug_binding": 99,
                     "non_drug_binding": 1187, "attributes": 408, "trees": 10000,
                     "BER": 0.072, "coverage": 0.889, "MCC": 0.77, "AUC": 0.97,
                     "DI_cutoff": 0.156, "largest_BER": 0.157,
                     "largest_coverage": 0.717, "largest_MCC": 0.72,
                     "volume_BER": 0.147, "volume_coverage": 0.808,
                     "volume_cutoff_A3": 328, "size_shape_BER": 0.074,
                     "significant_attributes": 18}}

    # 2. Baseline: the largest cavity in each protein is the drug-binding one.
    pred_rank = (df["rank"].to_numpy() == 1).astype(int)
    res["baseline_largest"] = metrics(y, pred_rank)
    res["baseline_largest"]["AUC"] = float(
        roc_auc_score(y, -df["rank"].to_numpy()))

    # 3. Baseline: a cavity-volume cutoff, chosen by maximum mutual information.
    vol = df["volume"].to_numpy()
    vcut, _ = best_cutoff(y, vol)
    res["baseline_volume"] = metrics(y, (vol >= vcut).astype(int))
    res["baseline_volume"]["cutoff_A3"] = vcut
    res["baseline_volume"]["AUC"] = float(roc_auc_score(y, vol))

    # 4. Random Forest. Each cavity is scored only by its out-of-bag trees:
    #    roughly a third of the forest never saw it, which the paper describes
    #    as equivalent to a three-fold cross-validation.
    print(f"growing {args.trees} trees on {len(df)} cavities, "
          f"{len(names)} attributes ...", flush=True)
    rf = RandomForestClassifier(n_estimators=args.trees, oob_score=True,
                                n_jobs=args.jobs, random_state=args.seed)
    rf.fit(Xv, y)
    di = rf.oob_decision_function_[:, 1]
    di = np.nan_to_num(di)

    # 5. One DI cutoff for all cavities, by maximum mutual information.
    cutoff, mi = best_cutoff(y, di)
    res["DI_cutoff"] = cutoff
    res["DI_mutual_information"] = mi
    res["random_forest"] = metrics(y, (di >= cutoff).astype(int))
    res["random_forest"]["AUC"] = float(roc_auc_score(y, di))
    res["random_forest"]["oob_accuracy"] = float(rf.oob_score_)
    tp, tn, fp, fn = confusion(y, (di >= cutoff).astype(int))
    res["random_forest"]["error_drug_binding"] = fn / max(fn + tp, 1)
    res["random_forest"]["error_non_drug_binding"] = fp / max(fp + tn, 1)

    # 6. Variable importance by permutation. The paper permutes each attribute
    #    among the out-of-bag cases and measures how far prediction accuracy
    #    falls. sklearn does not expose per-tree out-of-bag indices through a
    #    stable interface, so the same measurement is made on a held-out third
    #    of the cavities instead: the forest never saw them, which is what the
    #    out-of-bag set provides. Proteins are kept whole across the split, so
    #    cavities from one protein cannot sit on both sides of it.
    print(f"permutation importance ({args.importance_trees} trees, "
          f"{args.repeats} repeats) ...", flush=True)
    groups = df["pdb_id"].to_numpy()
    gss = GroupShuffleSplit(n_splits=1, test_size=0.33, random_state=args.seed)
    tr, te = next(gss.split(Xv, y, groups))
    rf_small = RandomForestClassifier(n_estimators=args.importance_trees,
                                      n_jobs=args.jobs, random_state=args.seed)
    rf_small.fit(Xv[tr], y[tr])
    base = roc_auc_score(y[te], rf_small.predict_proba(Xv[te])[:, 1])
    rng = np.random.default_rng(args.seed)
    imp = np.zeros(len(names))
    for j in range(len(names)):
        drops = []
        for _ in range(args.repeats):
            Xp = Xv[te].copy()
            rng.shuffle(Xp[:, j])
            drops.append(base - roc_auc_score(y[te], rf_small.predict_proba(Xp)[:, 1]))
        imp[j] = float(np.mean(drops))
    res["importance_held_out_cavities"] = int(len(te))
    # The paper calls an attribute significant at alpha = 0.1 against a normal
    # null with zero mean; the spread of the importances estimates that null.
    sd = float(np.std(imp))
    thresh = 1.2816 * sd
    order = np.argsort(imp)[::-1]
    significant = [names[j] for j in order if imp[j] > thresh]
    res["significant_attributes"] = len(significant)
    res["top_attributes"] = [{"name": names[j], "importance": float(imp[j])}
                             for j in order[:20]]
    res["size_shape_share_of_significant"] = (
        sum(n.startswith(SIZE_SHAPE_PREFIXES) for n in significant)
        / max(len(significant), 1))

    # 7. A model using only size and shape, the paper's key comparison.
    ss = [n for n in names if n.startswith(SIZE_SHAPE_PREFIXES)]
    rf_ss = RandomForestClassifier(n_estimators=args.trees, oob_score=True,
                                   n_jobs=args.jobs, random_state=args.seed)
    rf_ss.fit(X[ss].to_numpy(dtype=float), y)
    di_ss = np.nan_to_num(rf_ss.oob_decision_function_[:, 1])
    cut_ss, _ = best_cutoff(y, di_ss)
    res["size_shape_only"] = metrics(y, (di_ss >= cut_ss).astype(int))
    res["size_shape_only"]["AUC"] = float(roc_auc_score(y, di_ss))
    res["size_shape_only"]["attributes"] = len(ss)

    # ---------------------------------------------------------------- figures
    fpr_rf, tpr_rf, _ = roc_curve(y, di)
    fpr_rk, tpr_rk, _ = roc_curve(y, -df["rank"].to_numpy())
    fpr_vl, tpr_vl, _ = roc_curve(y, vol)
    plt.figure(figsize=(5.5, 5))
    plt.plot(fpr_rf, tpr_rf, label=f"Random Forest (AUC {res['random_forest']['AUC']:.2f})")
    plt.plot(fpr_rk, tpr_rk, label=f"Cavity rank (AUC {res['baseline_largest']['AUC']:.2f})")
    plt.plot(fpr_vl, tpr_vl, label=f"Cavity volume (AUC {res['baseline_volume']['AUC']:.2f})")
    plt.plot([0, 1], [0, 1], "k:", lw=0.8)
    plt.xlabel("False positive rate"); plt.ylabel("True positive rate")
    plt.title("Prediction of drug-binding cavities"); plt.legend(loc="lower right")
    plt.tight_layout(); plt.savefig(os.path.join(args.out, "roc_curves.png"), dpi=150)
    plt.close()

    plt.figure(figsize=(7, 4.5))
    neg, pos = y == 0, y == 1
    plt.scatter(np.flatnonzero(neg), di[neg], s=6, c="tab:green",
                label="Non drug-binding cavities")
    plt.scatter(np.flatnonzero(pos), di[pos], s=10, c="tab:red",
                label="Drug-binding cavities")
    plt.axhline(cutoff, ls="--", c="k", lw=0.9, label=f"DI cutoff {cutoff:.3f}")
    plt.xlabel("Surface cavity number"); plt.ylabel("Druggability Index (DI)")
    plt.title("Prediction of drug-binding cavities"); plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(args.out, "druggability_index.png"), dpi=150)
    plt.close()

    plt.figure(figsize=(6.5, 4))
    maxr = 30
    for mask, colour, lab in ((pos, "tab:red", "Drug binding"),
                              (neg, "tab:green", "Non drug binding")):
        r = np.clip(df["rank"].to_numpy()[mask], 1, maxr)
        h = np.bincount(r, minlength=maxr + 1)[1:] / max(mask.sum(), 1)
        plt.bar(np.arange(1, maxr + 1) + (0.2 if lab.startswith("Non") else -0.2),
                h, width=0.4, color=colour, label=lab)
    plt.xlabel("Surface cavity rank"); plt.ylabel("Fraction of cavities")
    plt.title("Rank distribution of surface cavities"); plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(args.out, "rank_distribution.png"), dpi=150)
    plt.close()

    plt.figure(figsize=(7, 4.5))
    plt.scatter(np.arange(len(names)), imp, s=10)
    sig_idx = [j for j in range(len(names)) if imp[j] > thresh]
    plt.scatter(sig_idx, imp[sig_idx], s=42, facecolors="none", edgecolors="k",
                label=f"significant (alpha = 0.1): {len(sig_idx)}")
    plt.axhline(thresh, ls="--", c="k", lw=0.8)
    plt.xlabel("Variable index"); plt.ylabel("Reduction in prediction accuracy")
    plt.title("Prediction of variable importance"); plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(args.out, "variable_importance.png"), dpi=150)
    plt.close()

    joblib.dump({"model": rf, "features": names, "cutoff": cutoff},
                os.path.join(args.out, "model.joblib"))
    pd.DataFrame({"pdb_id": df["pdb_id"], "rank": df["rank"], "label": df["label"],
                  "DI": di, "predicted": (di >= cutoff).astype(int)}).to_csv(
        os.path.join(args.out, "cavity_predictions.csv"), index=False)

    with open(os.path.join(args.out, "results.json"), "w") as f:
        json.dump(res, f, indent=2)

    p = res["paper"]
    lines = [
        "SCREEN reproduction: Set A (Perola 99 complexes)",
        "=" * 64,
        f"{'':34s}{'mine':>12s}{'paper':>14s}",
        f"{'cavities used for training':34s}{res['training_cavities']:>12d}"
        f"{p['training_cavities']:>14d}",
        f"{'  drug-binding':34s}{res['drug_binding']:>12d}{p['drug_binding']:>14d}",
        f"{'  non-drug-binding':34s}{res['non_drug_binding']:>12d}"
        f"{p['non_drug_binding']:>14d}",
        f"{'secondary cavities excluded':34s}{res['secondary_excluded']:>12d}{61:>14d}",
        f"{'attributes per cavity':34s}{res['attributes']:>12d}{p['attributes']:>14d}",
        "",
        "Baseline: largest cavity",
        f"{'  coverage':34s}{res['baseline_largest']['coverage']:>11.1%}"
        f"{p['largest_coverage']:>14.1%}",
        f"{'  BER':34s}{res['baseline_largest']['BER']:>11.1%}{p['largest_BER']:>14.1%}",
        f"{'  MCC':34s}{res['baseline_largest']['MCC']:>12.2f}{p['largest_MCC']:>14.2f}",
        "",
        "Baseline: cavity volume cutoff",
        f"{'  cutoff (A^3)':34s}{res['baseline_volume']['cutoff_A3']:>12.0f}"
        f"{p['volume_cutoff_A3']:>14d}",
        f"{'  coverage':34s}{res['baseline_volume']['coverage']:>11.1%}"
        f"{p['volume_coverage']:>14.1%}",
        f"{'  BER':34s}{res['baseline_volume']['BER']:>11.1%}{p['volume_BER']:>14.1%}",
        "",
        "Random Forest (out-of-bag votes)",
        f"{'  DI cutoff (max mutual info)':34s}{res['DI_cutoff']:>12.3f}"
        f"{p['DI_cutoff']:>14.3f}",
        f"{'  coverage':34s}{res['random_forest']['coverage']:>11.1%}"
        f"{p['coverage']:>14.1%}",
        f"{'  BER':34s}{res['random_forest']['BER']:>11.1%}{p['BER']:>14.1%}",
        f"{'  MCC':34s}{res['random_forest']['MCC']:>12.2f}{p['MCC']:>14.2f}",
        f"{'  AUC':34s}{res['random_forest']['AUC']:>12.2f}{p['AUC']:>14.2f}",
        f"{'  error on drug-binding':34s}"
        f"{res['random_forest']['error_drug_binding']:>11.1%}{0.111:>14.1%}",
        f"{'  error on non-drug-binding':34s}"
        f"{res['random_forest']['error_non_drug_binding']:>11.1%}{0.032:>14.1%}",
        "",
        "Size and shape attributes only",
        f"{'  attributes':34s}{res['size_shape_only']['attributes']:>12d}{'':>14s}",
        f"{'  BER':34s}{res['size_shape_only']['BER']:>11.1%}"
        f"{p['size_shape_BER']:>14.1%}",
        f"{'  coverage':34s}{res['size_shape_only']['coverage']:>11.1%}"
        f"{p['coverage']:>14.1%}",
        "",
        f"{'significant attributes':34s}{res['significant_attributes']:>12d}"
        f"{p['significant_attributes']:>14d}",
        f"{'  of those, size or shape':34s}"
        f"{res['size_shape_share_of_significant']:>11.1%}{'~all':>14s}",
        "",
        "Top 10 attributes by permutation importance:",
    ]
    for t in res["top_attributes"][:10]:
        lines.append(f"  {t['name']:40s}{t['importance']:.5f}")
    text = "\n".join(lines)
    with open(os.path.join(args.out, "results.txt"), "w") as f:
        f.write(text + "\n")
    print("\n" + text)
    print("\nwrote", args.out)


if __name__ == "__main__":
    main()
