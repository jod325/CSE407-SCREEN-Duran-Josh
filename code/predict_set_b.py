#!/usr/bin/env python3
"""
predict_set_b.py  --  apply the Set A model to the extended modern data set.

This is the external test: the Random Forest was trained on Perola's 99
complexes, and is asked here about proteins it has never seen. Because none of
the Set B cavities were in any tree's training sample, every tree votes, rather
than only the out-of-bag third used when scoring Set A.

The Set A cutoff is reused unchanged. Re-tuning it on Set B would mean choosing
a threshold with the test answers in hand, which is exactly what an external
test is meant to avoid.

Usage:
  python predict_set_b.py --model outputs/model.joblib \
                          --features set_b/features.csv --out outputs
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, roc_curve
import joblib


def metrics(y_true, y_pred):
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    ber = 0.5 * (fn / max(fn + tp, 1) + fp / max(fp + tn, 1))
    denom = np.sqrt(float(tp + fn) * (tp + fp) * (tn + fp) * (tn + fn))
    return {"TP": tp, "TN": tn, "FP": fp, "FN": fn, "BER": ber,
            "coverage": tp / max(tp + fn, 1),
            "MCC": (tp * tn - fp * fn) / denom if denom > 0 else 0.0}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--features", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    bundle = joblib.load(args.model)
    rf, names, cutoff = bundle["model"], bundle["features"], bundle["cutoff"]

    df = pd.read_csv(args.features)
    n_all, n_sec = len(df), int((df["label"] == "secondary").sum())
    df = df[df["label"] != "secondary"].reset_index(drop=True)
    y = (df["label"] == "primary").astype(int).to_numpy()

    # Line the columns up with the ones the model was trained on.
    X = pd.DataFrame({n: df[n] if n in df.columns else 0.0 for n in names})
    X = X.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    missing = [n for n in names if n not in df.columns]

    di = rf.predict_proba(X.to_numpy(dtype=float))[:, 1]
    pred = (di >= cutoff).astype(int)

    res = {"set_b_cavities": n_all, "secondary_excluded": n_sec,
           "tested_cavities": int(len(df)), "proteins": int(df["pdb_id"].nunique()),
           "drug_binding": int(y.sum()), "non_drug_binding": int((1 - y).sum()),
           "cutoff_from_set_a": float(cutoff),
           "missing_attributes": missing,
           "external_test": metrics(y, pred)}
    res["external_test"]["AUC"] = float(roc_auc_score(y, di)) if y.sum() else float("nan")

    # The same largest-cavity baseline, for comparison on this data set.
    res["baseline_largest"] = metrics(y, (df["rank"].to_numpy() == 1).astype(int))

    fpr, tpr, _ = roc_curve(y, di)
    plt.figure(figsize=(5.5, 5))
    plt.plot(fpr, tpr, label=f"Set A model on Set B (AUC {res['external_test']['AUC']:.2f})")
    plt.plot([0, 1], [0, 1], "k:", lw=0.8)
    plt.xlabel("False positive rate"); plt.ylabel("True positive rate")
    plt.title("External test: modern PDB complexes"); plt.legend(loc="lower right")
    plt.tight_layout(); plt.savefig(os.path.join(args.out, "set_b_roc.png"), dpi=150)
    plt.close()

    pd.DataFrame({"pdb_id": df["pdb_id"], "rank": df["rank"], "label": df["label"],
                  "DI": di, "predicted": pred}).to_csv(
        os.path.join(args.out, "set_b_predictions.csv"), index=False)
    with open(os.path.join(args.out, "set_b_results.json"), "w") as f:
        json.dump(res, f, indent=2)

    e, b = res["external_test"], res["baseline_largest"]
    lines = [
        "External test: Set A model applied to Set B (modern PDB)",
        "=" * 62,
        f"proteins                  {res['proteins']}",
        f"cavities tested           {res['tested_cavities']}"
        f"  ({res['drug_binding']} drug-binding, {res['non_drug_binding']} not)",
        f"secondary excluded        {res['secondary_excluded']}",
        f"DI cutoff (from Set A)    {cutoff:.3f}",
        "",
        f"{'':26s}{'Set B':>10s}{'Set A':>10s}",
        f"{'coverage':26s}{e['coverage']:>9.1%}{0.899:>10.1%}",
        f"{'BER':26s}{e['BER']:>9.1%}{0.061:>10.1%}",
        f"{'MCC':26s}{e['MCC']:>10.2f}{0.73:>10.2f}",
        f"{'AUC':26s}{e['AUC']:>10.2f}{0.98:>10.2f}",
        "",
        f"{'largest-cavity baseline':26s}{b['coverage']:>9.1%}{'coverage':>10s}",
        f"{'':26s}{b['BER']:>9.1%}{'BER':>10s}",
    ]
    if missing:
        lines += ["", f"attributes missing from Set B (set to 0): {len(missing)}"]
    text = "\n".join(lines)
    with open(os.path.join(args.out, "set_b_results.txt"), "w") as f:
        f.write(text + "\n")
    print("\n" + text)
    print("\nwrote", args.out)


if __name__ == "__main__":
    main()
