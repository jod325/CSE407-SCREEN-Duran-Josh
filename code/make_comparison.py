#!/usr/bin/env python3
"""
make_comparison.py  --  the figure that shows the reproduction.

Reads the numbers the analysis produced (outputs/results.json, and
outputs/set_b_results.json when the extension ran) and draws them beside the
values published in Nayal & Honig (2006). This is the single picture to look
at to judge whether the paper was reproduced.

  python make_comparison.py --out outputs

Produces outputs/reproduction.png with three panels:
  left   the Random Forest's headline metrics, mine against the paper's
  middle the Random Forest against the baselines it must beat, on my data and
         on the paper's -- the comparison the paper's conclusion rests on
  right  the external test on modern structures, if Set B was built

The published values are hard-coded from the paper and are listed in
readme.txt with the page each came from.
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

MINE = "#A8502F"
PAPER = "#2E6171"
GREY = "#8A8070"

# Published values, Nayal & Honig 2006 (pp. 897-901).
PAPER_VALUES = {
    "coverage": 0.889, "BER": 0.072, "MCC": 0.77, "AUC": 0.97,
    "largest_BER": 0.157, "largest_coverage": 0.717,
    "volume_BER": 0.147, "size_shape_BER": 0.074,
}


def bars(ax, labels, mine, paper, title, ylabel, pct=True):
    x = np.arange(len(labels))
    w = 0.38
    ax.bar(x - w / 2, mine, w, color=MINE, label="This reproduction")
    ax.bar(x + w / 2, paper, w, color=PAPER, label="Nayal & Honig 2006")
    for xi, (m, p) in enumerate(zip(mine, paper)):
        f = (lambda v: f"{v:.1%}") if pct else (lambda v: f"{v:.2f}")
        ax.text(xi - w / 2, m, f(m), ha="center", va="bottom", fontsize=9)
        ax.text(xi + w / 2, p, f(p), ha="center", va="bottom", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_title(title, fontsize=12)
    ax.set_ylabel(ylabel, fontsize=10)
    ax.set_ylim(0, max(max(mine), max(paper)) * 1.28)
    ax.spines[["top", "right"]].set_visible(False)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    res_path = os.path.join(args.out, "results.json")
    if not os.path.exists(res_path):
        raise SystemExit(f"{res_path} not found -- run train_evaluate.py first "
                         "(runProject.py does this for you).")
    with open(res_path) as f:
        r = json.load(f)
    rf, lg, vol, ss = (r["random_forest"], r["baseline_largest"],
                       r["baseline_volume"], r["size_shape_only"])

    set_b = None
    b_path = os.path.join(args.out, "set_b_results.json")
    if os.path.exists(b_path):
        with open(b_path) as f:
            set_b = json.load(f)

    n_panels = 3 if set_b else 2
    fig, axes = plt.subplots(1, n_panels, figsize=(6.0 * n_panels, 5.4))
    if n_panels == 2:
        axes = list(axes)

    # Panel 1: did the headline numbers come out the same?
    bars(axes[0],
         ["Coverage", "BER", "MCC", "AUC"],
         [rf["coverage"], rf["BER"], rf["MCC"], rf["AUC"]],
         [PAPER_VALUES["coverage"], PAPER_VALUES["BER"],
          PAPER_VALUES["MCC"], PAPER_VALUES["AUC"]],
         "Random Forest: headline metrics", "value", pct=False)
    axes[0].legend(fontsize=9, frameon=False)

    # Panel 2: the comparison the paper's conclusion rests on.
    bars(axes[1],
         ["Largest\ncavity", "Volume\ncutoff", "Random\nForest", "Size + shape\nonly"],
         [lg["BER"], vol["BER"], rf["BER"], ss["BER"]],
         [PAPER_VALUES["largest_BER"], PAPER_VALUES["volume_BER"],
          PAPER_VALUES["BER"], PAPER_VALUES["size_shape_BER"]],
         "Balanced error rate: forest vs. the baselines\n(lower is better)",
         "balanced error rate")
    axes[1].legend(fontsize=9, frameon=False)

    # Panel 3: the external test on structures deposited since the paper.
    if set_b:
        e, b = set_b["external_test"], set_b["baseline_largest"]
        x = np.arange(3)
        ax = axes[2]
        ax.bar(x, [rf["BER"], e["BER"], b["BER"]],
               0.6, color=[MINE, MINE, GREY])
        for xi, v in enumerate([rf["BER"], e["BER"], b["BER"]]):
            ax.text(xi, v, f"{v:.1%}", ha="center", va="bottom", fontsize=10)
        ax.set_xticks(x)
        ax.set_xticklabels(["Set A\n(out-of-bag)",
                            f"Set B\n({set_b['proteins']} new proteins)",
                            "Set B\nlargest cavity"], fontsize=10)
        ax.set_title("External test: does the model generalise?\n"
                     "(lower is better)", fontsize=12)
        ax.set_ylabel("balanced error rate", fontsize=10)
        ax.set_ylim(0, max(rf["BER"], e["BER"], b["BER"]) * 1.3)
        ax.spines[["top", "right"]].set_visible(False)

    fig.suptitle("Reproducing Nayal & Honig (2006): prediction of drug-binding "
                 "cavities", fontsize=14, y=0.99)
    fig.tight_layout(rect=[0, 0.03, 1, 0.96])
    path = os.path.join(args.out, "reproduction.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)

    print(f"wrote {path}")
    print(f"  Random Forest BER {rf['BER']:.1%} (paper 7.2%), "
          f"coverage {rf['coverage']:.1%} (paper 88.9%)")
    print(f"  largest-cavity baseline BER {lg['BER']:.1%} (paper 15.7%)")
    print(f"  size and shape only BER {ss['BER']:.1%} (paper 7.4%)")
    if set_b:
        e = set_b["external_test"]
        print(f"  external test on {set_b['proteins']} modern proteins: "
              f"BER {e['BER']:.1%}, coverage {e['coverage']:.1%}")


if __name__ == "__main__":
    main()
