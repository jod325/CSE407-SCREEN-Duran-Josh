#!/usr/bin/env python3
"""
runProject.py  --  reproduce the whole project with no arguments.

    python runProject.py

Run it from the repository root, the folder that holds code/ and data/.
It needs no arguments and asks no questions. Every file it produces goes into
outputs/, which may be deleted beforehand and will be rebuilt without error.

WHAT IT RUNS, IN ORDER
----------------------
The project reproduces Nayal & Honig (2006), "On the nature of cavities on
protein surfaces: application to the identification of drug-binding sites".
The analysis is a chain: each stage reads what the stage before it wrote.

  Set A -- the paper's own data set (Perola et al.'s 99 complexes)
    1. code/build_set_a.py       PDB files + the drug in each one
    2. code/make_surfaces.py     two surfaces per protein (MSMS, 1.4 A and 5.0 A)
    3. code/find_cavities.py     depth -> 2.0 A cutoff -> cavities -> labels
    4. code/compute_features.py  156 attributes per cavity
    5. code/train_evaluate.py    baselines, Random Forest, metrics, figures

  Set B -- the CSE 407 extension: Perola's criteria applied to today's PDB
    6. code/build_set_b.py       search, filter, download
    7-9. stages 2-4 again on Set B
    10. code/predict_set_b.py    the Set A model applied to unseen proteins

    11. code/make_comparison.py  one figure comparing every headline number
                                 with the published value

WHAT IT NEEDS
-------------
  * Python 3.9+ with numpy, scipy, scikit-learn, pandas, matplotlib, joblib,
    requests and rdkit
  * MSMS on the PATH (conda install -c bioconda scripps-msms)
  * Internet access, unless data/ already holds the structures
  environment.yml in the repository root creates all of this:
      conda env create -f environment.yml && conda activate screen

HOW LONG IT TAKES
-----------------
About 90 minutes end to end on one machine, Set B's surface construction
being the slowest part. Stages that already have their output are skipped, so
an interrupted run can simply be restarted. Deleting outputs/ re-runs stages
5, 10 and 11; deleting the work/ folder as well re-runs everything.

WHERE THE RESULTS LAND
----------------------
  outputs/results.txt              Set A, every number beside the paper's
  outputs/set_b_results.txt        the external test on modern structures
  outputs/reproduction.png         the figure that shows the reproduction
  outputs/roc_curves.png           Figure 4 of the paper
  outputs/druggability_index.png   Figure 3
  outputs/rank_distribution.png    Figure 2
  outputs/variable_importance.png  Figure 5
  outputs/*.csv, outputs/*.json    the numbers behind all of the above
readme.txt explains how to read each one and why it reproduces the paper.
"""
import os
import shutil
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.join(ROOT, "code")
DATA = os.path.join(ROOT, "data")
OUT = os.path.join(ROOT, "outputs")
WORK = os.path.join(ROOT, "work")          # large intermediates, not committed

SET_A = os.path.join(WORK, "set_a")
SET_B = os.path.join(WORK, "set_b")


def say(msg):
    print(f"\n{'=' * 70}\n{msg}\n{'=' * 70}", flush=True)


def run(script, *args):
    cmd = [sys.executable, os.path.join(CODE, script), *map(str, args)]
    print("$ " + " ".join(cmd), flush=True)
    t0 = time.time()
    r = subprocess.run(cmd, cwd=ROOT)
    if r.returncode != 0:
        sys.exit(f"\n{script} failed with exit code {r.returncode}. "
                 f"Nothing after this point was run.")
    print(f"[{script} finished in {time.time() - t0:.0f}s]", flush=True)


def have(path):
    return os.path.exists(path) and os.path.getsize(path) > 0


def count_pdb(d):
    p = os.path.join(d, "pdb")
    return len([f for f in os.listdir(p) if f.endswith(".pdb")]) if os.path.isdir(p) else 0


def seed_from_data(name, dest):
    """Copy the committed structures for this set into the working folder.

    The repository ships the input structures in data/, so the project can be
    reproduced without re-querying the PDB. If they are absent, the build
    script downloads them instead.
    """
    src = os.path.join(DATA, name)
    if not os.path.isdir(src) or count_pdb(dest) > 0:
        return
    for sub in ("pdb", "ligands"):
        s = os.path.join(src, sub)
        if os.path.isdir(s):
            shutil.copytree(s, os.path.join(dest, sub), dirs_exist_ok=True)
    for f in os.listdir(src):
        if f.endswith((".csv", ".json", ".txt")):
            shutil.copy2(os.path.join(src, f), os.path.join(dest, f))
    n = count_pdb(dest)
    if n:
        print(f"seeded {name} with {n} structures from data/{name}/", flush=True)


def check_environment():
    missing = []
    for mod in ("numpy", "scipy", "sklearn", "pandas", "matplotlib", "joblib",
                "requests"):
        try:
            __import__(mod)
        except ImportError:
            missing.append(mod)
    if missing:
        sys.exit("Missing Python packages: " + ", ".join(missing) +
                 "\nCreate the environment first:\n"
                 "  conda env create -f environment.yml && conda activate screen")
    if shutil.which("msms") is None:
        sys.exit("MSMS is not on the PATH.\n"
                 "  conda install -c bioconda scripps-msms\n"
                 "MSMS builds the two molecular surfaces; nothing works without it.")
    try:
        __import__("rdkit")
    except ImportError:
        print("NOTE: rdkit is missing. Set A runs fine; building Set B from "
              "scratch needs it to count rotatable bonds.", flush=True)


def main():
    t_start = time.time()
    say("SCREEN reproduction -- Nayal & Honig (2006)\n"
        "Josh Duran, CSE 407 Structural Bioinformatics")
    check_environment()
    for d in (OUT, WORK, SET_A, SET_B):
        os.makedirs(d, exist_ok=True)

    # ---------------------------------------------------------------- Set A
    say("SET A, stage 1 of 5: the paper's 99 protein-drug complexes")
    seed_from_data("set_a", SET_A)
    if count_pdb(SET_A) >= 99:
        print(f"{count_pdb(SET_A)} structures already present; skipping download.")
    else:
        run("build_set_a.py", "--table", os.path.join(DATA, "set_a_perola_table1.csv"),
            "--out", SET_A)

    say("SET A, stage 2 of 5: molecular surface (1.4 A) and envelope (5.0 A)")
    if have(os.path.join(SET_A, "surfaces_summary.csv")):
        print("surfaces already built; skipping. Delete work/ to rebuild them.")
    else:
        run("make_surfaces.py", "--set-a", SET_A)

    say("SET A, stage 3 of 5: depth, the 2.0 A cutoff, and cavity detection")
    run("find_cavities.py", "--set-a", SET_A, "--min-area", "10")

    say("SET A, stage 4 of 5: 156 attributes per cavity")
    run("compute_features.py", "--set-a", SET_A)

    say("SET A, stage 5 of 5: baselines, Random Forest, metrics and figures")
    run("train_evaluate.py", "--features", os.path.join(SET_A, "features.csv"),
        "--out", OUT)

    # ---------------------------------------------------------------- Set B
    say("SET B, stage 6 of 11: Perola's criteria applied to today's PDB")
    seed_from_data("set_b", SET_B)
    if count_pdb(SET_B) > 0:
        print(f"{count_pdb(SET_B)} structures already present; skipping search.")
    else:
        run("build_set_b.py", "--out", SET_B, "--limit", "500",
            "--exclude-set-a", SET_A)

    if count_pdb(SET_B) == 0:
        print("\nSet B is empty -- the PDB search returned nothing usable, most "
              "likely because this machine has no internet access.\n"
              "Set A above is complete and is the reproduction of the paper; "
              "the Set B extension is skipped.", flush=True)
    else:
        say("SET B, stages 7-9 of 11: surfaces, cavities and attributes")
        if have(os.path.join(SET_B, "surfaces_summary.csv")):
            print("surfaces already built; skipping.")
        else:
            run("make_surfaces.py", "--set-a", SET_B)
        run("find_cavities.py", "--set-a", SET_B, "--min-area", "10")
        run("compute_features.py", "--set-a", SET_B)

        say("SET B, stage 10 of 11: the Set A model applied to unseen proteins")
        run("predict_set_b.py", "--model", os.path.join(OUT, "model.joblib"),
            "--features", os.path.join(SET_B, "features.csv"), "--out", OUT)

    # ---------------------------------------------------------------- figure
    say("STAGE 11 of 11: the comparison figure")
    run("make_comparison.py", "--out", OUT)

    mins = (time.time() - t_start) / 60
    say(f"DONE in {mins:.0f} minutes. Everything is in outputs/")
    print("Read outputs/results.txt first: it puts every Set A number beside the\n"
          "published value. outputs/reproduction.png shows the same comparison as\n"
          "a figure, and outputs/set_b_results.txt reports the external test on\n"
          "modern structures. readme.txt explains how to interpret each file.\n")


if __name__ == "__main__":
    main()
