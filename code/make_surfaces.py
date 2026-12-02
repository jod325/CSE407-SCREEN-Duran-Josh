#!/usr/bin/env python3
"""
make_surfaces.py  --  SCREEN stage 2: build the two surfaces for every Set A protein.

For each structure in <set_a>/pdb/:
  1. CLEAN   keep protein atoms only (ATOM records), first model, one alternate
             location, no hydrogens. Waters, the drug, ions and all other HETATM
             records are left out of the surface.
  2. RADII   give each atom a van der Waals radius from its element.
  3. WRITE   <id>.xyzr       one line per atom: x y z radius  (what MSMS reads)
             <id>_atoms.tsv  the same atoms with names/residues, in the same order,
                             so a surface vertex can be traced back to its atom later
  4. MSMS    run twice:  probe 1.4 A -> molecular surface (MS)   <id>_ms.vert/.face
                         probe 5.0 A -> envelope surface  (ME)   <id>_env.vert/.face
             If MSMS fails, it retries at lower triangulation densities.

Writes <set_a>/surfaces/<id>/... and <set_a>/surfaces_summary.csv.

Usage:
  python make_surfaces.py --set-a set_a
  python make_surfaces.py --set-a set_a --only 1azm        # one protein, for testing
"""
import argparse
import csv
import os
import shutil
import subprocess
import sys

# van der Waals radii in Angstroms (Bondi 1964), by element.
VDW = {"C": 1.70, "N": 1.55, "O": 1.52, "S": 1.80, "SE": 1.90, "P": 1.80,
       "H": 1.20, "F": 1.47, "CL": 1.75, "BR": 1.85, "I": 1.98}
DEFAULT_RADIUS = 1.80


def element_of(line):
    el = line[76:78].strip().upper()
    if el:
        return el
    name = line[12:16]                    # old files: element is the start of the atom name
    return name.strip()[0].upper() if name[0] == " " else name[:2].strip().upper()


def clean_atoms(path):
    """Protein heavy atoms from the first model, one alternate location each."""
    atoms, seen = [], set()
    with open(path) as f:
        for line in f:
            if line.startswith("ENDMDL"):
                break
            if not line.startswith("ATOM  "):
                continue
            el = element_of(line)
            if el in ("H", "D"):
                continue
            alt = line[16]
            if alt not in (" ", "A"):
                continue
            key = (line[21], line[22:27], line[12:16])   # chain, residue number+icode, atom name
            if key in seen:
                continue
            seen.add(key)
            atoms.append({
                "x": float(line[30:38]), "y": float(line[38:46]), "z": float(line[46:54]),
                "element": el, "atom": line[12:16].strip(), "resname": line[17:20].strip(),
                "chain": line[21], "resseq": line[22:27].strip(),
                "radius": VDW.get(el, DEFAULT_RADIUS),
            })
    return atoms


def write_inputs(atoms, outdir, pid):
    xyzr = os.path.join(outdir, f"{pid}.xyzr")
    with open(xyzr, "w") as f:
        for a in atoms:
            f.write(f"{a['x']:9.3f} {a['y']:9.3f} {a['z']:9.3f} {a['radius']:5.2f}\n")
    with open(os.path.join(outdir, f"{pid}_atoms.tsv"), "w", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["index", "chain", "resseq", "resname", "atom", "element", "radius"])
        for i, a in enumerate(atoms, start=1):           # MSMS numbers atoms from 1
            w.writerow([i, a["chain"], a["resseq"], a["resname"], a["atom"],
                        a["element"], a["radius"]])
    return xyzr


def run_msms(msms, xyzr, out_prefix, probe, densities):
    """Run MSMS; returns (n_vertices, n_faces, density_used) or None on failure."""
    for d in densities:
        for ext in (".vert", ".face"):
            if os.path.exists(out_prefix + ext):
                os.remove(out_prefix + ext)
        cmd = [msms, "-if", xyzr, "-of", out_prefix,
               "-probe_radius", str(probe), "-density", str(d), "-no_area"]
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              universal_newlines=True)
        with open(out_prefix + ".log", "w") as log:
            log.write(" ".join(cmd) + "\n\n" + proc.stdout)
        if proc.returncode == 0 and os.path.exists(out_prefix + ".vert") \
                and os.path.exists(out_prefix + ".face"):
            return count(out_prefix + ".vert"), count(out_prefix + ".face"), d
    return None


def count(path):
    """MSMS files: comment lines start with '#', then a header line whose first
    number is the count of records that follow."""
    with open(path) as f:
        for line in f:
            if not line.startswith("#"):
                return int(line.split()[0])
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set-a", required=True, help="the folder made by build_set_a.py")
    ap.add_argument("--msms", default="msms", help="path to the MSMS program")
    ap.add_argument("--probe-ms", type=float, default=1.4)
    ap.add_argument("--probe-env", type=float, default=5.0)
    ap.add_argument("--density", type=float, default=3.0, help="vertices per square A")
    ap.add_argument("--only", help="process just this PDB ID")
    ap.add_argument("--no-msms", action="store_true", help="only write the input files")
    args = ap.parse_args()

    if not args.no_msms and shutil.which(args.msms) is None:
        sys.exit(f"Cannot find MSMS ('{args.msms}'). Activate the conda environment first.")

    pdb_dir = os.path.join(args.set_a, "pdb")
    surf_dir = os.path.join(args.set_a, "surfaces")
    ids = sorted(f[:-4] for f in os.listdir(pdb_dir) if f.endswith(".pdb"))
    if args.only:
        ids = [i for i in ids if i == args.only.lower()]
    densities = sorted({args.density, 2.0, 1.0}, reverse=True)

    rows = []
    for pid in ids:
        outdir = os.path.join(surf_dir, pid)
        os.makedirs(outdir, exist_ok=True)
        atoms = clean_atoms(os.path.join(pdb_dir, f"{pid}.pdb"))
        xyzr = write_inputs(atoms, outdir, pid)
        row = {"pdb_id": pid, "protein_atoms": len(atoms),
               "chains": "".join(sorted({a["chain"] for a in atoms}))}
        if not args.no_msms:
            for label, probe in (("ms", args.probe_ms), ("env", args.probe_env)):
                res = run_msms(args.msms, xyzr, os.path.join(outdir, f"{pid}_{label}"),
                               probe, densities)
                row[f"{label}_vertices"], row[f"{label}_faces"], row[f"{label}_density"] = \
                    res if res else ("FAILED", "", "")
        rows.append(row)
        print(f"  {pid}: {len(atoms)} atoms  "
              f"MS {row.get('ms_vertices', '-')} vertices  "
              f"ME {row.get('env_vertices', '-')} vertices", file=sys.stderr)

    out_csv = os.path.join(args.set_a, "surfaces_summary.csv")
    with open(out_csv, "w", newline="") as f:
        fields = ["pdb_id", "protein_atoms", "chains", "ms_vertices", "ms_faces",
                  "ms_density", "env_vertices", "env_faces", "env_density"]
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    failed = [r["pdb_id"] for r in rows
              if "FAILED" in (r.get("ms_vertices"), r.get("env_vertices"))]
    print(f"done: {len(rows)} proteins, {len(failed)} with a failed surface {failed}")
    print("wrote", out_csv)


if __name__ == "__main__":
    main()
