#!/usr/bin/env python3
"""
find_cavities.py  --  SCREEN stage 3: from the two surfaces to a list of cavities.

For each protein in <set_a>/surfaces/<id>/:
  1. DEPTH     depth of every molecular-surface (MS) vertex = distance to the
               nearest envelope (ME) vertex, found with a k-d tree
  2. CUTOFF    a vertex is "deep" if depth > --cutoff (default 2.0 A)
  3. GROUP     deep vertices joined by triangle edges form one group
               (connected components = the flood fill)
  4. CONTRACT  remove every deep vertex that touches a non-deep vertex
               (repeated --erode times, default 1), then group again
  5. EXPAND    removed deep vertices that touch a surviving cavity rejoin it
               (repeated --erode times). A vertex touching two cavities joins
               the larger one. Cavities that vanished in step 4 stay gone.
  6. MEASURE   area, depth, lining atoms/residues; cavities ranked by area (1 = largest)
  7. DRUG CHECK  preliminary label: a lining atom within --contact A (default 4.0)
               of a drug atom is "in contact"; the cavity with the largest fraction
               of its surface in contact is the primary drug cavity

Outputs:
  <set_a>/surfaces/<id>/<id>_cavities.npz   per-vertex depth, deep flag, cavity rank
  <set_a>/cavities.csv                      one row per cavity
  <set_a>/cavity_summary.csv                one row per protein
Usage:
  python find_cavities.py --set-a set_a --only 1azm
  python find_cavities.py --set-a set_a
"""
import argparse
import csv
import os
import sys

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree


# ---------- reading files ----------

def read_msms(path):
    """MSMS .vert/.face: '#' comment lines, one header line, then numbers."""
    skip = 0
    with open(path) as f:
        for line in f:
            skip += 1
            if not line.startswith("#"):
                break                      # this was the header line
    return np.loadtxt(path, skiprows=skip, ndmin=2)


def read_atoms(path):
    with open(path) as f:
        return list(csv.DictReader(f, delimiter="\t"))


def read_xyz(path):
    return np.loadtxt(path, ndmin=2)[:, :3]


def read_ligand(path):
    xyz = []
    with open(path) as f:
        for line in f:
            if line.startswith(("ATOM", "HETATM")):
                xyz.append([float(line[30:38]), float(line[38:46]), float(line[46:54])])
    return np.array(xyz).reshape(-1, 3)


# ---------- the algorithm ----------

def adjacency(faces, n):
    """Sparse n x n matrix with a 1 wherever two vertices share a triangle edge."""
    a, b, c = faces[:, 0], faces[:, 1], faces[:, 2]
    i = np.concatenate([a, b, c, b, c, a])
    j = np.concatenate([b, c, a, a, b, c])
    A = coo_matrix((np.ones(len(i), dtype=np.int32), (i, j)), shape=(n, n)).tocsr()
    A.data[:] = 1
    return A


def components(A, mask):
    """Label connected groups among the vertices where mask is True; -1 elsewhere."""
    labels = np.full(A.shape[0], -1, dtype=np.int64)
    idx = np.flatnonzero(mask)
    if idx.size:
        _, lab = connected_components(A[idx][:, idx], directed=False)
        labels[idx] = lab
    return labels


def contract_expand(A, deep, erode=1):
    """Contract (remove boundary of the deep region), regroup, then regrow."""
    core = deep.copy()
    for _ in range(erode):
        touches_outside = (A @ (~core).astype(np.int32)) > 0
        core &= ~touches_outside
    labels = components(A, core)
    size = np.bincount(labels[labels >= 0]) if (labels >= 0).any() else np.array([])

    for _ in range(erode):
        candidates = np.flatnonzero(deep & (labels < 0))
        if candidates.size == 0:
            break
        new = labels.copy()
        rows = A[candidates]
        for r, v in enumerate(candidates):
            nb = rows.indices[rows.indptr[r]:rows.indptr[r + 1]]
            near = np.unique(labels[nb][labels[nb] >= 0])
            if near.size:
                new[v] = near[np.argmax(size[near])]   # tie -> lower id (argmax takes the first)
        labels = new
    return labels


def triangle_areas(xyz, faces):
    p0, p1, p2 = xyz[faces[:, 0]], xyz[faces[:, 1]], xyz[faces[:, 2]]
    return 0.5 * np.linalg.norm(np.cross(p1 - p0, p2 - p0), axis=1)


# ---------- one protein ----------

def process(pid, sdir, lig_path, args):
    vert = read_msms(os.path.join(sdir, f"{pid}_ms.vert"))
    face = read_msms(os.path.join(sdir, f"{pid}_ms.face"))
    env = read_msms(os.path.join(sdir, f"{pid}_env.vert"))
    atoms = read_atoms(os.path.join(sdir, f"{pid}_atoms.tsv"))
    atom_xyz = read_xyz(os.path.join(sdir, f"{pid}.xyzr"))

    xyz = vert[:, :3]
    atom_of_vertex = np.clip(vert[:, 7].astype(int) - 1, 0, len(atoms) - 1)  # MSMS counts from 1
    faces = face[:, :3].astype(int) - 1

    # 1-2. depth and cutoff
    depth, _ = cKDTree(env[:, :3]).query(xyz)
    deep = depth > args.cutoff

    # 3-5. group, contract, expand
    A = adjacency(faces, len(xyz))
    n_before = len(set(components(A, deep)[deep])) if deep.any() else 0
    labels = contract_expand(A, deep, args.erode)

    # 6. measure; rank by area
    areas = triangle_areas(xyz, faces)
    fl = labels[faces]
    whole = (fl[:, 0] >= 0) & (fl[:, 0] == fl[:, 1]) & (fl[:, 1] == fl[:, 2])
    ids = np.unique(labels[labels >= 0])
    cav_area = {c: areas[whole & (fl[:, 0] == c)].sum() for c in ids}

    # Discard cavities below the minimum floor area. A fine triangulation picks up
    # single-atom dents that GRASP would not have resolved; these also distort the
    # primary-cavity rule, because a tiny fragment fully covered by the drug scores
    # a 100% contact fraction. Their vertices become unassigned (label -1).
    n_all = len(ids)
    keep = [c for c in ids if cav_area[c] >= args.min_area]
    if len(keep) < n_all:
        drop = np.isin(labels, [c for c in ids if c not in set(keep)])
        labels = labels.copy()
        labels[drop] = -1
        fl = labels[faces]
        whole = (fl[:, 0] >= 0) & (fl[:, 0] == fl[:, 1]) & (fl[:, 1] == fl[:, 2])
    ids = np.array(keep)
    order = sorted(ids, key=lambda c: -cav_area[c])
    rank_of = {c: r + 1 for r, c in enumerate(order)}
    rank = np.array([rank_of.get(c, -1) for c in labels])

    # 7. drug contact (preliminary labels)
    lig = read_ligand(lig_path) if os.path.exists(lig_path) else np.zeros((0, 3))
    if len(lig):
        atom_contact = cKDTree(lig).query(atom_xyz)[0] <= args.contact
    else:
        atom_contact = np.zeros(len(atoms), dtype=bool)
    vertex_contact = atom_contact[atom_of_vertex]

    rows = []
    for c in order:
        m = labels == c
        a_idx = np.unique(atom_of_vertex[m])
        residues = {(atoms[i]["chain"], atoms[i]["resseq"]) for i in a_idx}
        frac = vertex_contact[m].mean()
        rows.append({"pdb_id": pid, "rank": rank_of[c], "n_vertices": int(m.sum()),
                     "area": round(float(cav_area[c]), 1),
                     "mean_depth": round(float(depth[m].mean()), 2),
                     "max_depth": round(float(depth[m].max()), 2),
                     "n_atoms": len(a_idx), "n_residues": len(residues),
                     "contact_fraction": round(float(frac), 3),
                     "touches_drug": bool(frac > 0), "label": "negative"})
    touching = [r for r in rows if r["touches_drug"]]
    if touching:
        primary = max(touching, key=lambda r: (r["contact_fraction"], r["area"]))
        for r in touching:
            r["label"] = "primary" if r is primary else "secondary"

    np.savez_compressed(os.path.join(sdir, f"{pid}_cavities.npz"),
                        depth=depth.astype(np.float32), deep=deep, cavity_rank=rank)
    summary = {"pdb_id": pid, "ms_vertices": len(xyz), "deep_vertices": int(deep.sum()),
               "groups_before_contract": n_before, "cavities": len(rows),
               "cavities_before_min_area": n_all,
               "drug_atoms": len(lig), "cavities_touching_drug": len(touching),
               "primary_rank": next((r["rank"] for r in rows if r["label"] == "primary"), ""),
               "primary_area": next((r["area"] for r in rows if r["label"] == "primary"), "")}
    return rows, summary


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set-a", required=True)
    ap.add_argument("--cutoff", type=float, default=2.0, help="depth cutoff in A")
    ap.add_argument("--erode", type=int, default=1, help="contraction/expansion steps")
    ap.add_argument("--contact", type=float, default=4.0, help="drug contact distance in A")
    ap.add_argument("--min-area", type=float, default=10.0,
                    help="discard cavities whose floor area is below this (A^2)")
    ap.add_argument("--only")
    args = ap.parse_args()

    surf = os.path.join(args.set_a, "surfaces")
    ids = sorted(os.listdir(surf))
    if args.only:
        ids = [i for i in ids if i == args.only.lower()]

    all_rows, summaries = [], []
    for pid in ids:
        lig = os.path.join(args.set_a, "ligands", f"{pid}_ligand.pdb")
        try:
            rows, s = process(pid, os.path.join(surf, pid), lig, args)
        except Exception as e:                      # keep going; report at the end
            print(f"  {pid}: ERROR {e}", file=sys.stderr)
            summaries.append({"pdb_id": pid, "cavities": "ERROR"})
            continue
        all_rows += rows
        summaries.append(s)
        print(f"  {pid}: {s['cavities']} cavities (of {s['cavities_before_min_area']} found), "
              f"drug touches {s['cavities_touching_drug']}, primary is rank "
              f"{s['primary_rank'] or '-'}", file=sys.stderr)

    with open(os.path.join(args.set_a, "cavities.csv"), "w", newline="") as f:
        if all_rows:
            w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
            w.writeheader()
            w.writerows(all_rows)
    with open(os.path.join(args.set_a, "cavity_summary.csv"), "w", newline="") as f:
        fields = ["pdb_id", "ms_vertices", "deep_vertices", "groups_before_contract",
                  "cavities", "cavities_before_min_area", "drug_atoms",
                  "cavities_touching_drug", "primary_rank", "primary_area"]
        w = csv.DictWriter(f, fieldnames=fields, restval="")
        w.writeheader()
        w.writerows(summaries)

    ok = [s for s in summaries if s["cavities"] != "ERROR"]
    n = len(ok)
    if n:
        total = sum(s["cavities"] for s in ok)
        raw = sum(s["cavities_before_min_area"] for s in ok)
        prim = sum(1 for s in ok if s["primary_rank"] != "")
        sec = sum(max(s["cavities_touching_drug"] - 1, 0) for s in ok)
        largest = sum(1 for s in ok if s["primary_rank"] == 1)
        print(f"\nproteins: {n}   errors: {len(summaries) - n}   "
              f"min cavity area: {args.min_area:g} A2")
        print(f"cavities: {total} ({total / n:.1f} per protein), "
              f"from {raw} before the area filter   [paper: 1347, 13.6 per protein]")
        print(f"drug touches at least one cavity: {prim}/{n}   [paper: 99/99]")
        print(f"secondary drug-touching cavities: {sec}   [paper: 61]")
        print(f"primary cavity is the largest: {largest}/{n} "
              f"({100 * largest / n:.1f}%)   [paper: 71.7%]")


if __name__ == "__main__":
    main()
