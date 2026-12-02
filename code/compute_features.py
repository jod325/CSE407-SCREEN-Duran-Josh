#!/usr/bin/env python3
"""
compute_features.py  --  SCREEN stage 4: describe every cavity with a property profile.

Reads the surfaces and cavity labels produced by make_surfaces.py and
find_cavities.py and writes one feature row per cavity.

The paper computes 408 attributes in 8 categories (Nayal & Honig 2006, p. 895).
Most of those 408 are repeated statistics (average, standard deviation, minimum,
maximum, entropy, histogram bins) of a much smaller number of underlying
measurements, and several rely on programs that are no longer distributed.
This script computes the same eight categories from the same measurements; the
exact count differs and is printed at the end.

Substitutions, each stated so they can be defended:
  * Electrostatics: the paper used CHARMM22 charges with DelPhi, a
    Poisson-Boltzmann solver. DelPhi is not freely available, so the potential at
    each vertex is computed as a distance-damped Coulomb sum over nearby atoms
    using a simplified partial-charge table. This keeps the same quantity
    (electrostatic potential on the cavity surface) with a cruder solvent model.
  * Secondary structure: the paper used DSSP. Here the HELIX and SHEET records
    already present in the PDB file are used instead. Same assignment, taken
    from the depositors rather than recomputed.
  * Curvature: the paper used GRASP. Here the principal curvatures are estimated
    from the triangulation itself (angle deficit for Gaussian curvature, normal
    variation across edges for mean curvature), then combined with the paper's
    own formulas for K, H, curvedness R and shape index S.
  * Per-atom accessible area: taken as the molecular-surface area carried by the
    triangles sitting over that atom, rather than a separate ASA calculation.

Usage:
  python compute_features.py --set-a set_a                 # all proteins
  python compute_features.py --set-a set_a --only 1azm     # one, for testing
Output:
  <set_a>/features.csv      one row per cavity: ids, label, and every attribute
"""
import argparse
import csv
import os
import sys
from collections import defaultdict

import numpy as np
from scipy.sparse import coo_matrix
from scipy.spatial import cKDTree

# ---------------------------------------------------------------- tables

# Kyte-Doolittle hydropathy; positive is hydrophobic.
KD = {"ILE": 4.5, "VAL": 4.2, "LEU": 3.8, "PHE": 2.8, "CYS": 2.5, "MET": 1.9,
      "ALA": 1.8, "GLY": -0.4, "THR": -0.7, "SER": -0.8, "TRP": -0.9, "TYR": -1.3,
      "PRO": -1.6, "HIS": -3.2, "GLU": -3.5, "GLN": -3.5, "ASP": -3.5, "ASN": -3.5,
      "LYS": -3.9, "ARG": -4.5}

# Fauchere-Pliska octanol-to-water transfer free energy (kcal/mol).
LOGP = {"TRP": 2.25, "ILE": 1.80, "PHE": 1.79, "LEU": 1.70, "CYS": 1.54, "MET": 1.23,
        "VAL": 1.22, "TYR": 0.96, "PRO": 0.72, "ALA": 0.31, "THR": 0.26, "HIS": 0.13,
        "GLY": 0.00, "SER": -0.04, "GLN": -0.22, "ASN": -0.60, "GLU": -0.64,
        "ASP": -0.77, "LYS": -0.99, "ARG": -1.01}

# Atomic solvation parameters (Eisenberg & McLachlan), cal/(mol.A^2), by element.
ASP = {"C": 16.0, "N": -6.0, "O": -6.0, "S": 21.0}

# Theoretical maximum solvent-accessible area per residue (Tien et al. 2013), A^2.
MAXASA = {"ALA": 129, "ARG": 274, "ASN": 195, "ASP": 193, "CYS": 167, "GLU": 223,
          "GLN": 225, "GLY": 104, "HIS": 224, "ILE": 197, "LEU": 201, "LYS": 236,
          "MET": 224, "PHE": 240, "PRO": 159, "SER": 155, "THR": 172, "TRP": 285,
          "TYR": 263, "VAL": 174}

# Side-chain conformational entropy of the unfolded state (Pickett & Sternberg),
# kcal/(mol.K) scale as used in the paper's equation 7.
SFREE = {"ALA": 0.0, "ARG": 2.13, "ASN": 0.81, "ASP": 0.61, "CYS": 0.55, "GLN": 2.02,
         "GLU": 1.65, "GLY": 0.0, "HIS": 0.96, "ILE": 0.67, "LEU": 0.80, "LYS": 2.21,
         "MET": 1.61, "PHE": 0.72, "PRO": 0.0, "SER": 0.55, "THR": 0.48, "TRP": 0.97,
         "TYR": 0.98, "VAL": 0.33}

AA20 = sorted(KD)

# Simplified partial charges, (residue, atom) first then element fallback.
# Stands in for the full CHARMM22 set; keeps the sign and rough size of the charge.
CHARGE_ATOM = {("ASP", "OD1"): -0.55, ("ASP", "OD2"): -0.55, ("ASP", "CG"): 0.62,
               ("GLU", "OE1"): -0.55, ("GLU", "OE2"): -0.55, ("GLU", "CD"): 0.62,
               ("LYS", "NZ"): -0.30, ("ARG", "NH1"): -0.70, ("ARG", "NH2"): -0.70,
               ("ARG", "CZ"): 0.64, ("ARG", "NE"): -0.70, ("HIS", "ND1"): -0.36,
               ("HIS", "NE2"): -0.36, ("ASN", "OD1"): -0.55, ("ASN", "ND2"): -0.62,
               ("GLN", "OE1"): -0.55, ("GLN", "NE2"): -0.62, ("SER", "OG"): -0.66,
               ("THR", "OG1"): -0.66, ("TYR", "OH"): -0.54, ("TRP", "NE1"): -0.51,
               ("CYS", "SG"): -0.23}
CHARGE_ELEM = {"C": 0.07, "N": -0.47, "O": -0.51, "S": -0.09}

# Hydrogen-bond capability by element: N and O donate and/or accept.
DONOR_ELEM = {"N", "O"}
ACCEPTOR_ELEM = {"O", "N", "S"}


# ---------------------------------------------------------------- readers

def read_msms(path):
    skip = 0
    with open(path) as f:
        for line in f:
            skip += 1
            if not line.startswith("#"):
                break
    return np.loadtxt(path, skiprows=skip, ndmin=2)


def read_atoms(path):
    with open(path) as f:
        return list(csv.DictReader(f, delimiter="\t"))


def read_secondary_structure(pdb_path):
    """{(chain, resseq): 'H'|'E'} from the HELIX and SHEET records."""
    ss = {}
    if not os.path.exists(pdb_path):
        return ss
    with open(pdb_path) as f:
        for line in f:
            try:
                if line.startswith("HELIX "):
                    ch, a, b = line[19], int(line[21:25]), int(line[33:37])
                    code = "H"
                elif line.startswith("SHEET "):
                    ch, a, b = line[21], int(line[22:26]), int(line[33:37])
                    code = "E"
                else:
                    continue
            except ValueError:
                continue
            for r in range(a, b + 1):
                ss[(ch, str(r))] = code
    return ss


# ---------------------------------------------------------------- geometry

def triangle_areas(xyz, faces):
    p0, p1, p2 = xyz[faces[:, 0]], xyz[faces[:, 1]], xyz[faces[:, 2]]
    return 0.5 * np.linalg.norm(np.cross(p1 - p0, p2 - p0), axis=1)


def prism_volume(p, q, faces):
    """Volume enclosed between the cavity floor (p) and its ceiling (q).

    This is the paper's Gauss-theorem volume (its equation 1) evaluated on a
    closed surface made of the floor patch, the matching ceiling patch, and the
    side walls joining them. Each floor triangle and the ceiling triangle above
    it bound one prism; a prism splits exactly into three tetrahedra, and the
    tetrahedron volumes are summed.
    """
    a, b, c = faces[:, 0], faces[:, 1], faces[:, 2]
    total = 0.0
    for tet in (((p, a), (p, b), (p, c), (q, a)),
                ((p, b), (p, c), (q, a), (q, b)),
                ((p, c), (q, a), (q, b), (q, c))):
        v0, v1, v2, v3 = (arr[idx] for arr, idx in tet)
        total += np.abs(np.einsum("ij,ij->i",
                                  np.cross(v1 - v0, v2 - v0), v3 - v0)).sum() / 6.0
    return float(total)


def discrete_curvature(xyz, normals, faces, n_vertices):
    """Per-vertex Gaussian and mean curvature estimated from the triangulation.

    Gaussian curvature uses the angle deficit (2*pi minus the incident angles)
    divided by one third of the incident triangle area. Mean curvature is
    estimated from how much the surface normal turns across each incident edge.
    """
    ang = np.zeros(n_vertices)
    amix = np.zeros(n_vertices)
    areas = triangle_areas(xyz, faces)
    for i in range(3):
        a = faces[:, i]
        b = faces[:, (i + 1) % 3]
        c = faces[:, (i + 2) % 3]
        u = xyz[b] - xyz[a]
        v = xyz[c] - xyz[a]
        nu = np.linalg.norm(u, axis=1)
        nv = np.linalg.norm(v, axis=1)
        cosang = np.clip(np.einsum("ij,ij->i", u, v) / np.maximum(nu * nv, 1e-9), -1, 1)
        np.add.at(ang, a, np.arccos(cosang))
        np.add.at(amix, a, areas / 3.0)
    amix = np.maximum(amix, 1e-6)
    K = (2 * np.pi - ang) / amix

    # Mean curvature: average signed normal turn over incident edges.
    turn = np.zeros(n_vertices)
    cnt = np.zeros(n_vertices)
    for i in range(3):
        a = faces[:, i]
        b = faces[:, (i + 1) % 3]
        e = xyz[b] - xyz[a]
        le = np.maximum(np.linalg.norm(e, axis=1), 1e-9)
        dn = normals[b] - normals[a]
        t = np.einsum("ij,ij->i", dn, e / le[:, None]) / le
        for src, val in ((a, t), (b, t)):
            np.add.at(turn, src, val)
            np.add.at(cnt, src, 1.0)
    H = turn / np.maximum(cnt, 1)

    # Principal curvatures from K and H, then the paper's shape descriptors.
    disc = np.sqrt(np.maximum(H * H - K, 0.0))
    kmax, kmin = H + disc, H - disc
    R = np.sqrt((kmin ** 2 + kmax ** 2) / 2.0)
    denom = kmax - kmin
    S = -(2.0 / np.pi) * np.arctan(np.divide(kmax + kmin, denom,
                                             out=np.zeros_like(denom),
                                             where=np.abs(denom) > 1e-9))
    return K, H, R, S


# ---------------------------------------------------------------- statistics

def stats(name, values, weights=None, bins=None, lo=None, hi=None):
    """Average, sd, min, max, entropy and optional histogram bins of one measure.

    This is how the paper turns a handful of measurements into hundreds of
    attributes: each measured quantity contributes several summary statistics.
    """
    out = {}
    v = np.asarray(values, dtype=float)
    if v.size == 0:
        v = np.zeros(1)
    w = np.ones_like(v) if weights is None else np.asarray(weights, dtype=float)
    w = w / max(w.sum(), 1e-12)
    mean = float((v * w).sum())
    var = float((w * (v - mean) ** 2).sum())
    out[f"{name}_mean"] = mean
    out[f"{name}_sd"] = float(np.sqrt(max(var, 0.0)))
    out[f"{name}_min"] = float(v.min())
    out[f"{name}_max"] = float(v.max())
    if bins:
        lo = v.min() if lo is None else lo
        hi = v.max() if hi is None else hi
        edges = np.linspace(lo, hi, bins + 1)
        h, _ = np.histogram(np.clip(v, lo, hi), bins=edges, weights=w)
        p = h / max(h.sum(), 1e-12)
        for i, frac in enumerate(p):
            out[f"{name}_bin{i}"] = float(frac)
        out[f"{name}_entropy"] = float(-(p[p > 0] * np.log(p[p > 0])).sum())
    return out


# ---------------------------------------------------------------- per protein

def process(pid, set_a, args):
    sdir = os.path.join(set_a, "surfaces", pid)
    vert = read_msms(os.path.join(sdir, f"{pid}_ms.vert"))
    face = read_msms(os.path.join(sdir, f"{pid}_ms.face"))
    atoms = read_atoms(os.path.join(sdir, f"{pid}_atoms.tsv"))
    atom_xyz = np.loadtxt(os.path.join(sdir, f"{pid}.xyzr"), ndmin=2)[:, :3]
    npz = np.load(os.path.join(sdir, f"{pid}_cavities.npz"))
    depth, rank = npz["depth"], npz["cavity_rank"]

    xyz = vert[:, :3]
    normals = vert[:, 3:6]
    atom_of_vertex = np.clip(vert[:, 7].astype(int) - 1, 0, len(atoms) - 1)
    faces = face[:, :3].astype(int) - 1
    areas = triangle_areas(xyz, faces)

    ss = read_secondary_structure(os.path.join(set_a, "pdb", f"{pid}.pdb"))

    # Area carried by each vertex and each atom (stands in for per-atom ASA).
    vert_area = np.zeros(len(xyz))
    for i in range(3):
        np.add.at(vert_area, faces[:, i], areas / 3.0)
    atom_area = np.zeros(len(atoms))
    np.add.at(atom_area, atom_of_vertex, vert_area)

    # Relative accessibility and side-chain entropy per residue (paper eq. 7).
    res_area = defaultdict(float)
    res_name = {}
    for i, a in enumerate(atoms):
        key = (a["chain"], a["resseq"])
        res_area[key] += atom_area[i]
        res_name[key] = a["resname"]
    res_entropy = {}
    for key, ar in res_area.items():
        rn = res_name[key]
        rel = ar / MAXASA.get(rn, 200.0)
        sfree = SFREE.get(rn, 1.0)
        res_entropy[key] = sfree if rel > 0.60 else 10.0 * rel * sfree / 6.0

    # Electrostatic potential at each vertex: damped Coulomb sum over nearby atoms.
    charges = np.array([CHARGE_ATOM.get((a["resname"], a["atom"]),
                                        CHARGE_ELEM.get(a["element"], 0.0))
                        for a in atoms])
    # Summed over the nearest atoms only: the 1/d^2 damping makes distant atoms
    # negligible, and a fixed-k query stays vectorised over all vertices at once.
    tree = cKDTree(atom_xyz)
    k = int(min(64, len(atom_xyz)))
    dist, nbr = tree.query(xyz, k=k)
    if dist.ndim == 1:
        dist, nbr = dist[:, None], nbr[:, None]
    dist = np.maximum(dist, 1.0)
    pot = np.where(dist <= 10.0, charges[nbr] / (dist * dist), 0.0).sum(axis=1)

    K, H, R, S = discrete_curvature(xyz, normals, faces, len(xyz))

    # Per-vertex properties mapped from the atom underneath (the paper's approach).
    v_res = [atoms[i]["resname"] for i in atom_of_vertex]
    v_elem = [atoms[i]["element"] for i in atom_of_vertex]
    v_kd = np.array([KD.get(r, 0.0) for r in v_res])
    v_logp = np.array([LOGP.get(r, 0.0) for r in v_res])
    v_asp = np.array([ASP.get(e, 0.0) for e in v_elem])
    v_donor = np.array([e in DONOR_ELEM for e in v_elem], dtype=float)
    v_acceptor = np.array([e in ACCEPTOR_ELEM for e in v_elem], dtype=float)
    v_ss = [ss.get((atoms[i]["chain"], atoms[i]["resseq"]), "C") for i in atom_of_vertex]
    v_entropy = np.array([res_entropy.get((atoms[i]["chain"], atoms[i]["resseq"]), 0.0)
                          for i in atom_of_vertex])

    rows = []
    for cav in sorted(set(rank[rank > 0])):
        m = rank == cav
        idx = np.flatnonzero(m)
        if idx.size < 4:
            continue
        fmask = m[faces[:, 0]] & m[faces[:, 1]] & m[faces[:, 2]]
        cf, ca = faces[fmask], areas[fmask]
        if cf.shape[0] == 0:
            continue
        w = vert_area[idx]
        p = xyz[idx]
        d = depth[idx]

        # ---- 1. size
        area = float(ca.sum())
        ceiling = xyz + normals * depth[:, None]       # floor vertex pushed up to the envelope
        vol = prism_volume(xyz, ceiling, cf)
        a_idx = np.unique(atom_of_vertex[idx])
        residues = {(atoms[i]["chain"], atoms[i]["resseq"]) for i in a_idx}
        centred = p - p.mean(axis=0)
        diameter = float(2.0 * np.linalg.norm(centred, axis=1).max())
        f = {"area": area, "volume": vol, "n_vertices": int(idx.size),
             "n_atoms": int(a_idx.size), "n_residues": len(residues),
             "diameter": diameter,
             "area_per_residue": area / max(len(residues), 1),
             "volume_per_area": vol / max(area, 1e-6),
             "sphericity": float(area ** 1.5 / max(vol, 1e-6))}

        # ---- 2. shape: depth, moments of inertia, curvature
        f.update(stats("depth", d, w, bins=10, lo=0.0, hi=15.0))
        f["depth_range"] = float(d.max() - d.min())
        cov = np.cov((centred * np.sqrt(w)[:, None]).T) if idx.size > 3 else np.eye(3)
        ev = np.sort(np.linalg.eigvalsh(cov))[::-1]
        for i, e in enumerate(ev):
            f[f"inertia_{i}"] = float(e)
            f[f"inertia_{i}_norm"] = float(e / max(idx.size, 1))
        f["inertia_ratio_01"] = float(ev[0] / max(ev[1], 1e-9))
        f["inertia_ratio_12"] = float(ev[1] / max(ev[2], 1e-9))
        f["inertia_ratio_02"] = float(ev[0] / max(ev[2], 1e-9))
        f.update(stats("gauss_curv", K[idx], w, bins=6, lo=-1.0, hi=1.0))
        f.update(stats("mean_curv", H[idx], w, bins=6, lo=-1.0, hi=1.0))
        f.update(stats("curvedness", R[idx], w, bins=6, lo=0.0, hi=2.0))
        f.update(stats("shape_index", S[idx], w, bins=6, lo=-1.0, hi=1.0))
        f["curvedness_below_0.5"] = float(w[R[idx] < 0.5].sum() / max(w.sum(), 1e-12))

        # ---- 3. hydrophobicity
        f.update(stats("kyte_doolittle", v_kd[idx], w, bins=6, lo=-4.5, hi=4.5))
        f.update(stats("logp", v_logp[idx], w, bins=6, lo=-1.1, hi=2.3))
        f["hydrophobic_fraction"] = float(w[v_kd[idx] > 0].sum() / max(w.sum(), 1e-12))
        f["logp_between_-1_and_0"] = float(
            w[(v_logp[idx] >= -1.0) & (v_logp[idx] < 0.0)].sum() / max(w.sum(), 1e-12))
        f["e_solv"] = float((vert_area[idx] * v_asp[idx]).sum())

        # ---- 4. electrostatics
        f.update(stats("potential", pot[idx], w, bins=8, lo=-0.5, hi=0.5))
        f["potential_positive_fraction"] = float(w[pot[idx] > 0].sum() / max(w.sum(), 1e-12))

        # ---- 5. hydrogen bonding
        f["donor_fraction"] = float((w * v_donor[idx]).sum() / max(w.sum(), 1e-12))
        f["acceptor_fraction"] = float((w * v_acceptor[idx]).sum() / max(w.sum(), 1e-12))
        f["hbond_fraction"] = float(
            (w * np.maximum(v_donor[idx], v_acceptor[idx])).sum() / max(w.sum(), 1e-12))
        f["hbond_density"] = f["hbond_fraction"] * idx.size / max(area, 1e-6)

        # ---- 6. amino acid composition
        tot = max(w.sum(), 1e-12)
        comp = defaultdict(float)
        for j, i in enumerate(idx):
            comp[v_res[i]] += w[j]
        for aa in AA20:
            f[f"aa_{aa}"] = float(comp.get(aa, 0.0) / tot)

        # ---- 7. secondary structure
        sscount = defaultdict(float)
        for j, i in enumerate(idx):
            sscount[v_ss[i]] += w[j]
        for code, nm in (("H", "helix"), ("E", "sheet"), ("C", "coil")):
            f[f"ss_{nm}"] = float(sscount.get(code, 0.0) / tot)

        # ---- 8. rigidity
        f.update(stats("sidechain_entropy", v_entropy[idx], w, bins=6, lo=0.0, hi=2.3))

        rows.append({"pdb_id": pid, "cavity": int(cav), "rank": int(cav), **f})
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set-a", required=True)
    ap.add_argument("--only")
    ap.add_argument("--out", default=None, help="output CSV (default <set-a>/features.csv)")
    args = ap.parse_args()

    # Labels produced by find_cavities.py, keyed by (protein, rank).
    labels = {}
    with open(os.path.join(args.set_a, "cavities.csv")) as f:
        for r in csv.DictReader(f):
            labels[(r["pdb_id"], int(r["rank"]))] = (r["label"],
                                                     float(r["contact_fraction"]))

    surf = os.path.join(args.set_a, "surfaces")
    ids = sorted(os.listdir(surf))
    if args.only:
        ids = [i for i in ids if i == args.only.lower()]

    all_rows = []
    for pid in ids:
        try:
            rows = process(pid, args.set_a, args)
        except Exception as e:
            print(f"  {pid}: ERROR {e}", file=sys.stderr)
            continue
        for r in rows:
            lab, frac = labels.get((r["pdb_id"], r["rank"]), ("negative", 0.0))
            r["label"] = lab
            r["contact_fraction"] = frac
        all_rows += rows
        print(f"  {pid}: {len(rows)} cavities described", file=sys.stderr)

    if not all_rows:
        sys.exit("no cavities described")
    out = args.out or os.path.join(args.set_a, "features.csv")
    meta = ["pdb_id", "cavity", "rank", "label", "contact_fraction"]
    feats = [k for k in all_rows[0] if k not in meta]
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=meta + feats, restval=0.0)
        w.writeheader()
        w.writerows(all_rows)

    n_prim = sum(r["label"] == "primary" for r in all_rows)
    n_sec = sum(r["label"] == "secondary" for r in all_rows)
    print(f"\ncavities described: {len(all_rows)}   attributes per cavity: {len(feats)}")
    print(f"primary: {n_prim}   secondary (excluded from training): {n_sec}   "
          f"negative: {len(all_rows) - n_prim - n_sec}")
    print(f"training set after excluding secondary: {len(all_rows) - n_sec}"
          f"   [paper: 1286 = 99 + 1187]")
    print("wrote", out)


if __name__ == "__main__":
    main()
