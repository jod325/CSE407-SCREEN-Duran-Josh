#!/usr/bin/env python3
"""
build_set_b.py  --  the CSE 407 extension: Perola's criteria applied to today's PDB.

The original data set is Perola et al.'s 100 complexes, chosen in 2004. This
script applies the same four selection rules to the PDB as it stands now, so the
extended set is built by the same logic rather than by a new one:

  (1) diverse set of proteins  -> one representative per 30% sequence-identity
                                  cluster, so near-identical proteins are not
                                  counted many times over
  (2) drug or drug-like ligand -> molecular weight 200-600 and 1-12 rotatable
                                  bonds, the range of orally delivered drugs
  (3) high-quality structure   -> X-ray, resolution < 3.0 A
  (4) measured binding data    -> a binding affinity recorded in PDBBind,
                                  Binding MOAD or BindingDB

Two further steps the original did not need:
  * ions, buffers and crystallisation additives are removed by name, because a
    weight filter alone lets some of them through
  * Set A's own entries are dropped, so the extended set can serve as a test of
    the model trained on Set A without testing it on what it learned from

The output directory matches Set A's layout (pdb/ and ligands/), so the same
make_surfaces.py, find_cavities.py and compute_features.py run on it unchanged.

Usage:
  python build_set_b.py --out set_b --limit 300
  python build_set_b.py --out set_b --limit 300 --exclude-set-a set_a
"""
import argparse
import csv
import datetime
import json
import os
import sys
import time

import requests

SEARCH_URL = "https://search.rcsb.org/rcsbsearch/v2/query"
GRAPHQL_URL = "https://data.rcsb.org/graphql"
CHEMCOMP_URL = "https://data.rcsb.org/rest/v1/core/chemcomp/{}"
DOWNLOAD_URL = "https://files.rcsb.org/download/{}.pdb"

WATER = {"HOH", "WAT", "DOD", "H2O"}
ADDITIVES = {
    "GOL", "EDO", "PEG", "PG4", "PGE", "1PE", "P6G", "MPD", "SO4", "PO4", "ACT",
    "CL", "NA", "K", "MG", "CA", "ZN", "MN", "FE", "CU", "NI", "CO", "CD", "DMS",
    "TRS", "MES", "EPE", "BME", "IMD", "FMT", "IPA", "EOH", "MOH", "NO3", "SCN",
    "IOD", "BR", "NAG", "NDG", "MAN", "BMA", "GAL", "FUC", "CIT", "TAR", "MLI",
    "SIN", "ACY", "PE4", "12P", "15P", "P33", "BOG", "LDA", "HEZ", "BU3", "SAH",
    "SAM", "ADP", "ATP", "GDP", "GTP", "NAD", "NAP", "FAD", "FMN", "COA", "HEM",
}


def _criteria(max_res):
    """The three rules that the search service itself can apply."""
    return [
        {"type": "terminal", "service": "text",
         "parameters": {"attribute": "exptl.method",
                        "operator": "exact_match", "value": "X-RAY DIFFRACTION"}},
        {"type": "terminal", "service": "text",
         "parameters": {"attribute": "rcsb_entry_info.resolution_combined",
                        "operator": "less", "value": max_res}},
        {"type": "terminal", "service": "text",
         "parameters": {"attribute": "rcsb_binding_affinity.comp_id",
                        "operator": "exists"}},
    ]


def build_queries(max_res, limit):
    """Query forms to try, best first.

    Grouping by sequence identity is what enforces rule 1 (a diverse set), but
    the service only offers it for polymer entities, so that form is tried
    first and an ungrouped entry search is kept as a fallback.
    """
    q = {"type": "group", "logical_operator": "and", "nodes": _criteria(max_res)}
    grouped = {
        "query": q, "return_type": "polymer_entity",
        "request_options": {
            "group_by": {"aggregation_method": "sequence_identity",
                         "similarity_cutoff": 30},
            "group_by_return_type": "representatives",
            "paginate": {"start": 0, "rows": limit},
        },
    }
    plain = {"query": q, "return_type": "entry",
             "request_options": {"paginate": {"start": 0, "rows": limit}}}
    return [("one representative per 30% sequence-identity cluster", grouped),
            ("all matching entries, no sequence clustering", plain)]


def run_search(queries):
    """Try each query form; return (identifiers, description of the form used)."""
    last = None
    for label, q in queries:
        r = requests.post(SEARCH_URL, json=q, timeout=180)
        if r.status_code == 204:
            return [], label
        if r.ok:
            ids = [h["identifier"] for h in r.json().get("result_set", [])]
            # polymer entity identifiers look like 1ABC_1; keep the entry part.
            ids = sorted({i.split("_")[0].upper() for i in ids})
            print(f"  search succeeded: {label}", file=sys.stderr)
            return ids, label
        last = f"HTTP {r.status_code} for '{label}': {r.text[:400]}"
        print(f"  search form rejected ({label}): HTTP {r.status_code}",
              file=sys.stderr)
    sys.exit(f"every search form was rejected.\nLast response: {last}")


def fetch_affinities(ids, batch=150):
    gql = """query($ids: [String!]!) {
      entries(entry_ids: $ids) {
        rcsb_id
        struct { title }
        rcsb_binding_affinity { comp_id type value unit provenance_code }
      } }"""
    out = {}
    for i in range(0, len(ids), batch):
        chunk = ids[i:i + batch]
        r = requests.post(GRAPHQL_URL,
                          json={"query": gql, "variables": {"ids": chunk}}, timeout=180)
        r.raise_for_status()
        payload = r.json()
        if "errors" in payload:
            sys.exit(f"GraphQL error: {payload['errors']}")
        for e in payload["data"]["entries"] or []:
            out[e["rcsb_id"]] = {
                "title": (e.get("struct") or {}).get("title", ""),
                "affinity": e.get("rcsb_binding_affinity") or []}
        print(f"  affinities {min(i + batch, len(ids))}/{len(ids)}", file=sys.stderr)
        time.sleep(0.2)
    return out


def find_smiles(cc):
    desc = cc.get("rcsb_chem_comp_descriptor") or {}
    for key in ("smilesstereo", "smiles_stereo", "smiles"):
        if desc.get(key):
            return desc[key]
    for d in cc.get("pdbx_chem_comp_descriptor") or []:
        if str(d.get("type", "")).upper().startswith("SMILES") and d.get("descriptor"):
            return d["descriptor"]
    return None


def ligand_properties(comp_id, cache):
    """Molecular weight from the chemical component dictionary; rotatable bonds
    counted with RDKit from the ligand's SMILES string."""
    if comp_id in cache:
        return cache[comp_id]
    from rdkit import Chem
    from rdkit.Chem import rdMolDescriptors
    from rdkit import RDLogger
    RDLogger.DisableLog("rdApp.*")

    out = {"mw": None, "rot": None}
    try:
        r = requests.get(CHEMCOMP_URL.format(comp_id), timeout=60)
        if r.status_code == 200:
            cc = r.json()
            out["mw"] = (cc.get("chem_comp") or {}).get("formula_weight")
            smiles = find_smiles(cc)
            mol = Chem.MolFromSmiles(smiles) if smiles else None
            if mol is not None:
                out["rot"] = rdMolDescriptors.CalcNumRotatableBonds(mol)
    except Exception:
        pass
    cache[comp_id] = out
    time.sleep(0.03)
    return out


def is_hydrogen(line):
    el = line[76:78].strip().upper()
    return el in ("H", "D") if el else line[12:16].strip().upper().startswith(("H", "D"))


def extract_ligand(pdb_path, comp_id, out_path):
    """Write the chosen ligand's atoms to their own file, keeping the single
    copy with the most atoms when the structure contains several."""
    copies = {}
    with open(pdb_path) as f:
        for line in f:
            if line.startswith("ENDMDL"):
                break
            if not line.startswith("HETATM"):
                continue
            if line[17:20].strip() != comp_id:
                continue
            if line[16] not in (" ", "A"):
                continue
            copies.setdefault((line[21], line[22:27]), []).append(line)
    if not copies:
        return 0
    best = max(copies.values(), key=lambda ls: sum(not is_hydrogen(l) for l in ls))
    with open(out_path, "w") as f:
        f.writelines(best)
        f.write("END\n")
    return sum(not is_hydrogen(l) for l in best)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=300,
                    help="how many cluster representatives to request")
    ap.add_argument("--max-res", type=float, default=3.0)
    ap.add_argument("--mw-min", type=float, default=200.0)
    ap.add_argument("--mw-max", type=float, default=600.0)
    ap.add_argument("--rot-min", type=int, default=1)
    ap.add_argument("--rot-max", type=int, default=12)
    ap.add_argument("--exclude-set-a", default=None,
                    help="a Set A directory whose entries should be left out")
    args = ap.parse_args()

    pdb_dir = os.path.join(args.out, "pdb")
    lig_dir = os.path.join(args.out, "ligands")
    os.makedirs(pdb_dir, exist_ok=True)
    os.makedirs(lig_dir, exist_ok=True)

    counts = []
    queries = build_queries(args.max_res, args.limit)

    print("searching the PDB ...", file=sys.stderr)
    ids, used = run_search(queries)
    with open(os.path.join(args.out, "query.json"), "w") as f:
        json.dump({"run_date_utc": datetime.datetime.utcnow().isoformat(),
                   "search_form_used": used,
                   "queries_tried": [q for _, q in queries]}, f, indent=2)
    counts.append((f"search hits ({used}), X-ray, res < {args.max_res:.1f} A, "
                   "affinity data", len(ids)))

    excluded = set()
    if args.exclude_set_a:
        d = os.path.join(args.exclude_set_a, "pdb")
        if os.path.isdir(d):
            excluded = {f[:-4].lower() for f in os.listdir(d) if f.endswith(".pdb")}
    before = len(ids)
    ids = [i for i in ids if i.lower() not in excluded]
    counts.append(("after removing Set A entries", len(ids)))
    if before != len(ids):
        print(f"  removed {before - len(ids)} Set A entries", file=sys.stderr)

    info = fetch_affinities(ids)

    # One candidate ligand per entry: the one with affinity data (rule 4).
    pairs = {}
    for eid, rec in info.items():
        for a in rec["affinity"]:
            comp = a.get("comp_id")
            if not comp:
                continue
            p = pairs.setdefault((eid, comp), {"types": set(), "sources": set()})
            p["types"].add(a.get("type") or "")
            p["sources"].add(a.get("provenance_code") or "")
    counts.append(("(entry, ligand) pairs with affinity data", len(pairs)))

    pairs = {k: v for k, v in pairs.items()
             if k[1].upper() not in ADDITIVES and k[1].upper() not in WATER}
    counts.append(("after removing additives, ions and cofactors", len(pairs)))

    cache, kept, n_mw = {}, [], 0
    for n, ((eid, comp), meta) in enumerate(sorted(pairs.items()), start=1):
        pr = ligand_properties(comp, cache)
        mw_ok = pr["mw"] is not None and args.mw_min <= pr["mw"] <= args.mw_max
        rot_ok = pr["rot"] is not None and args.rot_min <= pr["rot"] <= args.rot_max
        n_mw += mw_ok
        if mw_ok and rot_ok:
            kept.append({"entry_id": eid, "comp_id": comp,
                         "mw": round(pr["mw"], 2), "rot_bonds": pr["rot"],
                         "title": info[eid]["title"],
                         "affinity_types": ";".join(sorted(meta["types"])),
                         "sources": ";".join(sorted(meta["sources"]))})
        if n % 100 == 0:
            print(f"  ligands checked {n}/{len(pairs)}", file=sys.stderr)
    counts.append((f"ligand MW {args.mw_min:g}-{args.mw_max:g}", n_mw))
    counts.append((f"and {args.rot_min}-{args.rot_max} rotatable bonds", len(kept)))

    # Keep one ligand per entry, the heaviest, so each structure contributes once.
    by_entry = {}
    for row in kept:
        cur = by_entry.get(row["entry_id"])
        if cur is None or row["mw"] > cur["mw"]:
            by_entry[row["entry_id"]] = row
    counts.append(("distinct entries", len(by_entry)))

    final = []
    for n, (eid, row) in enumerate(sorted(by_entry.items()), start=1):
        pid = eid.lower()
        path = os.path.join(pdb_dir, f"{pid}.pdb")
        if not (os.path.exists(path) and os.path.getsize(path) > 0):
            try:
                r = requests.get(DOWNLOAD_URL.format(eid.upper()), timeout=90)
                if r.status_code != 200:
                    continue
                with open(path, "w") as f:
                    f.write(r.text)
                time.sleep(0.1)
            except Exception as e:
                print(f"  {pid}: download failed ({e})", file=sys.stderr)
                continue
        n_heavy = extract_ligand(path, row["comp_id"],
                                 os.path.join(lig_dir, f"{pid}_ligand.pdb"))
        if n_heavy == 0:
            os.remove(path)          # ligand not present in the coordinates
            continue
        row["heavy_atoms"] = n_heavy
        final.append(row)
        if n % 25 == 0:
            print(f"  downloaded {n}/{len(by_entry)}", file=sys.stderr)
    counts.append(("downloaded with the ligand present", len(final)))

    with open(os.path.join(args.out, "set_b_summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["entry_id", "comp_id", "mw", "rot_bonds",
                                          "heavy_atoms", "affinity_types",
                                          "sources", "title"])
        w.writeheader()
        w.writerows(final)
    with open(os.path.join(args.out, "filter_counts.txt"), "w") as f:
        for label, n in counts:
            line = f"{n:>8}  {label}"
            f.write(line + "\n")
            print(line)
    print("\nwrote", args.out)


if __name__ == "__main__":
    main()
