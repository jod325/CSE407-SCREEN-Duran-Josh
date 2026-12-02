#!/usr/bin/env python3
"""
build_set_a.py  --  Build Set A: the 99 Perola et al. (2004) complexes used by
Nayal & Honig (2006).

For every PDB code in set_a_perola_table1.csv (Perola Table I; 1ly7 skipped):
  1. download the structure from the PDB (skipped if already downloaded)
  2. record its title, so replaced entries (like 1ly7) can be spotted
  3. list every HETATM group except water
  4. pick the drug: the HETATM group whose heavy-atom count is closest to the
     count Perola reports (Table I, column HA)
  5. save that ligand's atoms to ligands/<id>_ligand.pdb for labeling later

Outputs (in --out):
  pdb/<id>.pdb               downloaded structures
  ligands/<id>_ligand.pdb    the chosen drug's atoms
  set_a_summary.csv          one row per entry, with a status column:
                               match  heavy atoms equal Perola's count
                               near   within --tolerance atoms (check by eye)
                               check  no HETATM group close; inspect manually
                               missing download failed
Usage:
  python build_set_a.py --table set_a_perola_table1.csv --out set_a
"""
import argparse
import csv
import os
import sys
import time
import urllib.error
import urllib.request

DOWNLOAD_URL = "https://files.rcsb.org/download/{}.pdb"
WATER = {"HOH", "WAT", "DOD", "H2O"}
SKIP_BY_DEFAULT = {"1ly7"}   # Nayal & Honig: this code now points to an unrelated structure


def download(pdb_id, path):
    if os.path.exists(path) and os.path.getsize(path) > 0:
        return True
    try:
        urllib.request.urlretrieve(DOWNLOAD_URL.format(pdb_id.upper()), path)
        time.sleep(0.2)
        return True
    except urllib.error.URLError as e:
        print(f"  {pdb_id}: download failed ({e})", file=sys.stderr)
        return False


def is_hydrogen(line):
    element = line[76:78].strip().upper()
    if element:
        return element in ("H", "D")
    return line[12:16].strip().upper().startswith(("H", "D"))   # old files lack the element column


def parse(path):
    """Returns (title, {het_key: [lines]}) using only the first MODEL."""
    title_parts, groups = [], {}
    with open(path) as f:
        for line in f:
            rec = line[:6]
            if rec.startswith("TITLE"):
                title_parts.append(line[10:80].strip())
            elif rec.startswith("ENDMDL"):
                break
            elif rec == "HETATM":
                resname = line[17:20].strip()
                if resname in WATER:
                    continue
                altloc = line[16]
                if altloc not in (" ", "A"):        # keep one alternate location
                    continue
                key = (resname, line[21], line[22:26].strip(), line[26].strip())
                groups.setdefault(key, []).append(line)
    return " ".join(title_parts), groups


def heavy_atoms(lines):
    return len({l[12:16] for l in lines if not is_hydrogen(l)})


def best_pair(counts, target):
    """Best pair of HETATM groups in the same chain with consecutive residue
    numbers, judged by how close their combined heavy-atom count is to target."""
    best = None
    for a in counts:
        for b in counts:
            if a[1] != b[1]:
                continue
            try:
                if int(b[2]) - int(a[2]) != 1:
                    continue
            except ValueError:
                continue
            total = counts[a] + counts[b]
            if best is None or abs(total - target) < abs(best[1] - target):
                best = ((a, b), total)
    return best


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--table", required=True, help="set_a_perola_table1.csv")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tolerance", type=int, default=2,
                    help="max heavy-atom difference still reported as 'near'")
    ap.add_argument("--include-1ly7", action="store_true")
    args = ap.parse_args()

    pdb_dir = os.path.join(args.out, "pdb")
    lig_dir = os.path.join(args.out, "ligands")
    os.makedirs(pdb_dir, exist_ok=True)
    os.makedirs(lig_dir, exist_ok=True)

    with open(args.table) as f:
        table = list(csv.DictReader(f))
    if not args.include_1ly7:
        table = [r for r in table if r["pdb_id"].lower() not in SKIP_BY_DEFAULT]
    print(f"{len(table)} entries", file=sys.stderr)

    rows = []
    for r in table:
        pid = r["pdb_id"].lower()
        target = int(r["heavy_atoms"])
        path = os.path.join(pdb_dir, f"{pid}.pdb")
        row = {"pdb_id": pid, "perola_heavy_atoms": target, "title": "",
               "ligand": "", "chain": "", "resseq": "", "ligand_heavy_atoms": "",
               "diff": "", "n_copies": "", "all_het_groups": "", "status": "missing"}
        if not download(pid, path):
            rows.append(row)
            continue
        title, groups = parse(path)
        row["title"] = title
        counts = {k: heavy_atoms(v) for k, v in groups.items()}
        row["all_het_groups"] = ";".join(sorted({f"{k[0]}({counts[k]})" for k in counts}))
        if not counts:
            row["status"] = "check"
            rows.append(row)
            continue
        best = min(counts, key=lambda k: (abs(counts[k] - target), k[1], k[2]))
        chosen, n_heavy = [best], counts[best]

        # Some ligands (e.g. dipeptides) are stored as two consecutive residues.
        # If no single group is close, try neighbouring pairs in the same chain.
        if abs(n_heavy - target) > args.tolerance:
            pair = best_pair(counts, target)
            if pair and abs(pair[1] - target) < abs(n_heavy - target):
                chosen, n_heavy = list(pair[0]), pair[1]

        diff = n_heavy - target
        status = ("match" if diff == 0 else
                  "near" if abs(diff) <= args.tolerance else "check")
        name = "+".join(k[0] for k in chosen)
        row.update({"ligand": name, "chain": best[1] if len(chosen) == 1 else chosen[0][1],
                    "resseq": "-".join(k[2] for k in chosen),
                    "ligand_heavy_atoms": n_heavy, "diff": diff,
                    "n_copies": sum(1 for k in counts if k[0] == chosen[0][0]),
                    "status": status + ("-pair" if len(chosen) > 1 else "")})
        with open(os.path.join(lig_dir, f"{pid}_ligand.pdb"), "w") as out:
            for k in chosen:
                out.writelines(groups[k])
            out.write("END\n")
        rows.append(row)
        print(f"  {pid}: {row['status']:5s} {name} chain {chosen[0][1]} "
              f"({n_heavy} vs {target} heavy atoms)", file=sys.stderr)

    out_csv = os.path.join(args.out, "set_a_summary.csv")
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    tally = {}
    for row in rows:
        tally[row["status"]] = tally.get(row["status"], 0) + 1
    print("status counts:", tally)
    print("wrote", out_csv)


if __name__ == "__main__":
    main()
