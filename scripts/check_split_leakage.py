#!/usr/bin/env python
"""check_split_leakage.py — verify that no patient appears in more than one split of a manifest.

  python scripts/check_split_leakage.py manifests/stage2_erect.csv [--patient_col patient_id]
Exit status 1 if any patient is shared between splits.
"""
import argparse
import sys
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("manifest")
ap.add_argument("--patient_col", default="patient_id")
ap.add_argument("--split_col", default="split")
a = ap.parse_args()
df = pd.read_csv(a.manifest)
groups = {s: set(g[a.patient_col].astype(str)) for s, g in df.groupby(a.split_col)}
bad = 0
names = sorted(groups)
for i, x in enumerate(names):
    print(f"{x}: {len(df[df[a.split_col] == x])} images, {len(groups[x])} patients")
    for y in names[i + 1:]:
        n = len(groups[x] & groups[y])
        bad += n
        print(f"  shared patients {x}/{y}: {n}")
sys.exit(1 if bad else 0)
