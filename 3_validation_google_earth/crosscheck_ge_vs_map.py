#!/usr/bin/env python3
"""Croise les etiquettes Google Earth (CSV aveugle rempli) avec la classe de la carte (CSV KEY).
Ne lit que deux CSV (pas de raster). Classes de la carte : 1 built, 2 barren, 3 vegetation, 4 water.
Usage : python crosscheck_ge_vs_map.py --blind tunis_points_blind.csv --key tunis_points_KEY.csv [--first 100] [--outdir .]"""
import argparse, os
import numpy as np, pandas as pd

NAMES = {1: "built", 2: "barren", 3: "vegetation", 4: "water"}
ALI = {"built": "built", "bati": "built", "barren": "barren", "veget": "vegetation", "vegeta": "vegetation",
       "vegetation": "vegetation", "water": "water", "eau": "water"}
def norm(x):
    return ALI.get(x.strip().lower()) if isinstance(x, str) and x.strip() else None

def kappa(cm):
    n = cm.values.sum(); po = np.trace(cm.values) / n
    pe = (cm.sum(0).values * cm.sum(1).values).sum() / n ** 2
    return po, (po - pe) / (1 - pe)

ap = argparse.ArgumentParser()
ap.add_argument("--blind", required=True); ap.add_argument("--key", required=True)
ap.add_argument("--first", type=int, default=None); ap.add_argument("--outdir", default=".")
a = ap.parse_args()
B = pd.read_csv(a.blind, encoding="utf-8-sig"); K = pd.read_csv(a.key)
if a.first: B = B.head(a.first)
B["ge"] = B["label"].map(norm)
m = B.merge(K[["id", "map_class"]], on="id", how="left")
m["map"] = m["map_class"].map(NAMES)
skip = m[m["ge"].isna() | m["map"].isna()]
m = m.dropna(subset=["ge", "map"])
print(f"{len(m)} points compares ; exclus : {skip['id'].tolist()}")
order = ["built", "barren", "vegetation", "water"]
cm = pd.crosstab(m["ge"], m["map"]).reindex(index=order, columns=order, fill_value=0)
print("\nLignes = Google Earth (verite), colonnes = carte SVM\n", cm.to_string())
po, k = kappa(cm); print(f"\nQuatre classes : OA = {po:.3f} | kappa = {k:.3f}")
print("Precision producteur (GE -> bien classe par la carte) :", {c: round(cm.loc[c, c] / cm.loc[c].sum(), 3) for c in order if cm.loc[c].sum()})
print("Precision utilisateur (carte -> confirme par GE)       :", {c: round(cm.loc[c, c] / cm[c].sum(), 3) for c in order if cm[c].sum()})
b = pd.DataFrame({"ge": (m["ge"] == "built").astype(int), "map": (m["map"] == "built").astype(int)})
cb = pd.crosstab(b["ge"], b["map"]).reindex(index=[1, 0], columns=[1, 0], fill_value=0)
po, k = kappa(cb)
tp, fn, fp, tn = cb.values.ravel()
print(f"\nBati vs non-bati : OA = {po:.3f} | kappa = {k:.3f} | F1 bati = {2*tp/(2*tp+fp+fn):.3f}")
os.makedirs(a.outdir, exist_ok=True)
cm.to_csv(os.path.join(a.outdir, "crosscheck_4classes.csv"))
bad = m[m["ge"] != m["map"]][["id", "ge", "map", "notes"]]
bad.to_csv(os.path.join(a.outdir, "crosscheck_desaccords.csv"), index=False)
print(f"\n{len(bad)} desaccords listes dans crosscheck_desaccords.csv (a reexaminer sur Google Earth).")
