#!/usr/bin/env python
"""ZIP des DONNEES pour le depot Zenodo (ROI, points Google Earth, resultats, cartes SVM).

Usage :
  python make_zenodo_data_zips.py --base E:\\nibi --results compare_utm_new ge_out --out zenodo_zips
Cree : 6_roi_shapefiles.zip, 7_ge_points.zip, 8_results_csv.zip, 9_svm_maps.zip
Seuls les dossiers donnes dans --results sont pris pour les resultats : les anciens dossiers
(compare_out, compare_pure*, compare_utm, figs1) ne sont donc jamais inclus par erreur.
Affiche taille et liste de chaque ZIP ; rien n'est modifie dans --base.
"""
import argparse, os, glob, zipfile

ap = argparse.ArgumentParser()
ap.add_argument("--base", required=True)
ap.add_argument("--results", nargs="+", default=["compare_utm_new"])
ap.add_argument("--sites", nargs="+", default=["tunis", "phoenix", "moscow"])
ap.add_argument("--out", default="zenodo_zips")
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)

def find(pats, roots):
    out = []
    for r in roots:
        for p in pats:
            out += glob.glob(os.path.join(r, "**", p), recursive=True)
    return sorted(set(f for f in out if os.path.isfile(f)))

site_dirs = [os.path.join(a.base, s) for s in a.sites]
res_dirs = [os.path.join(a.base, d) for d in a.results]
SETS = {
 "6_roi_shapefiles.zip": find(["*.shp", "*.shx", "*.dbf", "*.prj", "*.cpg"], site_dirs),
 "7_ge_points.zip": find(["*ge*point*.csv", "validation_ge*.csv", "*key*.csv"], [a.base] + site_dirs),
 "8_results_csv.zip": find(["*.csv"], res_dirs),
 "9_svm_maps.zip": find(["svm_*_classes.tif"], site_dirs),
}
for z, files in SETS.items():
    if not files: print(z, ": RIEN TROUVE, non cree"); continue
    p = os.path.join(a.out, z)
    with zipfile.ZipFile(p, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in files: zf.write(f, os.path.relpath(f, a.base))
    print(f"{z} : {len(files)} fichiers, {os.path.getsize(p)/1e6:.1f} Mo")
    for f in files: print("   ", os.path.relpath(f, a.base))
