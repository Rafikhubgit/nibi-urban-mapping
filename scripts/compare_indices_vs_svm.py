#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
compare_indices_vs_svm.py  --  Termux / Anaconda

Compare les indices NIBI, NDBI, MDBI, VrNIR-BI et VIBI (Landsat 9, 30 m) a la carte SVM Sentinel-2 DEJA produite
(svm_<site>_classes.tif, 4 classes). AUCUNE prediction SVM n'est refaite : on lit seulement la carte.
Meme protocole pour les 5 indices (celui de nibi_pipeline.py, dont les fonctions sont reutilisees) :
  - la polarite (bati = valeurs hautes ou basses) est lue une fois sur la reference (VIBI : basses) ;
  - seuil SUPERVISE par validation croisee en blocs spatiaux (folds x folds) : le seuil de chaque bloc est appris
    sur les autres blocs ; seuils d'Otsu et 2e Otsu donnes a titre indicatif ;
  - metriques sur le bati : OA, kappa, F1, PA (rappel), UA (precision) + AUC (independant du seuil).

--built-classes 1  : codes de la carte SVM comptes comme bati (1 = urbain ; defaut 1).
Sorties (dossier --outdir, defaut <base>/compare_out) :
  compare_indices_vs_svm.csv       un tableau resume (site x indice) + moyenne des 3 sites
  compare_indices_vs_svm_long.csv  toutes les methodes de seuil et variantes (all / filtered / pure)

Exemples :
  python compare_indices_vs_svm.py --base E:\\nibi --outdir D:\\figs_nibi\\compare --c 0.8
  python compare_indices_vs_svm.py --base /storage/emulated/0/nibi --window tunis=shapefile_utm
  python compare_indices_vs_svm.py --selftest
Fichier voisin necessaire : nibi_pipeline.py
"""
import argparse, os, sys
import numpy as np
import pandas as pd

import nibi_pipeline as P

HERE = os.path.dirname(os.path.abspath(__file__))


def make_binary_classes(classes_path, out_path, built_classes, sieve_px=0):
    """Carte de classes -> binaire (1 = classes bati, 0 = autre, 255 = hors donnees), a la resolution de la carte."""
    import rasterio
    with rasterio.open(classes_path) as src:
        a = src.read(1); prof = src.profile
    valid = a != 0
    b = np.isin(a, list(built_classes)).astype(np.uint8)
    if sieve_px and sieve_px > 1:
        from rasterio.features import sieve
        b = sieve(b, size=int(sieve_px), connectivity=4, mask=valid).astype(np.uint8)
    b[~valid] = 255
    prof.update(dtype="uint8", count=1, nodata=255, compress="lzw"); prof.pop("photometric", None)
    with rasterio.open(out_path, "w", **prof) as dst:
        dst.write(b, 1)
    return out_path


def pa_ua(y, p):
    y = np.asarray(y, bool); p = np.asarray(p, bool)
    tp = float((p & y).sum()); fn = float((~p & y).sum()); fp = float((p & ~y).sum())
    pa = tp / (tp + fn) if tp + fn else np.nan
    ua = tp / (tp + fp) if tp + fp else np.nan
    return pa, ua


def summarise(site, idx, ref, frac, folds, n_thr, map_filter):
    df, maps = P.evaluate_site(site, idx, ref, frac, folds, n_thr, map_filter)
    pure = np.isfinite(frac) & ((frac == 0) | (frac == 1))
    pau = {}                                   # PA / UA du seuil supervise, calcules sur les MEMES pixels que chaque variante
    for iname, m in maps.items():
        valid = np.isfinite(m["s2"]) & np.isfinite(ref)
        pm = m["preds"]["cv"][0]
        for var in P.VARIANTS:
            if var == "filtered":
                if not map_filter: continue
                p, mk = P.majority3(pm) & np.isfinite(m["s2"]), valid
            elif var == "pure":
                p, mk = pm, valid & pure
            else:
                p, mk = pm, valid
            pau[(iname, var)] = pa_ua(ref[mk] == 1, p[mk])
    return df, pau


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=HERE)
    ap.add_argument("--sites", nargs="*", default=["tunis", "phoenix", "moscow"])
    ap.add_argument("--window", nargs="*", default=[], metavar="SITE=MOT_CLE")
    ap.add_argument("--scene", nargs="*", default=[], metavar="SITE=AAAAMMJJ")
    ap.add_argument("--c", type=float, default=0.8)
    ap.add_argument("--scale", type=float, default=2.75e-05)
    ap.add_argument("--offset", type=float, default=-0.2)
    ap.add_argument("--folds", type=int, default=3)
    ap.add_argument("--n_thr", type=int, default=51)
    ap.add_argument("--built-classes", dest="built_classes", type=int, nargs="+", default=[1])
    ap.add_argument("--ref_sieve", type=int, default=0)
    ap.add_argument("--variant", choices=P.VARIANTS, default="all",
                    help="all = tous pixels (defaut) ; filtered = carte binaire filtree 3x3 ; pure = pixels 30 m homogenes")
    ap.add_argument("--no_map_filter", action="store_true")
    ap.add_argument("--outdir", default=None)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    out = a.outdir or os.path.join(a.base, "compare_out"); os.makedirs(out, exist_ok=True)
    kv = lambda L: {k.lower(): v for k, v in (x.split("=", 1) for x in L)}
    wc, sc = kv(a.window), kv(a.scene)

    data = {}
    if a.selftest:
        print("MODE SELFTEST : donnees synthetiques, chiffres sans valeur scientifique.")
        for nm, sd, ar in (("tunis", 1, False), ("phoenix", 2, True), ("moscow", 3, False)):
            r, ref, frac = P.synthetic(sd, ar); data[nm] = dict(r=r, ref=ref, frac=frac)
    else:
        for s in a.sites:
            f = P.find_landsat(a.base, s, wc.get(s.lower()), sc.get(s.lower()))
            cp = P.svm_classes_path(f["folder"], s)
            if cp is None:
                print(f"[ERREUR] {s} : svm_{s}_classes.tif introuvable (lancez d'abord svm_sentinel2_classify.py)"); continue
            bp = make_binary_classes(cp, os.path.join(out, f"{s}_ref_binary.tif"), a.built_classes, a.ref_sieve)
            r, tr, crs = P.read_site(f, a.scale, a.offset, a.c)
            ref, frac = P.ref_on_grid(bp, r["B4"].shape, tr, crs)
            print(f"{s} : scene {f['date']} ; fenetre {f['window']} ; bati (classes {a.built_classes}) = {100 * np.nanmean(ref):.1f} % de {int(np.isfinite(ref).sum())} px")
            data[s] = dict(r=r, ref=ref, frac=frac)
    if not data:
        sys.exit("Aucun site traite.")

    longs, rows = [], []
    for s, d in data.items():
        idx = P.compute_indices(d["r"], a.c)
        print(f"\n=== {s} ===")
        df, pau = summarise(s, idx, d["ref"], d["frac"], a.folds, a.n_thr, not a.no_map_filter)
        longs.append(df)
        sel = df[(df.method == "cv") & (df.variant == a.variant)]
        ot = df[(df.method == "otsu") & (df.variant == a.variant)].set_index("index")["kappa"]
        for _, r_ in sel.iterrows():
            pa, ua = pau.get((r_["index"], a.variant), (np.nan, np.nan))
            rows.append(dict(site=s, index=r_["index"], polarity=r_["polarity"], AUC=r_["auc"], threshold=r_["threshold"],
                             OA=r_["oa"], kappa=r_["kappa"], F1=r_["f1"], PA=pa, UA=ua,
                             kappa_otsu=ot.get(r_["index"], np.nan), n=r_["n"]))
    res = pd.DataFrame(rows)
    order = {k: i for i, k in enumerate(P.INDICES)}
    res = res.sort_values(["site", "index"], key=lambda c: c.map(order) if c.name == "index" else c).reset_index(drop=True)
    if res.site.nunique() > 1:
        m = res.groupby("index", as_index=False)[["AUC", "OA", "kappa", "F1", "PA", "UA", "kappa_otsu"]].mean()
        m.insert(0, "site", "MEAN"); m["polarity"] = ""; m["threshold"] = np.nan; m["n"] = res.groupby("index")["n"].sum().values
        m = m.sort_values("index", key=lambda c: c.map(order))
        res = pd.concat([res, m[res.columns]], ignore_index=True)
    res.to_csv(os.path.join(out, "compare_indices_vs_svm.csv"), index=False)
    L = pd.concat(longs, ignore_index=True)
    L.to_csv(os.path.join(out, "compare_indices_vs_svm_long.csv"), index=False)
    cv = L[L.method == "cv"].pivot_table(index=["site", "index"], columns="variant", values=["kappa", "f1", "oa"])
    cv.columns = [f"{m}_{v}" for m, v in cv.columns]
    cv = cv.reset_index(); cv["index"] = pd.Categorical(cv["index"], P.INDICES, ordered=True)
    cv = cv.sort_values(["site", "index"])
    cv.to_csv(os.path.join(out, "compare_variants_side_by_side.csv"), index=False)
    print("\n--- kappa / F1 par variante (seuil supervise) : all = tous les pixels ; pure = pixels 30 m homogenes ; filtered = filtre 3x3 ---")
    print(cv.round(3).to_string(index=False))
    pd.set_option("display.width", 200)
    print(f"\n--- indices vs carte SVM (seuil supervise en CV spatiale ; variante '{a.variant}'; polarity '-' = bati en valeurs basses) ---")
    print(res.round(3).to_string(index=False))
    print(f"\nSorties : {os.path.join(out, 'compare_indices_vs_svm.csv')} et ..._long.csv")


if __name__ == "__main__":
    main()
