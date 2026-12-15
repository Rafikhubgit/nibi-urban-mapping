#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
ablation_nibi.py -- ce que NIBI ajoute par rapport a ses composantes (Landsat 9, 30 m).

Variantes (toutes orientees par l'AUC sur la reference, seuil appris par validation croisee par blocs 3 x 3,
exactement comme dans le Tableau 2 de l'article) :
  SWIR2          rho_SWIR2 seul
  NDBI           (SWIR1 - NIR) / (SWIR1 + NIR)
  SAVI           SAVI seul (L = 0.5)
  SWIR2+NDBI     rho_SWIR2 + NDBI
  SWIR2-SAVI     numerateur de NIBI seul (variante en plus, pour isoler le role du denominateur)
  NIBI           (SWIR2 - SAVI) / (SWIR2 + NDBI + SAVI + c), c = 0.8

Sorties (dans --outdir) : ablation_results.csv (AUC, kappa, F1, OA, seuil, n par site et variante),
ablation_delta_auc.csv (AUC(NIBI) - AUC(variante), IC 95 % par bootstrap apparie), ablation_table.tex.
Le bootstrap porte sur un sous-echantillon de pixels (--nboot_px) : il ne tient pas compte de l'autocorrelation
spatiale, c'est donc une indication, pas un test formel.

Usage :
  python ablation_nibi.py --base E:\\nibi --window tunis=shapefile_utm --outdir ablation_out
  python ablation_nibi.py --selftest
"""
import os, sys, argparse
import numpy as np
import pandas as pd
import nibi_pipeline as P

EPS = 1e-8
ORDER = ["SWIR2", "NDBI", "SAVI", "SWIR2+NDBI", "SWIR2-SAVI", "NIBI"]


def variants(r, c, L=0.5):
    r4, r5, r6, r7 = r["B4"], r["B5"], r["B6"], r["B7"]
    with np.errstate(divide="ignore", invalid="ignore"):
        ndbi = (r6 - r5) / (r6 + r5 + EPS)
        savi = (r5 - r4) * (1 + L) / (r5 + r4 + L + EPS)
        out = {"SWIR2": r7, "NDBI": ndbi, "SAVI": savi, "SWIR2+NDBI": r7 + ndbi, "SWIR2-SAVI": r7 - savi,
               "NIBI": (r7 - savi) / (r7 + ndbi + savi + c + EPS)}
    return {k: np.where(np.isfinite(r["B4"]), np.clip(v, -5, 5), np.nan) for k, v in out.items()}


def delta_auc(maps, ref, nboot, npx, seed=1):
    valid = np.isfinite(ref)
    for m in maps.values(): valid &= np.isfinite(m["s2"])
    y = ref[valid].astype(int); rng = np.random.default_rng(seed)
    sel = rng.choice(y.size, min(npx, y.size), replace=False)
    y = y[sel]; S = {k: m["s2"][valid][sel] for k, m in maps.items()}
    rows = []
    for k in S:
        if k == "NIBI": continue
        d0 = P.auc_score(S["NIBI"], y, nmax=10**9) - P.auc_score(S[k], y, nmax=10**9)
        bs = []
        for _ in range(nboot):
            b = rng.integers(0, y.size, y.size)
            if np.unique(y[b]).size < 2: continue
            bs.append(P.auc_score(S["NIBI"][b], y[b], nmax=10**9) - P.auc_score(S[k][b], y[b], nmax=10**9))
        lo, hi = np.percentile(bs, [2.5, 97.5])
        rows.append(dict(variant=k, dAUC=d0, lo=lo, hi=hi, significant=bool(lo > 0 or hi < 0)))
    return pd.DataFrame(rows)


def make_tex(res, path):
    sites = [s for s in ("tunis", "phoenix", "moscow") if s in set(res.site)]
    piv = lambda col: res.pivot(index="index", columns="site", values=col).reindex(ORDER)
    A, K = piv("auc"), piv("kappa")
    L = ["\\begin{tabular}{l" + "cc" * len(sites) + "cc}", "\\hline",
         "Variant & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{s.capitalize()}}}" for s in sites) + " & \\multicolumn{2}{c}{Mean} \\\\",
         " & " + " & ".join("AUC & $\\kappa$" for _ in sites) + " & AUC & $\\kappa$ \\\\", "\\hline"]
    for v in ORDER:
        cells = []
        for s in sites:
            cells += [f"{A.loc[v, s]:.3f}", f"{K.loc[v, s]:.3f}"]
        cells += [f"{A.loc[v, sites].mean():.3f}", f"{K.loc[v, sites].mean():.3f}"]
        name = v.replace("SWIR2", "SWIR2").replace("-", "$-$")
        L.append((f"\\textbf{{{name}}}" if v == "NIBI" else name) + " & " + " & ".join(cells) + " \\\\")
    L += ["\\hline", "\\end{tabular}"]
    open(path, "w").write("\n".join(L) + "\n")


def main():
    ap = argparse.ArgumentParser(description="Ablation de NIBI : SWIR2, NDBI, SAVI, SWIR2+NDBI, numerateur, NIBI complet")
    ap.add_argument("--base", default=P.HERE)
    ap.add_argument("--sites", nargs="*", default=["tunis", "phoenix", "moscow"])
    ap.add_argument("--window", nargs="*", default=[], metavar="SITE=MOT_CLE_OU_CHEMIN")
    ap.add_argument("--scene", nargs="*", default=[], metavar="SITE=AAAAMMJJ")
    ap.add_argument("--c", type=float, default=0.8)
    ap.add_argument("--folds", type=int, default=3)
    ap.add_argument("--n_thr", type=int, default=51)
    ap.add_argument("--scale", type=float, default=2.75e-05)
    ap.add_argument("--offset", type=float, default=-0.2)
    ap.add_argument("--nboot", type=int, default=1000)
    ap.add_argument("--nboot_px", type=int, default=20000, help="pixels du sous-echantillon du bootstrap")
    ap.add_argument("--outdir", default=None)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    out = a.outdir or os.path.join(a.base, "ablation_out"); os.makedirs(out, exist_ok=True)
    kv = lambda L: {k.lower(): v for k, v in (x.split("=", 1) for x in L)}
    wc, sc = kv(a.window), kv(a.scene)
    data = {}
    if a.selftest:
        print("MODE SELFTEST : donnees synthetiques.")
        for nm, sd, ar in (("tunis", 1, False), ("phoenix", 2, True), ("moscow", 3, False)):
            r, ref, frac = P.synthetic(sd, ar); data[nm] = (r, ref, frac)
    else:
        for s in a.sites:
            print(f"[{s}] fichiers Landsat ...", flush=True)
            f = P.find_landsat(a.base, s, wc.get(s.lower()), sc.get(s.lower()))
            cp = P.svm_classes_path(f["folder"], s)
            if cp is None: print(f"[ERREUR] svm_{s}_classes.tif introuvable"); continue
            bp = P.make_binary10(cp, os.path.join(out, f"{s}_ref_binary_10m.tif"))
            r, tr, crs = P.read_site(f, a.scale, a.offset, a.c)
            ref, frac = P.ref_on_grid(bp, r["B4"].shape, tr, crs)
            data[s] = (r, ref, frac); print(f"{s} : scene {f['date']} ; fenetre {f['window']}")
    res, dl = [], []
    for s, (r, ref, frac) in data.items():
        ref = np.where(np.isfinite(r["B4"]), ref, np.nan)
        print(f"[{s}] {int(np.isfinite(ref).sum())} pixels de reference ; calcul des 6 variantes ...", flush=True)
        df, maps = P.evaluate_site(s, variants(r, a.c), ref, frac, a.folds, a.n_thr, map_filter=False)
        df = df[(df.method == "cv") & (df.variant == "all")]
        res.append(df)
        d = delta_auc(maps, ref, a.nboot, a.nboot_px); d.insert(0, "site", s); dl.append(d)
    res = pd.concat(res); dl = pd.concat(dl)
    res.to_csv(os.path.join(out, "ablation_results.csv"), index=False)
    dl.to_csv(os.path.join(out, "ablation_delta_auc.csv"), index=False)
    make_tex(res, os.path.join(out, "ablation_table.tex"))
    show = res.pivot(index="index", columns="site", values="kappa").reindex(ORDER); show["moyenne"] = show.mean(axis=1)
    print("\nkappa (validation croisee par blocs) :\n", show.round(3).to_string())
    show = res.pivot(index="index", columns="site", values="auc").reindex(ORDER); show["moyenne"] = show.mean(axis=1)
    print("\nAUC :\n", show.round(3).to_string())
    print("\nAUC(NIBI) - AUC(variante) :\n", dl.round(3).to_string(index=False))
    print(f"\n[ok] ablation_results.csv, ablation_delta_auc.csv, ablation_table.tex -> {out}")


if __name__ == "__main__":
    main()