#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
plot_binary_maps.py  --  cartes binaires bati / non-bati des 5 indices (materiel supplementaire)

Pour chaque site : la carte de reference (SVM Sentinel-2, binaire, ramenee a 30 m) puis les cartes binaires de NIBI, MDBI,
NDBI, VrNIR-BI et VIBI. Le seuil et la polarite de chaque indice sont LUS dans compare_indices_vs_svm.csv (ceux appris
par validation croisee spatiale) : aucun seuil n'est recalcule ici.
Deux modes (--mode) :
  agreement (defaut) : accord avec la reference. Bati detecte = rouge fonce ; fausse alarme = orange ;
                       bati manque = bleu ; non-bati correct = blanc ; hors donnees = gris clair
  binary             : carte binaire simple, bati en noir sur blanc
Sorties dans --outdir : Figure_S_binary_<site>.png/.pdf (un fichier par site) et binary_maps_counts.csv (pixels par type).

Exemples :
  python plot_binary_maps.py --base E:\\nibi --cmp E:\\nibi\\compare_utm\\compare_indices_vs_svm.csv --window tunis=shapefile_utm --outdir E:\\nibi\\figS
  python plot_binary_maps.py --selftest
Fichiers voisins necessaires : nibi_pipeline.py (et le CSV de compare_indices_vs_svm.py).
"""
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")   # evite OMP Error #15 (libiomp5md.dll) sous Anaconda/Windows
import faulthandler; faulthandler.enable()               # affiche l'endroit d'un plantage silencieux
import argparse, sys
import numpy as np
import pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
import nibi_pipeline as P

HERE = os.path.dirname(os.path.abspath(__file__))
NAMES = {"tunis": "Tunis", "phoenix": "Phoenix", "moscow": "Moscow"}


def binary_map(v, thr, pol):
    """1 = bati, 0 = non-bati, NaN = indice non defini."""
    out = np.full(v.shape, np.nan, np.float32)
    ok = np.isfinite(v)
    out[ok] = (v[ok] >= thr) if pol == "+" else (v[ok] <= thr)
    return out


def codes(pred, ref):
    """0 = hors donnees, 1 = non-bati correct, 2 = bati detecte, 3 = fausse alarme, 4 = bati manque."""
    c = np.zeros(pred.shape, np.uint8)
    ok = np.isfinite(pred) & np.isfinite(ref)
    p, y = pred[ok] == 1, ref[ok] == 1
    cc = np.where(p & y, 2, np.where(p & ~y, 3, np.where(~p & y, 4, 1)))
    c[ok] = cc
    return c


def crop(valid, pad=2):
    ys, xs = np.where(valid)
    return slice(max(ys.min() - pad, 0), ys.max() + pad + 1), slice(max(xs.min() - pad, 0), xs.max() + pad + 1)


def plot_site(site, idx, ref, cmp, mode, out, dpi, over=None):
    over = over or {}
    rows = cmp[cmp.site == site].set_index("index") if (cmp is not None and len(cmp)) else None
    valid_any = np.isfinite(ref)
    sl = crop(valid_any)
    panels, counts = [], []
    for name in P.INDICES:
        if (site, name) in over:
            thr, pol = over[(site, name)]
            if pol is None:
                pol = rows.loc[name, "polarity"] if (rows is not None and name in rows.index) else ("-" if name == "VIBI" else "+")
        else:
            thr, pol = float(rows.loc[name, "threshold"]), rows.loc[name, "polarity"]
        pred = binary_map(idx[name], thr, pol)
        panels.append((name, thr, pol, pred))
    fig, axs = plt.subplots(2, 3, figsize=(10.5, 7.4))
    axs = axs.ravel()
    grey = (0.88, 0.88, 0.88)
    # panneau 0 : reference
    refc = np.where(np.isfinite(ref), ref, np.nan)
    cm_ref = ListedColormap(["white", "black"]); cm_ref.set_bad(grey)
    axs[0].imshow(np.ma.masked_invalid(refc[sl]), cmap=cm_ref, vmin=0, vmax=1, interpolation="nearest")
    axs[0].set_title(f"Reference (SVM Sentinel-2)\nbuilt-up = {100*np.nanmean(ref):.1f} %", fontsize=9)
    cols = ListedColormap([grey, "white", "#B2182B", "#F39C12", "#2166AC"])
    for ax, (name, thr, pol, pred) in zip(axs[1:], panels):
        if mode == "binary":
            cm = ListedColormap(["white", "black"]); cm.set_bad(grey)
            ax.imshow(np.ma.masked_invalid(np.where(np.isfinite(ref), pred, np.nan)[sl]), cmap=cm, vmin=0, vmax=1, interpolation="nearest")
            ttl = f"{name}  ({'>=' if pol == '+' else '<='} {thr:.3f})"
        else:
            c = codes(pred, ref)
            ax.imshow(c[sl], cmap=cols, vmin=0, vmax=4, interpolation="nearest")
            n = {k: int((c == k).sum()) for k in (1, 2, 3, 4)}
            tp, fp, fn = n[2], n[3], n[4]
            k_ = P.kappa_oa_f1(ref[np.isfinite(ref) & np.isfinite(pred)] == 1, pred[np.isfinite(ref) & np.isfinite(pred)] == 1)
            ttl = f"{name}  ({'>=' if pol == '+' else '<='} {thr:.3f})\nkappa = {k_[1]:.2f}, F1 = {k_[2]:.2f}"
            counts.append(dict(site=site, index=name, threshold=thr, polarity=pol, TN=n[1], TP=tp, FP=fp, FN=fn))
        ax.set_title(ttl, fontsize=9)
    for ax in axs:
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values(): s.set_linewidth(0.8)
    if mode == "agreement":
        h = [Patch(fc="#B2182B", label="built-up detected"), Patch(fc="#F39C12", label="false alarm"),
             Patch(fc="#2166AC", label="built-up missed"), Patch(fc="white", ec="k", label="non-built-up correct"),
             Patch(fc=grey, label="no data")]
        fig.legend(handles=h, loc="lower center", ncol=5, fontsize=8.5, frameon=False)
    else:
        h = [Patch(fc="black", label="built-up"), Patch(fc="white", ec="k", label="non-built-up"), Patch(fc=grey, label="no data")]
        fig.legend(handles=h, loc="lower center", ncol=3, fontsize=8.5, frameon=False)
    fig.suptitle(f"{NAMES.get(site, site)}: binary built-up maps (Landsat 9, 30 m)", fontsize=11, y=0.98)
    fig.subplots_adjust(left=0.02, right=0.98, top=0.88, bottom=0.08, hspace=0.30, wspace=0.06)
    os.makedirs(out, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out, f"Figure_S_binary_{site}.{ext}"), dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return counts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=HERE)
    ap.add_argument("--cmp", help="compare_indices_vs_svm.csv (seuils et polarites)")
    ap.add_argument("--sites", nargs="*", default=["tunis", "phoenix", "moscow"])
    ap.add_argument("--window", nargs="*", default=[], metavar="SITE=MOT_CLE")
    ap.add_argument("--scene", nargs="*", default=[], metavar="SITE=AAAAMMJJ")
    ap.add_argument("--c", type=float, default=0.8)
    ap.add_argument("--thr", nargs="*", default=[], metavar="SITE=SEUIL | SITE:INDICE=SEUIL[:le]",
                    help="force des seuils (prioritaires sur le CSV). tunis=0.132 vaut tunis:NIBI=0.132 ; :le = bati cote bas")
    ap.add_argument("--scale", type=float, default=2.75e-05)
    ap.add_argument("--offset", type=float, default=-0.2)
    ap.add_argument("--built-classes", dest="built_classes", type=int, nargs="+", default=[1])
    ap.add_argument("--mode", choices=["agreement", "binary"], default="agreement")
    ap.add_argument("--dpi", type=int, default=300)
    ap.add_argument("--outdir", default=None)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    out = a.outdir or os.path.join(a.base, "figS"); os.makedirs(out, exist_ok=True)
    kv = lambda L: {k.lower(): v for k, v in (x.split("=", 1) for x in L)}
    wc, sc = kv(a.window), kv(a.scene)
    over = {}
    for t in a.thr:
        k, v = t.split("=", 1); pol = None
        if v.endswith(":le"): v, pol = v[:-3], "-"
        elif v.endswith(":ge"): v, pol = v[:-3], "+"
        site, _, ind = k.partition(":")
        ind = {x.lower(): x for x in P.INDICES}.get(ind.lower(), "NIBI") if ind else "NIBI"
        over[(site.lower(), ind)] = (float(v), pol)
    if over: print("Seuils forces :", {f"{a_}:{b_}": c_[0] for (a_, b_), c_ in over.items()})
    data = {}
    if a.selftest:
        print("MODE SELFTEST : donnees synthetiques, seuils fictifs.")
        rows = []
        for nm, sd, ar in (("tunis", 1, False), ("phoenix", 2, True), ("moscow", 3, False)):
            r, ref, frac = P.synthetic(sd, ar); data[nm] = dict(r=r, ref=ref)
            for i_, (k, t_) in enumerate(zip(P.INDICES, (0.0, -0.02, -0.6, -0.2, 1.0))):
                rows.append(dict(site=nm, index=k, polarity="-" if k == "VIBI" else "+", threshold=t_))
        cmp = pd.DataFrame(rows)
    else:
        if a.cmp:
            cmp = pd.read_csv(a.cmp); cmp = cmp[cmp.site.str.lower() != "mean"]
            cmp["site"] = cmp.site.str.lower()
        else:
            cmp = None
            need = {(s_, n_) for s_ in a.sites for n_ in P.INDICES}
            if not need <= set(over):
                sys.exit("Donnez --cmp compare_indices_vs_svm.csv, ou --thr pour les 5 indices de chaque site (ou --selftest).")
        import rasterio
        for s in a.sites:
            print(f"[{s}] recherche des fichiers Landsat ...", flush=True)
            f = P.find_landsat(a.base, s, wc.get(s.lower()), sc.get(s.lower()))
            cp = P.svm_classes_path(f["folder"], s)
            if cp is None:
                print(f"[ERREUR] {s} : svm_{s}_classes.tif introuvable"); continue
            from compare_indices_vs_svm import make_binary_classes
            print(f"[{s}] carte binaire de reference ...", flush=True)
            bp = make_binary_classes(cp, os.path.join(out, f"{s}_ref_binary.tif"), a.built_classes, 0)
            print(f"[{s}] lecture des bandes (fenetre {f['window']}) ...", flush=True)
            r, tr, crs = P.read_site(f, a.scale, a.offset, a.c)
            print(f"[{s}] mise de la reference sur la grille 30 m ...", flush=True)
            ref, frac = P.ref_on_grid(bp, r["B4"].shape, tr, crs)
            print(f"{s} : scene {f['date']} ; fenetre {f['window']}")
            data[s] = dict(r=r, ref=ref)
    allc = []
    for s, d in data.items():
        # la reference n'est montree que la ou Landsat est valide (dans la fenetre choisie) :
        # sinon le cadre est celui du rectangle englobant, pas de la fenetre.
        d["ref"] = np.where(np.isfinite(d["r"]["B4"]), d["ref"], np.nan)
        print(f"{s} : {int(np.isfinite(d['ref']).sum())} px de reference dans la fenetre")
        idx = P.compute_indices(d["r"], a.c)
        print(f"[{s}] trace de la figure ...", flush=True)
        allc += plot_site(s, idx, d["ref"], cmp, a.mode, out, a.dpi, over)
        print(f"[ok] {s} -> Figure_S_binary_{s}.png/.pdf")
    if allc:
        pd.DataFrame(allc).to_csv(os.path.join(out, "binary_maps_counts.csv"), index=False)
        print("Comptes de pixels : binary_maps_counts.csv")


if __name__ == "__main__":
    main()