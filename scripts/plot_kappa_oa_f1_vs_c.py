#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Figure multi-sites : kappa + OA à gauche, F1 à droite.

Lit, pour Tunis, Phoenix et Moscow, les fichiers produits par
optimize_c_supervised.py. Colonnes attendues :
  c, kappa_cv, oa_cv et f1_cv (ou f1).

Dans chaque panneau, les trois courbes de sites sont conservées et une
courbe épaisse représente la moyenne non pondérée des trois villes.
"""
import argparse
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

SITES = [
    ("Tunis", "tunis_c_spatial_cv.csv", "#0072B2", (0, (1.2, 1.6))),
    ("Phoenix", "phoenix_c_spatial_cv.csv", "#CC79A7", (0, (5, 2.5))),
    ("Moscow", "moscow_c_spatial_cv.csv", "#009E73", (0, (6, 2, 1.2, 2))),
]
C_COLOR = "#2E9E5B"                      # trait vertical du c retenu
BAND = dict(color="#9EC5F0", alpha=0.28, lw=0)   # plateau (1 % du max de la moyenne)
# couleurs claires et vives ; une teinte par metrique, trois nuances pour les trois villes
K_COLORS = {"Tunis": "#5AA9F0", "Phoenix": "#2F86E0", "Moscow": "#1F5FBF"}
OA_COLORS = {"Tunis": "#F58D80", "Phoenix": "#EE5A4B", "Moscow": "#C93A2C"}
F1_COLORS = {"Tunis": "#5CC9A7", "Phoenix": "#F0A93B", "Moscow": "#8E7CD6"}
K_MEAN, OA_MEAN, F1_MEAN = "#0B4FA8", "#D9291C", "#1B2A41"


def find_f1_column(df):
    for col in ("f1_cv", "f1", "F1", "F1_cv"):
        if col in df.columns:
            return col
    raise ValueError(f"Colonne F1 introuvable. Colonnes disponibles : {list(df.columns)}")


def mean_series(D, column):
    common = set.intersection(*(set(df.index) for df in D.values()))
    if not common:
        raise ValueError(f"Aucune valeur c commune pour la colonne {column}")
    idx = sorted(common)
    return pd.Series({c: np.mean([D[name].loc[c, column] for name in D]) for c in idx})


def style_axis(ax):
    ax.set_xlim(0, 2)
    ax.set_xlabel("c parameter")
    ax.set_facecolor("#FAFBFD"); ax.grid(True, color="#E3E7EE", linewidth=0.7)
    for spine in ax.spines.values():
        spine.set_visible(True); spine.set_linewidth(0.9); spine.set_color("#8892A0")


def add_band(ax, g, tol):
    band = g[g >= (1 - tol) * g.max()].index
    if len(band):
        ax.axvspan(float(band.min()), float(band.max()), **BAND, zorder=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=".")
    ap.add_argument("--c", type=float, default=0.8)
    ap.add_argument("--tol", type=float, default=0.01)
    ap.add_argument("--out_dir", default=None)
    ap.add_argument("--width_in", type=float, default=8.8)
    ap.add_argument("--fill", action="store_true",
                    help="interpole lineairement les c ou une valeur est NaN (a signaler dans la legende de la figure) ; "
                         "par defaut les NaN restent des trous visibles")
    args = ap.parse_args()
    out_dir = args.out_dir or args.dir
    os.makedirs(out_dir, exist_ok=True)

    D = {}
    f1_columns = {}
    for name, filename, _, _ in SITES:
        path = os.path.join(args.dir, filename)
        if not os.path.exists(path):
            alt = os.path.join(os.path.dirname(os.path.abspath(__file__)), filename)
            if os.path.exists(alt): path = alt
            else: raise SystemExit(f"Fichier introuvable : {os.path.abspath(path)}\n"
                                   f"Donnez le dossier qui contient les trois *_c_spatial_cv.csv : --dir <dossier>")
        df = pd.read_csv(path).set_index("c").sort_index()
        f1_columns[name] = find_f1_column(df)
        for col in ("kappa_cv", "oa_cv"):
            if col not in df.columns:
                raise ValueError(f"{filename}: colonne absente {col}")
        for col in ("kappa_cv", "oa_cv", find_f1_column(df)):
            bad = df.index[df[col].isna()]
            if len(bad):
                print(f"[ATTENTION] {name} : {col} est NaN pour {len(bad)} valeurs de c ({bad.min():g} a {bad.max():g}) "
                      f"-> trou dans la courbe et dans la moyenne. Verifier le CSV et la relance de l'optimisation.")
                if args.fill:
                    df[col] = df[col].interpolate(method="index", limit_area="inside")
        D[name] = df

    # Harmoniser le nom F1 pour les trois fichiers.
    for name, df in D.items():
        df["f1_cv"] = df[f1_columns[name]]
    G = {metric: mean_series(D, metric) for metric in ("kappa_cv", "oa_cv", "f1_cv")}

    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8.5,
        "axes.linewidth": 1.0, "xtick.direction": "out", "ytick.direction": "out",
        "xtick.major.width": 0.9, "ytick.major.width": 0.9,
        "xtick.major.size": 3.5, "ytick.major.size": 3.5,
    })
    fig, (ax_left, ax_f1) = plt.subplots(1, 2, figsize=(args.width_in, 4.5))
    ax_oa = ax_left.twinx()

    # Bandes de stabilité des moyennes : une bande par panneau, basée sur F1 à droite
    add_band(ax_left, G["kappa_cv"], args.tol)
    add_band(ax_f1, G["f1_cv"], args.tol)

    # Trois sites : mêmes couleurs dans les deux panneaux.
    for name, _, color, linestyle in SITES:
        ax_left.plot(D[name].index, D[name]["kappa_cv"], color=K_COLORS[name], ls=linestyle, lw=1.7, zorder=2)
        ax_oa.plot(D[name].index, D[name]["oa_cv"], color=OA_COLORS[name], ls=linestyle, lw=1.7, zorder=2)
        ax_f1.plot(D[name].index, D[name]["f1_cv"], color=F1_COLORS[name], ls=linestyle, lw=1.7, zorder=2)

    # Moyennes : kappa à gauche, OA sur l'axe droit, F1 à droite.
    ax_left.plot(G["kappa_cv"].index, G["kappa_cv"].values, color=K_MEAN, lw=3.0, zorder=5)
    ax_oa.plot(G["oa_cv"].index, G["oa_cv"].values, color=OA_MEAN, lw=3.0, zorder=5)
    ax_f1.plot(G["f1_cv"].index, G["f1_cv"].values, color=F1_MEAN, lw=3.0, zorder=5)

    # Optima propres à chaque moyenne.
    k_opt = float(G["kappa_cv"].idxmax())
    oa_opt = float(G["oa_cv"].idxmax())
    f1_opt = float(G["f1_cv"].idxmax())
    for x, color, ls in ((k_opt, K_MEAN, ":"), (oa_opt, OA_MEAN, "--")):
        ax_left.axvline(x, color=color, ls=ls, lw=1.25, zorder=3)
    ax_f1.axvline(f1_opt, color=F1_MEAN, ls=":", lw=1.3, zorder=3)
    ax_left.axvline(args.c, color=C_COLOR, ls="-.", lw=1.5, zorder=4)
    ax_f1.axvline(args.c, color=C_COLOR, ls="-.", lw=1.5, zorder=4)

    # Points choisis c sur les moyennes.
    for ax, g in ((ax_left, G["kappa_cv"]), (ax_oa, G["oa_cv"]), (ax_f1, G["f1_cv"])):
        c0 = float(g.index[np.argmin(np.abs(g.index - args.c))])
        ax.plot([c0], [g.loc[c0]], "o", color="black", ms=5.5, mfc="white", mew=1.4, zorder=7)

    style_axis(ax_left)
    style_axis(ax_f1)
    ax_left.set_ylabel("Cross-validated $\\kappa$", color=K_MEAN)
    ax_left.tick_params(axis="y", colors=K_MEAN)
    ax_oa.set_ylabel("Cross-validated OA", color=OA_MEAN)
    ax_oa.tick_params(axis="y", colors=OA_MEAN)
    ax_f1.set_ylabel("Cross-validated F1-score")
    ax_left.set_title(f"(a) $\\kappa$ and OA\nmean optima: $\\kappa$ c={k_opt:.2f}, OA c={oa_opt:.2f}", fontsize=8.8)
    ax_f1.set_title(f"(b) F1-score\nmean optimum c={f1_opt:.2f} | chosen c={args.c:g}", fontsize=8.8)

    # Légende du panneau gauche : les styles identifient les villes et les
    # couleurs identifient la métrique (bleu=kappa, rouge=OA).
    site_handles = [Line2D([], [], color="black", ls=ls, lw=1.7) for _, _, _, ls in SITES]
    site_labels = [name for name, *_ in SITES]
    metric_handles = [
        Line2D([], [], color=K_MEAN, lw=3.0),
        Line2D([], [], color=OA_MEAN, lw=3.0),
        Line2D([], [], color=C_COLOR, ls="-.", lw=1.5),
        Line2D([], [], color="black", ls=":", lw=1.3),
    ]
    metric_labels = ["Mean $\u03ba$ (left axis)", "Mean OA (right axis)",
                     f"chosen c = {args.c:g}", "mean optimum"]
    ax_left.legend(site_handles + metric_handles, site_labels + metric_labels,
                   loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=4, fontsize=7, frameon=True,
                   framealpha=0.95, edgecolor="#888888", fancybox=False,
                   handlelength=2.6, columnspacing=1.0, labelspacing=0.35, borderpad=0.5)

    # Légende du panneau F1 : placée dans le panneau où se trouvent les
    # courbes F1, et non dans le panneau kappa/OA.
    f1_handles = [Line2D([], [], color="black", ls=ls, lw=1.7) for _, _, _, ls in SITES]
    f1_handles += [Line2D([], [], color=F1_MEAN, lw=3.0),
                   Line2D([], [], color=C_COLOR, ls="-.", lw=1.5),
                   Line2D([], [], color="#555555", ls=":", lw=1.3)]
    f1_labels = [name for name, *_ in SITES] + ["Mean F1", f"chosen c = {args.c:g}", "mean optimum"]
    ax_f1.legend(f1_handles, f1_labels, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=4, fontsize=7,
                 frameon=True, framealpha=0.95, edgecolor="#888888", fancybox=False,
                 handlelength=2.6, columnspacing=1.0, labelspacing=0.35, borderpad=0.5)

    fig.tight_layout(w_pad=2.4)
    base = os.path.join(out_dir, "Figure_kappa_oa_f1_vs_c")
    fig.savefig(base + ".png", dpi=600, facecolor="white", bbox_inches="tight")
    fig.savefig(base + ".pdf", facecolor="white", bbox_inches="tight")
    try:
        fig.savefig(base + ".tif", dpi=600, facecolor="white", bbox_inches="tight", pil_kwargs={"compression": "tiff_lzw"})
    except Exception as exc:
        print("TIFF non écrit :", exc)
    print("Figures :", base + ".png / .pdf / .tif")
    print(f"Moyennes : kappa max c={k_opt:g}, OA max c={oa_opt:g}, F1 max c={f1_opt:g}")


if __name__ == "__main__":
    main()
