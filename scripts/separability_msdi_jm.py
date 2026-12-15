#!/usr/bin/env python3
"""Separabilite spectrale des classes (ROI) pour NIBI, MDBI, NDBI, VrNIR-BI, VIBI : MSDI et Jeffries-Matusita.

Sortie : CSV (stats + separabilites), tableau LaTeX au format de l'article (Tableau 'Statistics and separability') et
tableau d'acceptation (MSDI > 1.64 ET JM > 1.90).

Definitions (a recopier dans la section Methode), pour deux classes i, j de moyennes mu, ecarts-types sigma :
  MSDI_ij = |mu_i - mu_j| / (sigma_i + sigma_j)                       (--msdi sdi : indice de discrimination spectrale, Kaufman & Remer 1994)
  MSDI_ij = |mu_i - mu_j| / sqrt(sigma_i^2 + sigma_j^2)               (--msdi rms : variante quadratique)
  JM_ij   = 2 (1 - exp(-B_ij)),  B_ij = (mu_i-mu_j)^2 / (4 (s_i^2+s_j^2)) + 0.5 ln[(s_i^2+s_j^2) / (2 s_i s_j)]   (0 <= JM <= 2)
ATTENTION : choisissez --msdi comme dans votre calcul precedent pour rester coherent avec l'article.

Exemple (Anaconda, une ligne) :
python separability_msdi_jm.py --base E:\\nibi --c 0.8 --thr tunis=0.125 phoenix=0.185 moscow=0.050 --out D:\\figs_nibi\\separability
Hypotheses : memes dossiers que show_nibi_points_rois.py (bandes Landsat9, ROI/*.shp nommes built/barren/veget/water).
"""
import argparse, glob, os, sys
import numpy as np

CLS = ["built", "barren", "vegetation", "water"]
NUM = {"built": 1, "barren": 2, "vegetation": 3, "water": 4}
ALI = {"built": "built", "bati": "built", "urban": "built", "barren": "barren", "sol": "barren", "bare": "barren",
       "veget": "vegetation", "water": "water", "eau": "water"}
DATE = {"tunis": "20230104", "phoenix": "20230708", "moscow": "20230609"}
PAIRS = [("built", "barren"), ("built", "water"), ("barren", "vegetation"), ("barren", "water")]   # 1v2, 1v4, 2v3, 2v4
ALLPAIRS = [("built", "barren"), ("built", "vegetation"), ("built", "water"),
            ("barren", "vegetation"), ("barren", "water"), ("vegetation", "water")]
INDS = ["NIBI", "MDBI", "NDBI", "VrNIR-BI", "VIBI"]

def cls_of(name):
    n = name.lower()
    for k, v in ALI.items():
        if k in n: return v

def _vibi(B):
    """VIBI = NDVI / (NDVI + NDBI)  (Landsat 9 : NDVI = (B5-B4)/(B5+B4), NDBI = (B6-B5)/(B6+B5))."""
    ndvi = (B[5] - B[4]) / (B[5] + B[4] + 1e-8); ndbi = (B[6] - B[5]) / (B[6] + B[5] + 1e-8); den = ndvi + ndbi
    return np.clip(np.where(np.abs(den) > 1e-3, ndvi / den, np.nan), -5, 5)

def indices(B, c):
    with np.errstate(divide="ignore", invalid="ignore"):
        ndbi = (B[6] - B[5]) / (B[6] + B[5] + 1e-8); savi = (B[5] - B[4]) * 1.5 / (B[5] + B[4] + 0.5 + 1e-8)
        return {"NIBI": (B[7] - savi) / (ndbi + savi + B[7] + c + 1e-8), "NDBI": ndbi,
                "MDBI": (B[2] - B[5] - B[6]) / (B[2] + B[5] + B[6] + 1e-8),
                "VrNIR-BI": (B[4] - B[5]) / (B[4] + B[5] + 1e-8),
                "VIBI": _vibi(B)}

# ----------------------------- mesures de separabilite -----------------------------
def msdi(x, y, kind="sdi"):
    m1, m2, s1, s2 = x.mean(), y.mean(), x.std(ddof=1), y.std(ddof=1)
    den = (s1 + s2) if kind == "sdi" else np.sqrt(s1 ** 2 + s2 ** 2)
    return abs(m1 - m2) / den if den > 0 else np.nan

def jm(x, y):
    m1, m2, v1, v2 = x.mean(), y.mean(), x.var(ddof=1), y.var(ddof=1)
    if v1 <= 0 or v2 <= 0: return np.nan
    b = (m1 - m2) ** 2 / (4 * (v1 + v2)) + 0.5 * np.log((v1 + v2) / (2 * np.sqrt(v1 * v2)))
    return 2 * (1 - np.exp(-b))

# ----------------------------- lecture -----------------------------
def find_window(a, site):
    w = dict(s.split("=") for s in a.window).get(site)
    if w: return w
    root = os.path.join(a.base, site)
    pats = (["rec4_tunis.shp"] if site == "tunis" else []) + [f"rec_{site}*.shp", f"*{site}*rec*.shp"]
    for pat in pats:
        h = [f for f in glob.glob(os.path.join(root, "**", pat), recursive=True)
             if os.sep + "ROI" + os.sep not in f and "points_GE" not in f]
        h = [f for f in h if "aeroport" not in os.path.basename(f).lower()] or h
        if h: return sorted(h, key=os.path.getmtime)[-1]

def load_site(a, site):
    import rasterio, geopandas as gpd
    from rasterio.mask import mask as rmask
    from rasterio.features import rasterize, geometry_mask
    ld = os.path.join(a.base, site, "Landsat9")
    sc = dict(s.split("=") for s in a.scene).get(site); pat = f"{sc}*" if sc else f"LC09_*_{DATE[site]}_*"
    win = find_window(a, site); print(f"{site}: fenetre = {win}")
    B, tr, crs = {}, None, None
    for b in (2, 4, 5, 6, 7):
        f = sorted(glob.glob(os.path.join(ld, f"{pat}_SR_B{b}.TIF")) + glob.glob(os.path.join(ld, f"{pat}_SR_B{b}.tif")))
        if not f: sys.exit(f"[ERREUR] {site} : bande B{b} introuvable dans {ld}")
        with rasterio.open(f[0]) as src:
            crs = src.crs
            if win:
                g = gpd.read_file(win).to_crs(crs); arr, tr = rmask(src, g.geometry, crop=True, nodata=0, filled=True); arr = arr[0]
            else:
                arr, tr = src.read(1), src.transform
        arr = arr.astype(np.float32); arr[arr == 0] = np.nan; B[b] = arr * 2.75e-5 - 0.2
    I = indices(B, a.c); shape = B[2].shape
    masks = {c: np.zeros(shape, bool) for c in CLS}
    for f in glob.glob(os.path.join(a.base, site, "ROI", "*.shp")):
        cl = cls_of(os.path.basename(f))
        if cl is None: print("  ROI ignore :", os.path.basename(f)); continue
        g = gpd.read_file(f).to_crs(crs); g = g[g.geometry.notna() & ~g.geometry.is_empty]
        if len(g): masks[cl] |= rasterize([(x, 1) for x in g.geometry], out_shape=shape, transform=tr, fill=0, dtype="uint8").astype(bool)
    print(f"  pixels ROI : " + ", ".join(f"{c}={int(m.sum())}" for c, m in masks.items()))
    return I, masks

# ----------------------------- calcul -----------------------------
def analyse(I, masks, kind, pairs):
    rows = []
    for ind in INDS:
        v = I[ind]; fin = np.isfinite(v)
        vf = v[fin]; row = dict(index=ind, min=np.percentile(vf, 0.5), max=np.percentile(vf, 99.5), mean=np.nanmean(vf))
        vals = {c: v[masks[c] & fin] for c in CLS}
        for c in CLS: row[f"n_{c}"] = len(vals[c]); row[f"mean_{c}"] = vals[c].mean() if len(vals[c]) else np.nan
        for p, q in pairs:
            tag = f"{NUM[p]}v{NUM[q]}"
            if len(vals[p]) > 2 and len(vals[q]) > 2:
                row[f"MSDI_{tag}"] = msdi(vals[p], vals[q], kind); row[f"JM_{tag}"] = jm(vals[p], vals[q])
            else:
                row[f"MSDI_{tag}"] = row[f"JM_{tag}"] = np.nan
        rows.append(row)
    return rows

def latex(all_rows, thr, pairs, ms_min=1.64, jm_min=1.90):
    tags = [f"{NUM[p]}v{NUM[q]}" for p, q in pairs]; pl = lambda t: t.replace("v", " vs ")
    f = lambda x: "--" if x != x else f"{x:.2f}".replace("-", "$-$")
    out = ["\\begin{table}[ht]\n\\centering\n\\caption{Statistics and separability (MSDI and J-M) between land-cover classes. "
           "1~=~built-up; 2~=~barren; 3~=~vegetation; 4~=~water; Th~=~threshold value.}\n\\label{tab:separability}\n\\resizebox{\\textwidth}{!}{%",
           "\\begin{tabular}{ll" + "c" * 4 + " " + "c" * len(tags) + " " + "c" * len(tags) + "}\n\\toprule",
           "Site & Index & Min & Max & Mean & Th & \\multicolumn{%d}{c}{MSDI} & \\multicolumn{%d}{c}{J-M} \\\\" % (len(tags), len(tags)),
           "\\cmidrule(lr){7-%d}\\cmidrule(lr){%d-%d}" % (6 + len(tags), 7 + len(tags), 6 + 2 * len(tags)),
           " & & & & & & " + " & ".join(pl(t) for t in tags) + " & " + " & ".join(pl(t) for t in tags) + " \\\\\n\\midrule"]
    for site, rows in all_rows.items():
        for k, r in enumerate(rows):
            th = thr.get(site) if r["index"] == "NIBI" else None
            lead = ("\\multirow{%d}{*}{\\rotatebox[origin=c]{90}{%s}}" % (len(rows), site.capitalize())) if k == 0 else ""
            ms = " & ".join(f(r[f"MSDI_{t}"]) for t in tags); jj = " & ".join(f(r[f"JM_{t}"]) for t in tags)
            out.append(f"{lead} & {r['index']} & {f(r['min'])} & {f(r['max'])} & {f(r['mean'])} & {f(th) if th is not None else '--'} & {ms} & {jj} \\\\")
        out.append("\\midrule")
    out[-1] = "\\bottomrule"; out.append("\\end{tabular}}\n\\end{table}\n")
    out.append("\\begin{table}[ht]\n\\caption{Acceptance of separability criteria (MSDI $> %.2f$ AND JM $> %.2f$); "
               "\\checkmark = both criteria met, $\\times$ = failure. Class pairs: 1~=~built-up; 2~=~barren; 3~=~vegetation; 4~=~water.}\n"
               "\\label{tab:separability1}\n\\centering\\small\n\\begin{tabular}{l" % (ms_min, jm_min) + ("c" * len(tags)) * len(all_rows) + "}\n\\toprule")
    out.append("Index & " + " & ".join("\\multicolumn{%d}{c}{%s}" % (len(tags), s.capitalize()) for s in all_rows) + " \\\\")
    out.append(" & " + " & ".join(" & ".join(pl(t) for t in tags) for _ in all_rows) + " \\\\\n\\midrule")
    for ind in INDS:
        cells = []
        for site, rows in all_rows.items():
            r = next(x for x in rows if x["index"] == ind)
            for t in tags:
                ok = r[f"MSDI_{t}"] > ms_min and r[f"JM_{t}"] > jm_min
                cells.append("\\pass" if ok else "\\fail")
        out.append(f"{ind} & " + " & ".join(cells) + " \\\\")
    out.append("\\bottomrule\n\\end{tabular}\n\\end{table}\n")
    return "\n".join(out)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True); ap.add_argument("--sites", nargs="+", default=["tunis", "phoenix", "moscow"])
    ap.add_argument("--scene", nargs="*", default=[]); ap.add_argument("--window", nargs="*", default=[])
    ap.add_argument("--c", type=float, default=0.8); ap.add_argument("--thr", nargs="*", default=[], help="site=seuil NIBI (colonne Th)")
    ap.add_argument("--msdi", choices=["sdi", "rms"], default="sdi"); ap.add_argument("--all_pairs", action="store_true")
    ap.add_argument("--out", default="separability")
    a = ap.parse_args()
    pairs = ALLPAIRS if a.all_pairs else PAIRS
    thr = {k: float(v) for k, v in (t.split("=") for t in a.thr)}
    res = {}
    for s in a.sites:
        I, M = load_site(a, s); res[s] = analyse(I, M, a.msdi, pairs)
    import pandas as pd
    flat = [dict(site=s, **r) for s, rows in res.items() for r in rows]
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    pd.DataFrame(flat).to_csv(a.out + ".csv", index=False)
    open(a.out + ".tex", "w", encoding="utf-8").write(latex(res, thr, pairs))
    cols = [c for c in flat[0] if c.startswith(("MSDI", "JM"))]
    print(pd.DataFrame(flat)[["site", "index"] + cols].round(2).to_string(index=False))
    print(f"\nFichiers : {a.out}.csv et {a.out}.tex (tableaux LaTeX ; definissez \\pass et \\fail comme dans le manuscrit)")

if __name__ == "__main__":
    main()
