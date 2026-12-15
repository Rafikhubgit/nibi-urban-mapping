#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
nibi_pipeline.py -- chaine complete NIBI en UNE commande (Termux / Linux), par etapes reprenables.

  svm       classification SVM Sentinel-2 (svm_sentinel2_classify.py, dans le meme dossier), saute si la
            carte existe deja (--force_svm pour refaire)
  binary    carte de classes -> carte binaire bati / non-bati a 10 m (+ filtre sieve facultatif --ref_sieve N)
  evaluate  indices NIBI(c), NDBI, MDBI, VrNIR-BI sur la fenetre Landsat 9 a 30 m ; MEME protocole pour tous :
              AUC (independant du seuil) ; kappa / OA / F1 avec 3 seuils : Otsu, 2e Otsu (Otsu sur les pixels au-dessus
              du 1er), seuil supervise en validation croisee par blocs spatiaux ;
              3 variantes : all (tous pixels), filtered (carte binaire filtree 3x3 majoritaire), pure (pixels de
              30 m dont les 9 pixels de 10 m ont la meme classe)
  cscan     kappa / OA / F1 de NIBI en validation croisee spatiale pour c = c_min..c_max (CSV + figure de justification)
  figures   par site : cartes binaires + histogrammes (bati / non-bati de la reference) avec les seuils

Orientation : la polarite (bati = valeurs hautes ou basses, decidee par l'AUC) est lue une fois sur la reference et AFFICHEE
(colonne polarity) ; elle ne sert qu'a orienter l'indice.  Reference = carte SVM Sentinel-2 (complementaire) :
la validation independante reste celle des points Google Earth.

Exemples :
  python nibi_pipeline.py --check
  python nibi_pipeline.py --stages evaluate cscan figures --c 0.8
  python nibi_pipeline.py --sites tunis --window tunis=shapefile_utm --scene moscow=20230609
  python nibi_pipeline.py --selftest
"""
import argparse, glob, os, re, subprocess, sys, time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
EXPECTED_DATE = {"tunis": "20230104", "phoenix": "20230708", "moscow": "20230609"}
INDICES = ["NIBI", "NDBI", "MDBI", "VrNIR-BI", "VIBI"]
METHODS = ["otsu", "otsu2", "cv"]
VARIANTS = ["all", "filtered", "pure"]
EPS = 1e-8


# ============================================================ noyau de calcul (testable sans rasterio)
def compute_indices(r, c, L=0.5):
    r2, r4, r5, r6, r7 = (r[k] for k in ("B2", "B4", "B5", "B6", "B7"))
    with np.errstate(divide="ignore", invalid="ignore"):
        ndbi = (r6 - r5) / (r6 + r5 + EPS)
        savi = (r5 - r4) * (1 + L) / (r5 + r4 + L + EPS)
        out = {"NIBI": (r7 - savi) / (r7 + ndbi + savi + c + EPS),
               "NDBI": ndbi,
               "MDBI": (r2 - r5 - r6) / (r2 + r5 + r6 + EPS),
               "VrNIR-BI": (r4 - r5) / (r4 + r5 + EPS)}
        ndvi = (r5 - r4) / (r5 + r4 + EPS); den = ndvi + ndbi
        vibi = np.where(np.abs(den) > 1e-3, ndvi / den, np.nan)        # VIBI = NDVI/(NDVI+NDBI) ; bati = valeurs basses
    out["VIBI"] = np.clip(vibi, -5, 5)
    return {k: (v if k == "VIBI" else np.clip(v, -1, 1)) for k, v in out.items()}


def otsu(v):
    try:
        from skimage.filters import threshold_otsu
        return float(threshold_otsu(v))
    except Exception:
        h, e = np.histogram(v, bins=256); ce = (e[:-1] + e[1:]) / 2
        p = h / max(h.sum(), 1); w = np.cumsum(p); m = np.cumsum(p * ce); den = w * (1 - w)
        sc = np.where(den > 1e-12, (m[-1] * w - m) ** 2 / np.where(den > 1e-12, den, 1), -np.inf)
        return float(ce[np.argmax(sc)])


def otsu_two_stage(v):
    t1 = otsu(v)
    up = v[v >= t1]
    t2 = otsu(up) if up.size > 10 and np.ptp(up) > 0 else np.nan
    return t1, t2


def kappa_oa_f1(y, p):
    y = np.asarray(y, bool); p = np.asarray(p, bool); n = y.size
    if n == 0:
        return np.nan, np.nan, np.nan
    tp = float((p & y).sum()); tn = float((~p & ~y).sum()); fp = float((p & ~y).sum()); fn = float((~p & y).sum())
    oa = (tp + tn) / n
    pe = ((tp + fp) * (tp + fn) + (tn + fn) * (tn + fp)) / (n * n)
    k = (oa - pe) / (1 - pe) if 1 - pe > 1e-12 else np.nan
    f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
    return oa, k, f1


def best_thr_kappa(vals, y, n_thr=51):
    """Seuil (bati = valeurs hautes) maximisant kappa sur (vals, y) ; grille de quantiles."""
    if vals.size < 20 or np.unique(y).size < 2:
        return np.nan, np.nan
    q = np.unique(np.quantile(vals, np.linspace(0.005, 0.995, n_thr)))
    o = np.argsort(vals); sv, sy = vals[o], y[o]
    pos = np.concatenate(([0], np.cumsum(sy == 1))); P = pos[-1]; N = vals.size
    idx = np.searchsorted(sv, q, side="left")
    hi = N - idx; tp = P - pos[idx]; fp = hi - tp; fn = P - tp; tn = N - P - fp
    oa = (tp + tn) / N; pe = ((tp + fp) * (tp + fn) + (tn + fn) * (tn + fp)) / N ** 2
    k = np.where(1 - pe > 1e-12, (oa - pe) / (1 - pe), -np.inf)
    j = int(np.argmax(k))
    return float(q[j]), float(k[j])


def block_folds(shape, nr, nc):
    rr, cc = np.indices(shape)
    return (np.minimum(rr * nr // shape[0], nr - 1) * nc + np.minimum(cc * nc // shape[1], nc - 1))


def majority3(pred):
    from scipy.ndimage import uniform_filter
    return uniform_filter(pred.astype(np.float32), size=3, mode="nearest") >= 0.5


def auc_score(s, y, nmax=200000, seed=0):
    from scipy.stats import rankdata
    if np.unique(y).size < 2:
        return np.nan
    if s.size > nmax:
        i = np.random.default_rng(seed).choice(s.size, nmax, replace=False); s, y = s[i], y[i]
    r = rankdata(s); n1 = float((y == 1).sum()); n0 = float((y == 0).sum())
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def predictions(s2, valid, y, fold, n_thr):
    """s2 : indice oriente (bati = haut), NaN hors fenetre. Renvoie {methode: (carte binaire, seuil moyen)}."""
    fin = np.isfinite(s2)
    t1, t2 = otsu_two_stage(s2[fin])
    out = {"otsu": (fin & (s2 >= t1), t1), "otsu2": (fin & (s2 >= t2) if np.isfinite(t2) else np.zeros_like(fin), t2)}
    comp = np.zeros(s2.shape, bool); thr = []
    for f in np.unique(fold[valid]):
        tr = valid & (fold != f); te_all = fin & (fold == f)
        t, _ = best_thr_kappa(s2[tr], y[tr], n_thr)
        if np.isfinite(t):
            comp |= te_all & (s2 >= t); thr.append(t)
    out["cv"] = (comp, float(np.mean(thr)) if thr else np.nan)
    return out


def evaluate_site(name, idx, ref, frac, folds, n_thr, map_filter=True):
    """idx : {indice: carte} ; ref : carte 0/1/NaN a 30 m ; frac : part de bati (0..1) a 30 m."""
    rows, maps = [], {}
    fold = block_folds(ref.shape, folds, folds)
    pure = np.isfinite(frac) & ((frac == 0) | (frac == 1))
    for iname, s in idx.items():
        valid = np.isfinite(s) & np.isfinite(ref)
        if valid.sum() < 100 or np.unique(ref[valid]).size < 2:
            print(f"  [ATTENTION] {name} {iname} : pas assez de pixels valides ou une seule classe"); continue
        y = np.where(valid, ref, 0).astype(int)
        pol = 1 if auc_score(s[valid], y[valid]) >= 0.5 else -1      # polarite par rang (AUC), robuste aux valeurs extremes
        s2 = s * pol
        auc = auc_score(s2[valid], y[valid])
        preds = predictions(s2, valid, y, fold, n_thr)
        # seuil supervise sur toute la scene (affichage des cartes seulement)
        t_sup, _ = best_thr_kappa(s2[valid], y[valid], n_thr)
        maps[iname] = dict(s=s, s2=s2, pol=pol, preds=preds, t_sup=t_sup, auc=auc)
        for meth, (pm, thr) in preds.items():
            for var in VARIANTS:
                if var == "filtered":
                    if not map_filter:
                        continue
                    p, m = majority3(pm) & np.isfinite(s2), valid
                elif var == "pure":
                    p, m = pm, valid & pure
                else:
                    p, m = pm, valid
                oa, k, f1 = kappa_oa_f1(y[m], p[m])
                rows.append(dict(site=name, index=iname, polarity="+" if pol > 0 else "-", auc=auc,
                                 method=meth, variant=var, kappa=k, oa=oa, f1=f1,
                                 threshold=thr * pol if np.isfinite(thr) else np.nan, n=int(m.sum())))
    return pd.DataFrame(rows), maps


def cscan_site(nibi_fn, ref, c_grid, folds, n_thr):
    """kappa / OA / F1 moyens sur les blocs (seuil appris sur les autres blocs) pour chaque c."""
    fold = block_folds(ref.shape, folds, folds); out = []
    for c in c_grid:
        s = nibi_fn(c); valid = np.isfinite(s) & np.isfinite(ref)
        y = np.where(valid, ref, 0).astype(int)
        pol = 1 if auc_score(s[valid], y[valid]) >= 0.5 else -1      # polarite par rang (AUC), robuste aux valeurs extremes
        s2 = s * pol; ks, oas, f1s, ths = [], [], [], []
        for f in np.unique(fold[valid]):
            tr = valid & (fold != f); te = valid & (fold == f)
            if tr.sum() < 20 or te.sum() < 20:
                continue
            if np.unique(y[te]).size < 2:        # bloc test a une seule classe : kappa indefini (NaN) ou 0 artificiel, F1 = 0 par convention
                continue                          # -> bloc ecarte, comme les blocs trop petits
            t, _ = best_thr_kappa(s2[tr], y[tr], n_thr)
            if not np.isfinite(t):
                continue
            oa, k, f1 = kappa_oa_f1(y[te], s2[te] >= t)
            ks.append(k); oas.append(oa); f1s.append(f1); ths.append(t * pol)
        out.append(dict(c=round(float(c), 4), threshold_cv=float(np.nanmean(ths)) if ths else np.nan, oa_cv=float(np.nanmean(oas)) if oas else np.nan,
                        kappa_cv=float(np.nanmean(ks)) if ks else np.nan, f1_cv=float(np.nanmean(f1s)) if f1s else np.nan, n=int(valid.sum())))
    return pd.DataFrame(out)


# ============================================================ figures
RED, GREY = "#d62728", "#bdbdbd"


def figure_site(name, maps, ref, path, method="sup", date=""):
    names = [n for n in INDICES if n in maps]
    fig, axs = plt.subplots(2, len(names) + 1, figsize=(3.2 * (len(names) + 1), 6.4), squeeze=False)
    cm = matplotlib.colors.ListedColormap([GREY, RED])
    r = np.where(np.isfinite(ref), ref, np.nan)
    axs[0, 0].imshow(np.ma.masked_invalid(r), cmap=cm, vmin=0, vmax=1, interpolation="nearest")
    axs[0, 0].set_title("Reference (SVM, 30 m)", fontsize=9, fontweight="bold")
    axs[1, 0].axis("off")
    axs[1, 0].text(0.0, 0.8, f"{name}\n{date}\n\nred: built-up\ngrey: non-built-up\n\nthreshold for the maps:\n{method}",
                   fontsize=8.5, va="top")
    for j, n in enumerate(names, start=1):
        m = maps[n]; s2 = m["s2"]
        if method == "otsu": thr = m["preds"]["otsu"][1]
        elif method == "otsu2": thr = m["preds"]["otsu2"][1]
        else: thr = m["t_sup"]
        pred = np.where(np.isfinite(s2), (s2 >= thr).astype(float), np.nan) if np.isfinite(thr) else np.full(s2.shape, np.nan)
        axs[0, j].imshow(np.ma.masked_invalid(pred), cmap=cm, vmin=0, vmax=1, interpolation="nearest")
        axs[0, j].set_title(f"{n}  (AUC {m['auc']:.2f})", fontsize=9, fontweight="bold")
        ax = axs[1, j]; v = m["s"]; valid = np.isfinite(v) & np.isfinite(ref)
        lo, hi = np.percentile(v[valid], [0.5, 99.5]); bins = np.linspace(lo, hi, 70)
        ax.hist(v[valid & (ref == 0)], bins=bins, weights=np.full(int((valid & (ref == 0)).sum()), 1.0 / max((valid & (ref == 0)).sum(), 1)),
                color="#6f7f9f", alpha=0.6, label="non-built (ref.)")
        ax.hist(v[valid & (ref == 1)], bins=bins, weights=np.full(int((valid & (ref == 1)).sum()), 1.0 / max((valid & (ref == 1)).sum(), 1)),
                color=RED, alpha=0.55, label="built-up (ref.)")
        for key, ls, lab in (("otsu", "--", "Otsu"), ("otsu2", ":", "2nd Otsu")):
            t = m["preds"][key][1] * m["pol"]
            if np.isfinite(t): ax.axvline(t, color="k", ls=ls, lw=1.2, label=lab)
        ts = m["t_sup"] * m["pol"]
        if np.isfinite(ts): ax.axvline(ts, color="#1a9a1a", ls="-.", lw=1.4, label="supervised")
        ax.set_xlabel(n, fontsize=8.5); ax.tick_params(labelsize=7)
        if j == 1: ax.set_ylabel("Fraction of pixels of each class", fontsize=8)
        if j == 1: ax.legend(fontsize=6.5, frameon=True, loc="upper right")
    for a_ in axs[0]:
        a_.set_xticks([]); a_.set_yticks([])
    plt.tight_layout(); fig.savefig(path, dpi=300, facecolor="white"); plt.close(fig)


# ============================================================ fichiers (rasterio / geopandas)
def _walk(folder, exts):
    return sorted(os.path.join(r, f) for r, _, fs in os.walk(folder) for f in fs if f.lower().endswith(exts))


def _subdir(folder, name):
    for d in sorted(os.listdir(folder)):
        if d.lower() == name.lower() and os.path.isdir(os.path.join(folder, d)):
            return os.path.join(folder, d)
    return folder


def find_landsat(base, site, win_choice=None, scene=None):
    folder = next((os.path.join(base, d) for d in sorted(os.listdir(base))
                   if d.lower() == site.lower() and os.path.isdir(os.path.join(base, d))), None)
    if folder is None:
        sys.exit(f"[ERREUR] pas de dossier '{site}' dans {base}")
    land = _subdir(folder, "Landsat9")
    tifs = [t for t in _walk(land, (".tif", ".tiff")) if "sentinel" not in t.lower()]
    out, problems = {"folder": folder}, []
    for b in ("B2", "B4", "B5", "B6", "B7"):
        k = b[1:]
        pat = re.compile(rf"(?i)(^|[^0-9a-z])(band|b)[_ ]?0?{k}([^0-9]|$)")
        c = [t for t in tifs if pat.search(os.path.basename(t).rsplit(".", 1)[0])]
        o = [x for x in c if re.match(r"(?i)LC0\d_", os.path.basename(x))]
        c = o or c
        if scene:
            c = [x for x in c if scene in os.path.basename(x)] or c
        if len(c) > 1:
            d = min(x.count(os.sep) for x in c); c = [x for x in c if x.count(os.sep) == d]
        if len(c) == 1: out[b] = c[0]
        else: problems.append(f"bande {b} : {len(c)} fichier(s) {c}  (utilisez --scene {site}=AAAAMMJJ)")
    shp = [s for s in _walk(folder, (".shp",)) if "sentinel" not in s.lower()]
    if win_choice:
        w = [win_choice] if os.path.isfile(win_choice) else [s for s in shp if win_choice.lower() in os.path.relpath(s, folder).lower()]
    else:
        w = [s for s in shp if re.search(r"(?i)rec|fenetre|window|zone", os.path.basename(s))
             and not re.search(r"(?i)built|barren|veget|water|roi", os.path.basename(s))]
        if len(w) > 1:
            w = [s for s in w if site.lower() in os.path.basename(s).lower()] or w
    if len(w) > 1: problems.append(f"fenetre : {len(w)} fichiers {w}  (utilisez --window {site}=MOT_CLE)")
    out["window"] = w[0] if len(w) == 1 else None
    if problems:
        print(f"[ERREUR] {site} :"); [print("    ", p) for p in problems]; sys.exit(1)
    m = re.search(r"_(\d{8})_\d{8}_", os.path.basename(out["B4"]))
    out["date"] = m.group(1) if m else ""
    exp = EXPECTED_DATE.get(site.lower())
    if exp and out["date"] and out["date"] != exp:
        print(f"[ATTENTION] {site} : scene Landsat du {out['date']}, alors que l'article annonce {exp} -> verifiez (--scene {site}={exp}).")
    return out


def read_site(f, scale, offset, c):
    import rasterio
    from rasterio.mask import mask as rio_mask
    import geopandas as gpd
    win = gpd.read_file(f["window"]) if f["window"] else None
    r, tr, crs = {}, None, None
    for b in ("B2", "B4", "B5", "B6", "B7"):
        with rasterio.open(f[b]) as src:
            if win is not None:
                img, t = rio_mask(src, win.to_crs(src.crs).geometry, crop=True, nodata=0, filled=True)
            else:
                img, t = src.read(), src.transform
            a = img[0].astype(np.float32); a[a == 0] = np.nan
            r[b] = a * scale + offset
            if tr is None: tr, crs = t, src.crs
    bad = np.zeros(r["B4"].shape, bool)
    for a in r.values(): bad |= ~np.isfinite(a)
    for k in r: r[k] = np.where(bad, np.nan, r[k])
    return r, tr, crs


def svm_classes_path(folder, site):
    hits = [p for p in _walk(folder, (".tif",)) if os.path.basename(p) == f"svm_{site}_classes.tif"]
    return hits[0] if hits else None


def make_binary10(classes_path, out_path, sieve_px=0):
    import rasterio
    with rasterio.open(classes_path) as src:
        a = src.read(1); prof = src.profile
    valid = a != 0
    b = np.where(a == 1, 1, 0).astype(np.uint8)
    if sieve_px and sieve_px > 1:
        from rasterio.features import sieve
        b = sieve(b, size=int(sieve_px), connectivity=4, mask=valid).astype(np.uint8)
    b[~valid] = 255
    prof.update(dtype="uint8", count=1, nodata=255, compress="lzw"); prof.pop("photometric", None)
    with rasterio.open(out_path, "w", **prof) as dst: dst.write(b, 1)
    return out_path


def ref_on_grid(bin10, shape, tr, crs):
    import rasterio
    from rasterio.warp import reproject, Resampling
    out = {}
    with rasterio.open(bin10) as src:
        for key, rs in (("mode", Resampling.mode), ("frac", Resampling.average)):
            dst = np.full(shape, np.nan, np.float32)
            reproject(rasterio.band(src, 1), dst, src_transform=src.transform, src_crs=src.crs, dst_transform=tr,
                      dst_crs=crs, resampling=rs, src_nodata=255, dst_nodata=np.nan)
            out[key] = dst
    ref = np.where(np.isfinite(out["mode"]), (out["mode"] >= 0.5).astype(np.float32), np.nan)
    return ref, out["frac"]


# ============================================================ synthetique (selftest)
def synthetic(seed, arid=False, shape=(150, 170)):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:shape[0], 0:shape[1]]
    z = np.sin(xx / 17 + seed) + np.cos(yy / 11 - seed) + 0.4 * rng.standard_normal(shape)
    cls = np.where(z > 0.9, 1, np.where(z < -0.6, 3, 2))      # 1 bati, 2 sol nu, 3 vegetation
    spec = {1: (.05, .09, .15, .20, .27), 2: (.08, .13, .20, .31, .32), 3: (.03, .04, .35, .20, .10)}   # B2,B4,B5,B6,B7
    keys = ("B2", "B4", "B5", "B6", "B7")
    r = {k: np.zeros(shape, np.float32) for k in keys}
    for c_, sp in spec.items():
        for k, v in zip(keys, sp): r[k][cls == c_] = v
    for k in keys: r[k] += 0.02 * rng.standard_normal(shape).astype(np.float32)
    ref = (cls == 1).astype(np.float32); frac = np.where(rng.random(shape) < 0.85, ref, 0.5).astype(np.float32)
    return r, ref, frac


# ============================================================ orchestration
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=HERE)
    ap.add_argument("--sites", nargs="*", default=["tunis", "phoenix", "moscow"])
    ap.add_argument("--stages", nargs="*", default=["svm", "binary", "evaluate", "cscan", "figures"],
                    choices=["svm", "binary", "evaluate", "cscan", "figures"])
    ap.add_argument("--window", nargs="*", default=[], metavar="SITE=MOT_CLE")
    ap.add_argument("--scene", nargs="*", default=[], metavar="SITE=AAAAMMJJ")
    ap.add_argument("--c", type=float, default=0.8)
    ap.add_argument("--scale", type=float, default=2.75e-05)
    ap.add_argument("--offset", type=float, default=-0.2)
    ap.add_argument("--folds", type=int, default=3, help="blocs spatiaux : folds x folds")
    ap.add_argument("--n_thr", type=int, default=51)
    ap.add_argument("--c_min", type=float, default=0.0); ap.add_argument("--c_max", type=float, default=2.0)
    ap.add_argument("--c_step", type=float, default=0.05)
    ap.add_argument("--ref_sieve", type=int, default=0, help="filtre sieve de la reference a 10 m (taille mini en pixels ; 0 = aucun)")
    ap.add_argument("--no_map_filter", action="store_true", help="ne pas calculer la variante 'filtered'")
    ap.add_argument("--map_threshold", choices=["sup", "otsu", "otsu2"], default="sup", help="seuil des cartes binaires des figures")
    ap.add_argument("--max_per_class", type=int, default=3000)
    ap.add_argument("--force_svm", action="store_true")
    ap.add_argument("--outdir", default=None)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    out = a.outdir or os.path.join(a.base, "pipeline_out"); os.makedirs(out, exist_ok=True)
    kv = lambda L: {k.lower(): v for k, v in (x.split("=", 1) for x in L)}
    wc, sc = kv(a.window), kv(a.scene)

    data = {}
    if a.selftest:
        print("MODE SELFTEST : donnees synthetiques, chiffres sans valeur scientifique.")
        for nm, sd, ar in (("tunis", 1, False), ("phoenix", 2, True), ("moscow", 3, False)):
            r, ref, frac = synthetic(sd, ar); data[nm] = dict(r=r, ref=ref, frac=frac, date="synthetic")
        a.stages = [s for s in a.stages if s in ("evaluate", "cscan", "figures")]
    else:
        files = {s: find_landsat(a.base, s, wc.get(s.lower()), sc.get(s.lower())) for s in a.sites}
        for s, f in files.items():
            print(f"{s} : scene {f['date']} ; fenetre {f['window']}")
            for b in ("B2", "B4", "B5", "B6", "B7"): print(f"    {b}  {f[b]}")
        if a.check: return
        if "svm" in a.stages:
            try:
                import types, svm_sentinel2_classify as S
            except ImportError:
                sys.exit("[ERREUR] svm_sentinel2_classify.py doit etre dans le meme dossier que nibi_pipeline.py")
            ns = types.SimpleNamespace(seed=0, max_per_class=a.max_per_class, folds=5, outdir=None)
            for s in a.sites:
                if svm_classes_path(files[s]["folder"], s) and not a.force_svm:
                    print(f"[svm] {s} : carte deja presente, saut (--force_svm pour refaire)"); continue
                f2 = S.find_files(a.base, s, files[s]["window"])
                if f2 is None: print(f"[svm] {s} : pas de dossier Sentinel2, ignore"); continue
                print(f"\n=== SVM {s} ==="); S.run_site(s, f2, ns)
        bins = {}
        if any(x in a.stages for x in ("binary", "evaluate", "cscan", "figures")):
            for s in a.sites:
                cp = svm_classes_path(files[s]["folder"], s)
                if cp is None: print(f"[binary] {s} : svm_{s}_classes.tif introuvable -> site ignore"); continue
                bins[s] = make_binary10(cp, os.path.join(out, f"{s}_ref_binary_10m.tif"), a.ref_sieve)
                print(f"[binary] {s} : {bins[s]}")
        for s, bpath in bins.items():
            r, tr, crs = read_site(files[s], a.scale, a.offset, a.c)
            ref, frac = ref_on_grid(bpath, r["B4"].shape, tr, crs)
            ok = np.isfinite(ref)
            print(f"  {s} : {int(ok.sum())} pixels de reference a 30 m ; bati = {100 * np.nanmean(ref):.1f} %")
            data[s] = dict(r=r, ref=ref, frac=frac, date=files[s]["date"])

    all_rows, grids = [], []
    for s, d in data.items():
        idx = compute_indices(d["r"], a.c)
        if "evaluate" in a.stages or "figures" in a.stages:
            print(f"\n=== {s} : evaluation ===")
            df, maps = evaluate_site(s, idx, d["ref"], d["frac"], a.folds, a.n_thr, not a.no_map_filter)
            all_rows.append(df)
            if "figures" in a.stages:
                figure_site(s, maps, d["ref"], os.path.join(out, f"fig_maps_hist_{s}.png"), a.map_threshold, d["date"])
        if "cscan" in a.stages:
            print(f"=== {s} : balayage de c ===")
            grid = np.round(np.arange(a.c_min, a.c_max + a.c_step / 2, a.c_step), 6)
            r_ = d["r"]
            cs = cscan_site(lambda c, r_=r_: compute_indices(r_, c)["NIBI"], d["ref"], grid, a.folds, a.n_thr)
            cs.insert(0, "site", s.capitalize()); cs.to_csv(os.path.join(out, f"{s}_c_spatial_cv.csv"), index=False)
            grids.append(cs)
    if all_rows:
        res = pd.concat(all_rows, ignore_index=True); res.to_csv(os.path.join(out, "results_long.csv"), index=False)
        for var in VARIANTS:
            t = res[res.variant == var].pivot_table(index=["site", "index", "polarity", "auc"], columns="method",
                                                    values="kappa").reindex(columns=METHODS)
            if not t.empty:
                print(f"\n--- kappa, variante '{var}' (lignes : site / indice / polarite / AUC ; colonnes : seuil) ---")
                print(t.round(3).to_string())
        print(f"\nResultats complets : {os.path.join(out, 'results_long.csv')}")
    if grids:
        g = pd.concat(grids)
        gm = g.groupby("c", as_index=False)[["threshold_cv", "oa_cv", "kappa_cv", "f1_cv", "n"]].agg(
            dict(threshold_cv="mean", oa_cv="mean", kappa_cv="mean", f1_cv="mean", n="sum"))
        gm.to_csv(os.path.join(out, "global_c_spatial_cv.csv"), index=False)
        plot = os.path.join(HERE, "plot_kappa_oa_vs_c.py")
        if len(grids) == 3 and os.path.exists(plot):
            subprocess.run([sys.executable, plot, "--dir", out, "--c", str(a.c)], check=False)
        else:
            print(f"CSV de balayage ecrits dans {out} ; figure : python plot_kappa_oa_vs_c.py --dir {out} --c {a.c}")
    print(f"\nSorties dans : {out}")


if __name__ == "__main__":
    main()
