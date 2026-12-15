#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
svm_sentinel2_classify.py  (Termux / Linux)

Classification SVM (noyau RBF) d'une scene Sentinel-2 avec les ROI d'un site, pour produire la carte
de reference de Optimize_nibi_dual_v5.py.

Entrees, par site (memes conventions que plot_hist_with_rois_v2.py) :
  <base>/<site>/Sentinel2/   bandes B2, B3, B4, B8 (.tif)       [pas de SWIR : reference independante]
  <base>/<site>/ROI/         un shapefile par classe : built_up, barren, vegetation, water
  fenetre (facultatif)       --window SITE=MOT_CLE (comme dans plot_hist_with_rois_v2.py)

Etapes :
  1. lit les 4 bandes (decoupees par la fenetre si donnee), rasterise les polygones ROI ;
  2. echantillonne au plus --max_per_class pixels par classe (tirage aleatoire, graine fixe) ;
  3. cherche C et gamma par validation croisee GroupKFold PAR POLYGONE (pas par pixel : evite
     l'optimisme du a des pixels voisins) ;
  4. entraine sur tous les echantillons, classe toute la fenetre par blocs, ecrit un GeoTIFF
     (1 bati, 2 sol nu, 3 vegetation, 4 eau, 0 = hors donnees) ;
  5. ecrit un rapport CSV : OA et kappa de la validation croisee par polygone, matrice de confusion.

Les bandes sont standardisees (moyenne 0, ecart-type 1) : l'echelle de reflectance importe peu.
La carte sert de reference dans Optimize_nibi_dual_v5.py avec BUILT_VALUE = 1.

Utilisation :
    python svm_sentinel2_classify.py --sites tunis phoenix moscow
    python svm_sentinel2_classify.py --sites tunis --window tunis=shapefile_utm
    python svm_sentinel2_classify.py --check        # liste les fichiers trouves
    python svm_sentinel2_classify.py --selftest
Les sorties vont dans <site>/Sentinel2/ (svm_<site>_classes.tif et svm_<site>_report.csv).
"""
import argparse, os, re, sys, time
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
S2_SUBDIR, ROI_SUBDIR = "Sentinel2", "ROI"
BANDS = ["B2", "B3", "B4", "B8"]
CLASSES = ["Built-up", "Barren", "Vegetation", "Water"]
PATTERNS = {"Built-up": r"built|bati|urban", "Barren": r"barren|bareen|bare|sol_?nu|sand",
            "Vegetation": r"veg|green", "Water": r"wat+er|eau"}


def _walk(folder, exts):
    return sorted(os.path.join(r, f) for r, _, fs in os.walk(folder) for f in fs if f.lower().endswith(exts))


def find_files(base, site, win_choice=None):
    folder = next((os.path.join(base, d) for d in sorted(os.listdir(base))
                   if d.lower() == site.lower() and os.path.isdir(os.path.join(base, d))), None)
    if folder is None:
        sys.exit(f"[ERREUR] pas de dossier '{site}' dans {base}")

    def sub(n):
        return next((os.path.join(folder, d) for d in sorted(os.listdir(folder))
                     if d.lower() == n.lower() and os.path.isdir(os.path.join(folder, d))), folder)
    s2dir, roidir = sub(S2_SUBDIR), sub(ROI_SUBDIR)
    tifs, shps = _walk(s2dir, (".tif", ".tiff")), _walk(roidir, (".shp",))
    out, problems = {"s2dir": s2dir}, []
    for b in BANDS:
        k = b[1:]
        pat = re.compile(rf"(?i)(^|[^0-9a-z])(band|b)[_ ]?0?{k}([^0-9]|$)")
        c = [t for t in tifs if pat.search(os.path.basename(t).rsplit(".", 1)[0])]
        if len(c) > 1:      # prefere le nom le moins profond, puis le plus court
            d = min(x.count(os.sep) for x in c); c = [x for x in c if x.count(os.sep) == d]
        if len(c) == 1:
            out[b] = c[0]
        else:
            problems.append(f"bande {b} : {len(c)} fichier(s) {c}")
    used = set()
    for cn, p in PATTERNS.items():
        c = [s for s in shps if re.search(p, os.path.basename(s), re.I)]
        if len(c) == 1:
            out[cn] = c[0]; used.add(c[0])
        else:
            problems.append(f"ROI {cn} : {len(c)} fichier(s) {c}")
    win = None
    if win_choice:
        if os.path.isfile(win_choice):
            win = win_choice
        else:
            c = [x for x in _walk(folder, (".shp",)) if x not in used and win_choice.lower() in os.path.relpath(x, folder).lower()]
            if len(c) == 1:
                win = c[0]
            else:
                problems.append(f"--window {win_choice} : {len(c)} fichier(s) {c}")
    out["window"] = win
    if problems:
        print(f"[ERREUR] {site} :"); [print("    ", p) for p in problems]
        sys.exit("   -> renommez les fichiers ou precisez --window.")
    return out


def cv_and_fit(X, y, groups, n_splits, seed):
    """Grille C x gamma, GroupKFold par polygone ; renvoie modele final, tableau de resultats, predictions CV."""
    from sklearn.svm import SVC
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.model_selection import GroupKFold, GridSearchCV, cross_val_predict
    ng = len(np.unique(groups))
    n_splits = max(2, min(n_splits, ng))
    grid = {"svc__C": [1, 10, 100, 1000], "svc__gamma": [0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 1.0 / X.shape[1]]}
    pipe = make_pipeline(StandardScaler(), SVC(kernel="rbf", class_weight="balanced"))
    cv = GroupKFold(n_splits=n_splits)
    gs = GridSearchCV(pipe, grid, cv=cv, scoring="accuracy", n_jobs=1)
    gs.fit(X, y, groups=groups)
    pred = cross_val_predict(gs.best_estimator_, X, y, groups=groups, cv=cv)
    return gs.best_estimator_, gs.best_params_, gs.best_score_, pred


def predict_blocks(model, cube, valid, block=200000):
    """cube : (n_bands, H, W) ; valid : (H, W) bool. Classe par blocs de pixels (memoire limitee)."""
    H, W = valid.shape
    out = np.zeros(H * W, np.uint8)
    idx = np.flatnonzero(valid.ravel())
    flat = cube.reshape(cube.shape[0], -1)
    t0 = time.time()
    for i in range(0, idx.size, block):
        sel = idx[i:i + block]
        out[sel] = model.predict(flat[:, sel].T)
        print(f"   prediction : {min(i + block, idx.size)}/{idx.size} pixels  ({time.time() - t0:.0f} s)", flush=True)
    return out.reshape(H, W)


def report(site, y, pred, groups, best, score, path):
    from sklearn.metrics import cohen_kappa_score, confusion_matrix
    oa = float((y == pred).mean()); kap = float(cohen_kappa_score(y, pred))
    cm = confusion_matrix(y, pred, labels=[1, 2, 3, 4])
    print(f"  {site} : meilleurs parametres {best} ; OA (CV par polygone) = {oa:.3f} ; kappa = {kap:.3f}")
    print("  matrice de confusion (lignes = ROI, colonnes = SVM) ordre : " + ", ".join(CLASSES))
    print(cm)
    df = pd.DataFrame(cm, index=[f"ROI_{c}" for c in CLASSES], columns=[f"SVM_{c}" for c in CLASSES])
    df.insert(0, "site", site)
    df["OA_cv"] = oa; df["kappa_cv"] = kap; df["params"] = str(best)
    df.to_csv(path)
    return oa, kap


def run_site(site, f, a):
    import rasterio
    from rasterio.mask import mask as rio_mask
    from rasterio.features import rasterize
    import geopandas as gpd
    win = gpd.read_file(f["window"]) if f["window"] else None
    cube, tr, crs = [], None, None
    for b in BANDS:
        with rasterio.open(f[b]) as src:
            if win is not None:
                img, t = rio_mask(src, win.to_crs(src.crs).geometry, crop=True, nodata=0, filled=True)
            else:
                img, t = src.read(), src.transform
            cube.append(img[0].astype(np.float32))
            if tr is None:
                tr, crs, shape = t, src.crs, img[0].shape
            elif img[0].shape != shape:
                sys.exit(f"[ERREUR] {site} : {b} n'a pas la meme taille que B2 ({img[0].shape} contre {shape}) : bandes de grilles differentes.")
    cube = np.stack(cube)
    valid = np.all(cube > 0, axis=0)
    print(f"  {site} : {shape[1]}x{shape[0]} px a {abs(tr.a):g} m, pixels valides = {int(valid.sum())}")
    ids = np.zeros(shape, np.int32); cls = {}; nid = 0
    for k, cn in enumerate(CLASSES, start=1):
        gr = gpd.read_file(f[cn]).to_crs(crs)
        for geom in gr.geometry:
            if geom is None or geom.is_empty:
                continue
            nid += 1; cls[nid] = k
            r = rasterize([(geom, nid)], out_shape=shape, transform=tr, fill=0, dtype="int32")
            ids[(r == nid) & (ids == 0)] = nid
    m = (ids > 0) & valid
    X = cube[:, m].T; g = ids[m]; y = np.array([cls[i] for i in g])
    for k, cn in enumerate(CLASSES, start=1):
        print(f"      {cn:<11} pixels ROI : {int((y == k).sum()):<7} polygones : {len(np.unique(g[y == k]))}")
    if len(np.unique(y)) < 4:
        sys.exit(f"[ERREUR] {site} : une classe n'a aucun pixel ROI dans la fenetre : arret.")
    rng = np.random.default_rng(a.seed)
    keep = np.concatenate([rng.choice(np.flatnonzero(y == k), min(a.max_per_class, int((y == k).sum())), replace=False)
                           for k in range(1, 5)])
    X, y, g = X[keep], y[keep], g[keep]
    model, best, score, pred = cv_and_fit(X, y, g, a.folds, a.seed)
    outdir = a.outdir or f["s2dir"]
    os.makedirs(outdir, exist_ok=True)
    report(site, y, pred, g, best, score, os.path.join(outdir, f"svm_{site}_report.csv"))
    print("  classification de la fenetre ...")
    lab = predict_blocks(model, cube, valid)
    prof = dict(driver="GTiff", height=shape[0], width=shape[1], count=1, dtype="uint8", crs=crs,
                transform=tr, nodata=0, compress="lzw")
    tif = os.path.join(outdir, f"svm_{site}_classes.tif")
    with rasterio.open(tif, "w", **prof) as dst:
        dst.write(lab, 1)
    print(f"  carte ecrite : {tif}  (1 bati, 2 sol nu, 3 vegetation, 4 eau)")


def selftest():
    rng = np.random.default_rng(0)
    H = W = 80
    cube = np.zeros((4, H, W), np.float32)
    lab = rng.integers(1, 5, (H // 10, W // 10)).repeat(10, 0).repeat(10, 1)   # blocs 10x10 = "polygones"
    cen = {1: [.10, .12, .15, .25], 2: [.15, .20, .28, .35], 3: [.04, .08, .05, .45], 4: [.06, .05, .03, .02]}
    for k, v in cen.items():
        m = lab == k
        for b in range(4):
            cube[b][m] = rng.normal(v[b], 0.02, m.sum()) + 0.0
    cube = np.clip(cube, 0.001, None)
    blk = (np.arange(H)[:, None] // 10) * (W // 10) + (np.arange(W)[None, :] // 10) + 1
    X = cube.reshape(4, -1).T; y = lab.ravel(); g = blk.ravel()
    model, best, score, pred = cv_and_fit(X, y, g, 5, 0)
    os.makedirs("/tmp/svm_selftest", exist_ok=True)
    report("selftest", y, pred, g, best, score, "/tmp/svm_selftest/report.csv")
    out = predict_blocks(model, cube, np.ones((H, W), bool), block=2000)
    print("accord prediction / verite :", float((out == lab).mean()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=HERE)
    ap.add_argument("--sites", nargs="*", default=["tunis", "phoenix", "moscow"])
    ap.add_argument("--window", nargs="*", default=[], metavar="SITE=MOT_CLE")
    ap.add_argument("--max_per_class", type=int, default=3000)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--outdir", default=None)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    wc = {k.lower(): v for k, v in (kv.split("=", 1) for kv in a.window)}
    files = {}
    for s in a.sites:
        files[s] = find_files(a.base, s, wc.get(s.lower()))
        print(f"{s} :")
        for k, v in files[s].items():
            if k != "s2dir":
                print(f"   {k:<11} {v}")
    if a.check:
        return
    for s in a.sites:
        print(f"\n=== {s} ===")
        run_site(s, files[s], a)


if __name__ == "__main__":
    main()
