#!/usr/bin/env python3
"""Validation de NIBI (et des autres indices) sur les points Google Earth etiquetes.

Entree : CSV (id, lon, lat, label, notes) rempli a la main ; bandes Landsat 9 L2 SR.
         Une virgule dans la colonne notes ne casse plus la lecture (texte regroupe, lignes signalees).
Sortie : matrice de confusion, OA, kappa (IC bootstrap 95 %), F1/producteur/utilisateur du bati,
         AUC sans seuil pour chaque indice, liste des points mal classes, CSV detaille.
Indices : NIBI, NDBI, MDBI, VIBI (= NDVI/(NDVI+NDBI), Stathakis et al. 2012), VrNIR-BI.

NOUVEAU
  --thr NDBI=-0.100 MDBI=-0.582 VIBI=0.500 VrNIR-BI=-0.280   seuils FIXES A L'AVANCE (ex. Otsu) des autres indices
        -> OA, kappa (IC), F1, PA, UA de CHAQUE indice. Sens du seuil : bati si valeur >= seuil, sauf VIBI
        (bati si valeur <= seuil, car la vegetation donne un VIBI eleve) ; --sense VIBI=">=" pour le changer.
  --W 0.30,0.10,0.45,0.15   parts de surface des strates (classes de la carte SVM : bati, sol nu, vegetation,
        eau) ; avec --key, calcule en plus l'OA, le kappa et le F1 PONDERES (Olofsson et al. 2014) avec IC95 %.
  Sans seuil pour un indice : AUC et resultats au meilleur seuil seulement (optimistes, indicatifs).

Exemple (Anaconda Prompt) :
python validate_ge_points_cl.py --csv E:\\nibi\\tunis\\points_GE\\tunis_points_blind.csv --first 100 ^
  --landsat "E:\\nibi\\tunis\\Landsat9" --scene LC09_L2SP_191035_20230104 --c 0.8 --threshold 0.125 ^
  --thr NDBI=-0.100 MDBI=-0.582 VIBI=0.500 VrNIR-BI=-0.280 --W 0.30,0.10,0.45,0.15 ^
  --key E:\\nibi\\tunis\\points_GE\\tunis_points_KEY.csv --outdir E:\\nibi\\tunis\\points_GE
Reflectance = DN*2.75e-5 - 0.2 (Landsat 9 Collection 2 Level-2). Bati vs non-bati (barren+vegetation+water).
"""
import argparse, glob, os, sys
import numpy as np, pandas as pd

ALIASES = {"built": "built", "bati": "built", "built-up": "built", "builtup": "built", "b": "built",
           "barren": "barren", "sol nu": "barren", "bare": "barren",
           "veget": "vegetation", "vegeta": "vegetation", "vegetation": "vegetation", "veg": "vegetation",
           "water": "water", "eau": "water"}

def norm_label(x):
    if not isinstance(x, str) or not x.strip():
        return None
    x = x.strip().lower()
    if x in ALIASES: return ALIASES[x]
    for k, v in ALIASES.items():
        if len(x) >= 4 and k.startswith(x[:4]): return v
    return None

# ---------------- indices ----------------
def indices(b2, b4, b5, b6, b7, c):
    with np.errstate(divide="ignore", invalid="ignore"):
        ndbi = (b6 - b5) / (b6 + b5 + 1e-8)
        savi = (b5 - b4) * 1.5 / (b5 + b4 + 0.5 + 1e-8)
        nibi = (b7 - savi) / (ndbi + savi + b7 + c + 1e-8)
        mdbi = (b2 - b5 - b6) / (b2 + b5 + b6 + 1e-8)
        vr = (b4 - b5) / (b4 + b5 + 1e-8)
        ndvi = (b5 - b4) / (b5 + b4 + 1e-8)
        den = ndvi + ndbi                                   # VIBI = NDVI / (NDVI + NDBI) : instable si den ~ 0
        den = np.where(np.abs(den) < 1e-3, np.where(den >= 0, 1e-3, -1e-3), den)
        vibi = ndvi / den
        vibi_unstable = np.abs(ndvi + ndbi) < 1e-3
    return {"NIBI": nibi, "NDBI": ndbi, "MDBI": mdbi, "VIBI": vibi, "VrNIR-BI": vr}, vibi_unstable

# ---------------- metriques ----------------
def confusion(y, p):
    tp = int(((y == 1) & (p == 1)).sum()); tn = int(((y == 0) & (p == 0)).sum())
    fp = int(((y == 0) & (p == 1)).sum()); fn = int(((y == 1) & (p == 0)).sum())
    return tp, fp, fn, tn

def scores(y, p):
    tp, fp, fn, tn = confusion(y, p); n = tp + fp + fn + tn
    oa = (tp + tn) / n
    pe = ((tp + fp) * (tp + fn) + (fn + tn) * (fp + tn)) / n ** 2
    kappa = (oa - pe) / (1 - pe) if pe < 1 else np.nan
    prec = tp / (tp + fp) if tp + fp else np.nan
    rec = tp / (tp + fn) if tp + fn else np.nan
    f1 = 2 * prec * rec / (prec + rec) if prec == prec and rec == rec and prec + rec else np.nan
    return dict(OA=oa, kappa=kappa, F1=f1, UA_built=prec, PA_built=rec)

def auc(y, s):
    """AUC (Mann-Whitney) ; bati = classe positive."""
    s = np.asarray(s, float); ok = np.isfinite(s); y = np.asarray(y)[ok]; s = s[ok]
    r = pd.Series(s).rank().values
    n1, n0 = (y == 1).sum(), (y == 0).sum()
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0) if n1 and n0 else np.nan

def boot_kappa(y, p, n=2000, seed=0):
    rng = np.random.default_rng(seed); k = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y)); k.append(scores(y[i], p[i])["kappa"])
    return np.nanpercentile(k, [2.5, 97.5])

def best_threshold(y, s):
    """seuil maximisant kappa SUR CES POINTS (optimiste : indicatif seulement)."""
    best = (-9, None, 1, np.nan)
    for sign in (1, -1):
        for t in np.unique(s[np.isfinite(s)]):
            sc = scores(y, (sign * s >= sign * t).astype(int))
            if sc["kappa"] > best[0]: best = (sc["kappa"], t, sign, sc["OA"])
    return best

def weighted_stats(y, p, st, W):
    """OA, kappa, F1 ponderes d'un echantillon stratifie (Olofsson et al. 2014).
    y, p : 0/1 ; st : strate (0..H-1) ; W : poids de surface des strates (somme 1)."""
    P = np.zeros((2, 2)); var = 0.0
    for h in range(len(W)):
        m = st == h; nh = int(m.sum())
        if nh == 0: continue
        for r, c in zip(y[m], p[m]): P[r, c] += W[h] / nh
        ph = float((y[m] == p[m]).mean())
        if nh > 1: var += W[h] ** 2 * ph * (1 - ph) / (nh - 1)
    P = P / P.sum(); oa = float(np.trace(P)); se = float(np.sqrt(var))
    pe = float((P.sum(0) * P.sum(1)).sum()); kap = (oa - pe) / (1 - pe) if pe < 1 else np.nan
    pa = P[1, 1] / P[1].sum() if P[1].sum() else np.nan; ua = P[1, 1] / P[:, 1].sum() if P[:, 1].sum() else np.nan
    f1 = 2 * pa * ua / (pa + ua) if pa == pa and ua == ua and pa + ua else np.nan
    return dict(OA_w=oa, OA_w_lo=oa - 1.96 * se, OA_w_hi=oa + 1.96 * se, kappa_w=kap, F1_w=f1, PA_w=pa, UA_w=ua)

DEFAULT_SENSE = {"VIBI": "<="}          # toutes les autres : bati = valeur elevee

def predict(vals, thr, sense):
    return ((vals >= thr) if sense == ">=" else (vals <= thr)).astype(int)

def parse_kv(items):
    out = {}
    for it in items or []:
        k, v = it.split("=", 1); out[k.strip().upper().replace("VRNIR-BI", "VrNIR-BI")] = v.strip().strip("\"'")
    return out

def read_points_csv(path):
    """Lecture tolerante : une virgule dans la DERNIERE colonne (notes) ne decale plus les champs."""
    import csv
    with open(path, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.reader(f))
    head = [h.strip() for h in rows[0]]; n = len(head); data, fixed = [], []
    for i, r in enumerate(rows[1:], start=2):
        if not any(c.strip() for c in r): continue
        if len(r) > n:
            r = r[:n - 1] + [",".join(r[n - 1:])]; fixed.append(i)
        elif len(r) < n:
            r = r + [""] * (n - len(r))
        data.append(r)
    if fixed:
        print(f"[ATTENTION] {path} : ligne(s) {fixed[:15]} avec plus de {n} champs (virgule dans '{head[-1]}') : "
              f"texte regroupe dans '{head[-1]}'. Verifiez que '{head[-1]}' est bien la derniere colonne.")
    d = pd.DataFrame(data, columns=head)
    for c in ("lon", "lat"): d[c] = pd.to_numeric(d[c], errors="coerce")
    d["id"] = d["id"].astype(str).str.strip()
    return d

# ---------------- raster ----------------
def sample(path, lon, lat, scale, offset, win=1):
    import rasterio
    from rasterio.warp import transform
    with rasterio.open(path) as src:
        xs, ys = transform("EPSG:4326", src.crs, list(lon), list(lat))
        arr = src.read(1).astype(np.float32)
        out = []
        for x, y in zip(xs, ys):
            r, c = src.index(x, y); h = win // 2
            if 0 <= r < arr.shape[0] and 0 <= c < arr.shape[1]:
                blk = arr[max(r - h, 0):r + h + 1, max(c - h, 0):c + h + 1]
                out.append(float(np.mean(blk)) * scale + offset)
            else:
                out.append(np.nan)
    return np.array(out)

def find_band(folder, scene, b):
    hits = sorted(glob.glob(os.path.join(folder, f"{scene}*_SR_B{b}.TIF")) + glob.glob(os.path.join(folder, f"{scene}*_SR_B{b}.tif")))
    if not hits: sys.exit(f"[ERREUR] bande B{b} introuvable dans {folder} ({scene}*_SR_B{b}.TIF)")
    return hits[0]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True); ap.add_argument("--first", type=int, default=None, help="n'utiliser que les N premiers points (ex. 100)")
    ap.add_argument("--landsat", required=True); ap.add_argument("--scene", required=True, help="ex. LC09_L2SP_191035_20230104")
    ap.add_argument("--c", type=float, default=0.8); ap.add_argument("--threshold", type=float, required=True, help="seuil NIBI (fixe a l'avance)")
    ap.add_argument("--scale", type=float, default=2.75e-5); ap.add_argument("--offset", type=float, default=-0.2)
    ap.add_argument("--win", type=int, default=1, help="1 = pixel ; 3 = moyenne 3x3 autour du point")
    ap.add_argument("--thr", nargs="*", default=[], metavar="INDICE=SEUIL", help="seuils fixes des autres indices")
    ap.add_argument("--sense", nargs="*", default=[], metavar='INDICE=">="', help="sens du seuil (defaut : bati si >=, sauf VIBI : <=)")
    ap.add_argument("--W", default=None, help="parts de surface des strates SVM (bati,sol nu,vegetation,eau) : OA ponderee")
    ap.add_argument("--key", help="tunis_points_KEY.csv : compare aussi la carte SVM aux etiquettes")
    ap.add_argument("--outdir", default="."); ap.add_argument("--prefix", default="validation_ge")
    a = ap.parse_args()

    d = read_points_csv(a.csv)
    if a.first: d = d.head(a.first)
    d["cls"] = d["label"].map(norm_label)
    n0 = len(d); excl = d.loc[d["cls"].isna(), "id"].tolist(); d = d[d["cls"].notna()].copy()
    print(f"{len(d)} points etiquetes sur {n0} ; exclus : {', '.join(map(str, excl))}")
    print("repartition :", d["cls"].value_counts().to_dict())
    d["y"] = (d["cls"] == "built").astype(int)

    B = {b: sample(find_band(a.landsat, a.scene, b), d.lon, d.lat, a.scale, a.offset, a.win) for b in (2, 4, 5, 6, 7)}
    I, vibi_unstable = indices(B[2], B[4], B[5], B[6], B[7], a.c)
    for k, v in I.items(): d[k] = v
    d["VIBI_denominateur_instable"] = vibi_unstable.astype(int)
    if vibi_unstable[np.isfinite(vibi_unstable.astype(float))].any():
        print(f"[ATTENTION] VIBI : {int(vibi_unstable.sum())} point(s) avec |NDVI+NDBI| < 0,001 (denominateur quasi nul, valeur instable)")
    ok = np.isfinite(d[list(I)].values).all(1)
    if (~ok).any(): print("points hors image / sans donnee (exclus) :", d.loc[~ok, "id"].tolist())
    d = d[ok].copy(); y = d["y"].values

    print(f"\n=== NIBI (c = {a.c}, seuil fixe = {a.threshold}) sur {len(d)} points ===")
    p = (d["NIBI"].values >= a.threshold).astype(int)
    tp, fp, fn, tn = confusion(y, p); s = scores(y, p); lo, hi = boot_kappa(y, p)
    print(f"matrice (lignes = GE, colonnes = NIBI) : bati->[{tp} bati, {fn} non-bati] ; non-bati->[{fp} bati, {tn} non-bati]")
    print(f"OA = {s['OA']:.3f} | kappa = {s['kappa']:.3f} (IC95 % {lo:.2f}-{hi:.2f}) | F1 bati = {s['F1']:.3f} | PA = {s['PA_built']:.3f} | UA = {s['UA_built']:.3f}")
    d["NIBI_pred"] = p
    print("erreurs par classe GE :", d.assign(err=(p != y)).groupby("cls")["err"].agg(["sum", "count"]).rename(columns={"sum": "mal_classes", "count": "n"}).to_dict("index"))

    # ---- precision de CHAQUE indice avec un seuil fixe a l'avance
    thr = {"NIBI": a.threshold}
    for k, v in parse_kv(a.thr).items():
        if k not in I: sys.exit(f"[ERREUR] indice inconnu dans --thr : {k} (indices : {list(I)})")
        thr[k] = float(v)
    sense = {k: DEFAULT_SENSE.get(k, ">=") for k in I}
    for k, v in parse_kv(a.sense).items():
        if k not in I or v not in (">=", "<="): sys.exit(f"[ERREUR] --sense : {k}={v}")
        sense[k] = v
    Wst = None
    if a.W:
        if not a.key: sys.exit("[ERREUR] --W demande --key (classes SVM = strates de chaque point)")
        Wst = np.array([float(x) for x in a.W.split(",")]); Wst = Wst / Wst.sum()
        if len(Wst) != 4: sys.exit("[ERREUR] --W : 4 valeurs (bati, sol nu, vegetation, eau)")
        K0 = pd.read_csv(a.key); K0["id"] = K0["id"].astype(str).str.strip()
        strata = d[["id"]].merge(K0[["id", "map_class"]], on="id", how="left")["map_class"].values
        if np.isnan(strata.astype(float)).any(): sys.exit("[ERREUR] des points n'ont pas de map_class dans --key")
        strata = strata.astype(int) - 1
    acc = []
    for nme in I:
        if nme not in thr: continue
        pi = predict(d[nme].values, thr[nme], sense[nme]); d[nme + "_pred"] = pi
        sc = scores(y, pi); klo, khi = boot_kappa(y, pi)
        row = dict(indice=nme, seuil=thr[nme], sens=sense[nme], OA=sc["OA"], kappa=sc["kappa"], kappa_lo=klo, kappa_hi=khi,
                   F1=sc["F1"], PA_bati=sc["PA_built"], UA_bati=sc["UA_built"], n=len(y))
        if Wst is not None: row.update(weighted_stats(y, pi, strata, Wst))
        acc.append(row)
    A = pd.DataFrame(acc)
    print("\n=== Precision de chaque indice (seuil FIXE a l'avance ; bati vs non-bati) ===")
    cols = ["indice", "seuil", "sens", "OA", "kappa", "kappa_lo", "kappa_hi", "F1", "PA_bati", "UA_bati"]
    if Wst is not None: cols += ["OA_w", "OA_w_lo", "OA_w_hi", "kappa_w", "F1_w"]
    print(A[cols].round(3).to_string(index=False))
    missing = [k for k in I if k not in thr]
    if missing: print(f"(pas de seuil donne pour {missing} : AUC et meilleur seuil ci-dessous seulement ; ajoutez --thr)")

    rows = []
    for nme in I:
        k, t, sg, oa_b = best_threshold(y, d[nme].values)
        rows.append(dict(indice=nme, AUC=auc(y, d[nme].values),
                         kappa_meilleur_seuil=k, OA_meilleur_seuil=oa_b, seuil=t, sens=">=" if sg == 1 else "<="))
    R = pd.DataFrame(rows); R["AUC_oriente"] = R["AUC"].apply(lambda x: max(x, 1 - x))
    print("\n=== Comparaison des indices (AUC sans seuil ; kappa au meilleur seuil = optimiste, indicatif) ===")
    print(R.round(3).to_string(index=False))

    if a.key:
        K = pd.read_csv(a.key); m = d.merge(K[["id", "map_class"]], on="id", how="left")
        pm = (m["map_class"] == 1).astype(int).values
        sk = scores(y, pm); print(f"\n=== Carte SVM (classe 1 = bati) vs GE : OA = {sk['OA']:.3f} | kappa = {sk['kappa']:.3f} | F1 = {sk['F1']:.3f} ===")
        d["SVM_class"] = m["map_class"].values

    os.makedirs(a.outdir, exist_ok=True)
    d.drop(columns=["y"]).to_csv(os.path.join(a.outdir, f"{a.prefix}_points.csv"), index=False)
    R.to_csv(os.path.join(a.outdir, f"{a.prefix}_indices.csv"), index=False)
    A.to_csv(os.path.join(a.outdir, f"{a.prefix}_precision_indices.csv"), index=False)
    err = d[p != y][["id", "cls", "NIBI", "notes"]]
    err.to_csv(os.path.join(a.outdir, f"{a.prefix}_erreurs_NIBI.csv"), index=False)
    print(f"\nFichiers : {a.prefix}_points.csv, {a.prefix}_indices.csv, {a.prefix}_precision_indices.csv, {a.prefix}_erreurs_NIBI.csv dans {os.path.abspath(a.outdir)}")
    print("NB : l'echantillon est STRATIFIE (classes sur-representees) : l'OA non ponderee ne vaut que pour cet echantillon ; "
          "donnez --W (et --key) pour l'OA ponderee par la surface, et rapportez aussi PA/UA et kappa.")

if __name__ == "__main__":
    main()