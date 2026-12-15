#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
unet_supplement.py -- petit U-Net (PyTorch) pour le MATERIEL SUPPLEMENTAIRE : une figure + un tableau.

Principe (meme protocole que les indices, pour que la comparaison soit honnete) :
  - entree : les 5 bandes Landsat 9 en reflectance (B2, B4, B5, B6, B7), a 30 m, standardisees par scene ;
  - cible  : la carte binaire SVM Sentinel-2 ramenee sur la grille 30 m (comme dans plot_binary_maps.py) ;
  - validation croisee par blocs spatiaux 3x3 (comme les seuils des indices) : pour chaque bloc, le reseau est
    entraine sur les 8 autres blocs (la perte ignore les pixels du bloc teste), puis predit le bloc teste ;
  - metriques kappa / OA / F1 calculees sur l'ensemble des blocs tests, puis comparees a NIBI (CSV de compare).
Le U-Net n'est PAS un resultat de l'article : il illustre seulement ce qu'un classifieur appris atteint sur la meme reference.

Sorties (dans --outdir) : unet_metrics.csv, Table_S_unet.tex, Figure_S_unet.png/.pdf, unet_pred_<site>.npy

Usage :
  python unet_supplement.py --base E:\\nibi --cmp E:\\nibi\\compare_utm\\compare_indices_vs_svm.csv --window tunis=shapefile_utm --outdir E:\\nibi\\figS
  python unet_supplement.py --selftest          (sans torch : essai a blanc du pipeline, sans U-Net)
Options : --epochs 20  --patch 64  --base-filters 16  --seed 0  --max-folds N (essai rapide)  --device cpu|cuda
"""
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")   # evite OMP Error #15 (libiomp5md.dll) sous Anaconda/Windows
import argparse, sys, time
import numpy as np
import pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
import nibi_pipeline as P

NAMES = {"tunis": "Tunis", "phoenix": "Phoenix", "moscow": "Moscow"}
BANDS = ("B2", "B4", "B5", "B6", "B7")


# ------------------------------------------------------------------ U-Net
def build_unet(n_in, base):
    import torch.nn as nn
    def blk(i, o):
        return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                             nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True))
    class UNet(nn.Module):
        def __init__(s):
            super().__init__()
            b = base
            s.e1, s.e2, s.e3, s.mid = blk(n_in, b), blk(b, 2 * b), blk(2 * b, 4 * b), blk(4 * b, 8 * b)
            s.pool = nn.MaxPool2d(2)
            s.u3, s.d3 = nn.ConvTranspose2d(8 * b, 4 * b, 2, 2), blk(8 * b, 4 * b)
            s.u2, s.d2 = nn.ConvTranspose2d(4 * b, 2 * b, 2, 2), blk(4 * b, 2 * b)
            s.u1, s.d1 = nn.ConvTranspose2d(2 * b, b, 2, 2), blk(2 * b, b)
            s.out = nn.Conv2d(b, 1, 1)
        def forward(s, x):
            import torch
            e1 = s.e1(x); e2 = s.e2(s.pool(e1)); e3 = s.e3(s.pool(e2)); m = s.mid(s.pool(e3))
            d3 = s.d3(torch.cat([s.u3(m), e3], 1)); d2 = s.d2(torch.cat([s.u2(d3), e2], 1))
            d1 = s.d1(torch.cat([s.u1(d2), e1], 1))
            return s.out(d1)[:, 0]
    return UNet()


def unet_fold(X, y, train_mask, predict_mask_shape, a, rng_seed):
    """Entraine sur train_mask, renvoie la proba sur toute l'image (H,W)."""
    import torch
    torch.manual_seed(rng_seed); rng = np.random.default_rng(rng_seed)
    dev = torch.device(a.device if (a.device != "cuda" or torch.cuda.is_available()) else "cpu")
    C, H, W = X.shape
    net = build_unet(C, a.base_filters).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    ps = a.patch; Xt = torch.from_numpy(X); yt = torch.from_numpy(np.nan_to_num(y).astype(np.float32))
    mt = torch.from_numpy(train_mask.astype(np.float32))
    steps = 40
    for ep in range(a.epochs):
        net.train(); tot = 0.0
        for _ in range(steps):
            xb, yb, mb = [], [], []
            tries = 0
            while len(xb) < 16 and tries < 400:
                tries += 1
                i, j = rng.integers(0, max(H - ps, 1)), rng.integers(0, max(W - ps, 1))
                m = mt[i:i + ps, j:j + ps]
                if m.sum() < 0.2 * ps * ps: continue
                x, t = Xt[:, i:i + ps, j:j + ps], yt[i:i + ps, j:j + ps]
                k = int(rng.integers(0, 4)); x, t, m = (torch.rot90(z, k, (-2, -1)) for z in (x, t, m))
                if rng.random() < 0.5: x, t, m = (torch.flip(z, (-1,)) for z in (x, t, m))
                xb.append(x); yb.append(t); mb.append(m)
            if not xb: raise RuntimeError("aucune tuile d'entrainement (bloc trop petit ou masque vide)")
            xb, yb, mb = (torch.stack(z).to(dev) for z in (xb, yb, mb))
            lo = net(xb)
            l = torch.nn.functional.binary_cross_entropy_with_logits(lo, yb, reduction="none")
            loss = (l * mb).sum() / mb.sum().clamp(min=1)
            opt.zero_grad(); loss.backward(); opt.step(); tot += float(loss.detach())
        if (ep + 1) % 5 == 0 or ep == 0: print(f"      epoch {ep + 1:3d}/{a.epochs}  loss {tot / steps:.4f}", flush=True)
    net.eval()
    ph, pw = (-H) % 8, (-W) % 8
    xin = torch.nn.functional.pad(Xt[None], (0, pw, 0, ph), mode="reflect").to(dev)
    with torch.no_grad(): pr = torch.sigmoid(net(xin))[0, :H, :W].cpu().numpy()
    return pr


def dryrun_fold(X_, y, train_mask, shape, a, seed):
    """SANS torch (selftest uniquement) : seuil sur la 1re bande, juste pour tester le pipeline."""
    s = X_[2]; t = 0.5 * (np.nanmean(s[train_mask & (y == 1)]) + np.nanmean(s[train_mask & (y == 0)]))
    return (s < t).astype(np.float32) if np.nanmean(s[train_mask & (y == 1)]) < t else (s > t).astype(np.float32)


# ------------------------------------------------------------------ donnees
def load_sites(a):
    data = {}
    kv = lambda L: {k.lower(): v for k, v in (x.split("=", 1) for x in L)}
    wc, sc = kv(a.window), kv(a.scene)
    if a.selftest:
        for nm, sd, ar in (("tunis", 1, False), ("phoenix", 2, True), ("moscow", 3, False)):
            r, ref, _ = P.synthetic(sd, ar); data[nm] = (r, ref)
        return data
    import rasterio
    from compare_indices_vs_svm import make_binary_classes
    os.makedirs(a.outdir, exist_ok=True)
    for s in a.sites:
        f = P.find_landsat(a.base, s, wc.get(s.lower()), sc.get(s.lower()))
        cp = P.svm_classes_path(f["folder"], s)
        if cp is None: print(f"[ERREUR] {s} : svm_{s}_classes.tif introuvable"); continue
        bp = make_binary_classes(cp, os.path.join(a.outdir, f"{s}_ref_binary.tif"), [1], 0)
        r, tr, crs = P.read_site(f, a.scale, a.offset, a.c)
        ref, _ = P.ref_on_grid(bp, r["B4"].shape, tr, crs)
        ref = np.where(np.isfinite(r["B4"]), ref, np.nan)         # reference limitee a la fenetre
        print(f"{s} : scene {f['date']} ; fenetre {f['window']} ; {int(np.isfinite(ref).sum())} px de reference")
        data[s] = (r, ref)
    return data


def run_site(site, r, ref, a):
    global X
    valid = np.isfinite(ref) & np.all([np.isfinite(r[b]) for b in BANDS], axis=0)
    st = np.stack([r[b] for b in BANDS]).astype(np.float32)
    mu = np.array([np.nanmean(st[k][valid]) for k in range(len(BANDS))], np.float32)
    sd = np.array([np.nanstd(st[k][valid]) + 1e-6 for k in range(len(BANDS))], np.float32)
    X = np.nan_to_num((st - mu[:, None, None]) / sd[:, None, None]).astype(np.float32)
    y = np.where(valid, ref, np.nan)
    folds = P.block_folds(ref.shape, 3, 3)
    pred = np.full(ref.shape, np.nan, np.float32)
    ks = [k for k in range(9) if (valid & (folds == k)).sum() > 50]
    if a.max_folds: ks = ks[:a.max_folds]
    npy = os.path.join(a.outdir, f"unet_pred_{site}.npy")
    if a.reuse and os.path.isfile(npy):
        old = np.load(npy)
        if old.shape == ref.shape:
            print(f"  {site} : predictions relues dans {npy} (pas de nouvel entrainement)")
            pred, ks = old, []
        else:
            print(f"  {site} : {npy} a une autre taille ({old.shape} / {ref.shape}) -> reentrainement")
    for n, k in enumerate(ks):
        t0 = time.time(); print(f"  {site} : bloc test {k} ({n + 1}/{len(ks)})", flush=True)
        train = valid & (folds != k)
        fn = dryrun_fold if a.selftest and not has_torch() else unet_fold
        pr = fn(X, y, train, ref.shape, a, a.seed + k)
        te = valid & (folds == k); pred[te] = pr[te]
        print(f"    {time.time() - t0:.0f} s", flush=True)
    ok = np.isfinite(pred) & valid
    oa, kap, f1 = P.kappa_oa_f1(ref[ok] == 1, pred[ok] >= 0.5)
    return pred, dict(site=site, n_px=int(ok.sum()), kappa=kap, oa=oa, f1=f1)


def has_torch():
    try:
        import torch  # noqa
        return True
    except Exception:
        return False


# ------------------------------------------------------------------ sorties
def figure(res, data, out, dpi, nibi_thr=None, c=0.8):
    grey = (0.88, 0.88, 0.88)
    cols = ListedColormap([grey, "white", "#B2182B", "#F39C12", "#2166AC"])
    cm = ListedColormap(["white", "black"]); cm.set_bad(grey)
    sites = [s for s in ("tunis", "phoenix", "moscow") if s in res]
    fig, axs = plt.subplots(len(sites), 4, figsize=(12.5, 3.1 * len(sites)), squeeze=False)
    for i, s in enumerate(sites):
        r, ref = data[s]; pred, m = res[s]
        ok = np.isfinite(pred) & np.isfinite(ref)
        ys, xs = np.where(ok); sl = (slice(max(ys.min() - 2, 0), ys.max() + 3), slice(max(xs.min() - 2, 0), xs.max() + 3))
        pb = np.where(ok, (pred >= 0.5).astype(float), np.nan)
        cu = np.zeros(ref.shape, np.uint8)   # (ne pas nommer 'c' : ecrasait la constante c de NIBI)
        p, y = pb[ok] == 1, ref[ok] == 1
        cu[ok] = np.where(p & y, 2, np.where(p & ~y, 3, np.where(~p & y, 4, 1)))
        axs[i, 0].imshow(np.ma.masked_invalid(np.where(ok, ref, np.nan)[sl]), cmap=cm, vmin=0, vmax=1, interpolation="nearest")
        axs[i, 1].imshow(np.ma.masked_invalid(pb[sl]), cmap=cm, vmin=0, vmax=1, interpolation="nearest")
        axs[i, 2].imshow(cu[sl], cmap=cols, vmin=0, vmax=4, interpolation="nearest")
        axs[i, 0].set_ylabel(NAMES.get(s, s), fontsize=10)
        # NIBI (seuil du CSV de compare) sur les memes pixels
        t_nibi = (nibi_thr or {}).get(s)
        if t_nibi is not None:
            v = P.compute_indices(r, c)["NIBI"]
            pn = np.where(ok & np.isfinite(v), (v >= t_nibi[0]) if t_nibi[1] == "+" else (v <= t_nibi[0]), np.nan)
            okn = np.isfinite(pn) & np.isfinite(ref)
            cn = np.zeros(ref.shape, np.uint8); pp, yy = pn[okn] == 1, ref[okn] == 1
            cn[okn] = np.where(pp & yy, 2, np.where(pp & ~yy, 3, np.where(~pp & yy, 4, 1)))
            axs[i, 3].imshow(cn[sl], cmap=cols, vmin=0, vmax=4, interpolation="nearest")
            kn = P.kappa_oa_f1(yy, pp)
            axs[i, 3].set_xlabel(f"kappa = {kn[1]:.2f}, F1 = {kn[2]:.2f}", fontsize=9)
        else:
            axs[i, 3].axis("off")
        if i == 0:
            for ax, t in zip(axs[0], ("Reference (SVM Sentinel-2)", "U-Net (held-out blocks)", "Agreement: U-Net",
                                      f"Agreement: NIBI")): ax.set_title(t, fontsize=9.5)
        axs[i, 1].set_xlabel(f"kappa = {m['kappa']:.2f}, F1 = {m['f1']:.2f}", fontsize=9)
    for ax in axs.ravel():
        ax.set_xticks([]); ax.set_yticks([])
    h = [Patch(fc="#B2182B", label="built-up detected"), Patch(fc="#F39C12", label="false alarm"),
         Patch(fc="#2166AC", label="built-up missed"), Patch(fc="white", ec="k", label="non-built-up correct"),
         Patch(fc=grey, label="no data")]
    fig.legend(handles=h, loc="lower center", ncol=5, fontsize=8.5, frameon=False)
    fig.subplots_adjust(left=0.04, right=0.98, top=0.95, bottom=0.07, hspace=0.12, wspace=0.05)
    for e in ("png", "pdf"): fig.savefig(os.path.join(out, f"Figure_S_unet.{e}"), dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def _col(df, key):
    """Premiere colonne dont le nom (sans _ ni casse) commence par key (kappa, f1...)."""
    for c in df.columns:
        if str(c).lower().replace("_", "").startswith(key):
            return c
    return None


def table(rows, cmp, out):
    df = pd.DataFrame(rows)
    if cmp is not None:
        sub = cmp[cmp["index"] == "NIBI"]
        n = sub.set_index(sub.site.str.lower())
        ck, cf = _col(n, "kappa"), _col(n, "f1")
        print("Colonnes utilisees pour NIBI : kappa =", ck, "| F1 =", cf)
        df["kappa_NIBI"] = [n.loc[s, ck] if (ck and s in n.index) else np.nan for s in df.site]
        df["f1_NIBI"] = [n.loc[s, cf] if (cf and s in n.index) else np.nan for s in df.site]
    df.to_csv(os.path.join(out, "unet_metrics.csv"), index=False)
    L = ["\\begin{table}[htbp]", "\\centering",
         "\\caption{U-Net trained on the five Landsat~9 bands and evaluated on held-out spatial blocks ($3{\\times}3$), against the Sentinel-2 SVM reference. NIBI: threshold learned with the same blocks.}",
         "\\begin{tabular}{lrcccc}", "\\hline",
         "Site & Pixels & $\\kappa$ U-Net & F1 U-Net & $\\kappa$ NIBI & F1 NIBI \\\\", "\\hline"]
    for _, r in df.iterrows():
        kn = f"{r.kappa_NIBI:.2f}" if "kappa_NIBI" in df and np.isfinite(r.kappa_NIBI) else "--"
        fn = f"{r.f1_NIBI:.2f}" if "f1_NIBI" in df and np.isfinite(r.f1_NIBI) else "--"
        L.append(f"{NAMES.get(r.site, r.site)} & {r.n_px:,} & {r.kappa:.2f} & {r.f1:.2f} & {kn} & {fn} \\\\".replace(",", "\\,"))
    L += ["\\hline", "\\end{tabular}", "\\end{table}"]
    open(os.path.join(out, "Table_S_unet.tex"), "w").write("\n".join(L) + "\n")
    print(df.to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=os.path.dirname(os.path.abspath(__file__)))
    ap.add_argument("--cmp"); ap.add_argument("--sites", nargs="*", default=["tunis", "phoenix", "moscow"])
    ap.add_argument("--window", nargs="*", default=[]); ap.add_argument("--scene", nargs="*", default=[])
    ap.add_argument("--c", type=float, default=0.8); ap.add_argument("--scale", type=float, default=2.75e-05)
    ap.add_argument("--offset", type=float, default=-0.2)
    ap.add_argument("--epochs", type=int, default=20); ap.add_argument("--patch", type=int, default=64)
    ap.add_argument("--base-filters", dest="base_filters", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--max-folds", dest="max_folds", type=int, default=0)
    ap.add_argument("--device", default="cpu"); ap.add_argument("--dpi", type=int, default=300)
    ap.add_argument("--reuse", action="store_true", help="relit unet_pred_<site>.npy deja calcule (aucun entrainement)")
    ap.add_argument("--outdir", default=None); ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    a.outdir = a.outdir or os.path.join(a.base, "figS"); os.makedirs(a.outdir, exist_ok=True)
    if a.selftest:
        a.epochs, a.patch = 2, 32
        print("SELFTEST : donnees synthetiques" + ("" if has_torch() else " ; torch absent -> essai a blanc SANS U-Net (chiffres sans valeur)"))
    elif not has_torch():
        sys.exit("[ERREUR] torch n'est pas installe (voir les commandes d'installation).")
    cmp = None
    if a.cmp and not a.selftest:
        cmp = pd.read_csv(a.cmp); cmp = cmp[cmp.site.str.lower() != "mean"]
    data = load_sites(a); res, rows = {}, []
    for s, (r, ref) in data.items():
        pred, m = run_site(s, r, ref, a); res[s] = (pred, m); rows.append(m)
        np.save(os.path.join(a.outdir, f"unet_pred_{s}.npy"), pred)
    nthr = {}
    if cmp is not None:
        sub = cmp[cmp["index"] == "NIBI"]
        for _, r_ in sub.iterrows(): nthr[str(r_["site"]).lower()] = (float(r_["threshold"]), r_["polarity"])
    elif a.selftest:
        nthr = {s: (0.5 * (np.nanmin(P.compute_indices(d[0], a.c)["NIBI"]) + np.nanmax(P.compute_indices(d[0], a.c)["NIBI"])), "+") for s, d in data.items()}
    figure(res, data, a.outdir, a.dpi, nthr, a.c); table(rows, cmp, a.outdir)
    print(f"[ok] Figure_S_unet.png/.pdf, Table_S_unet.tex, unet_metrics.csv -> {a.outdir}")


if __name__ == "__main__":
    main()