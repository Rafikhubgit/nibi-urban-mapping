#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
figure_indices_maps_histograms.py  --  Anaconda (Windows) ou Termux

Pour CHAQUE ville (Tunis, Phoenix, Moscou) une figure : les cartes des 5 indices cote a cote
(NIBI, MDBI, NDBI, VrNIR-BI, VIBI ; palette RdYlGn_r, etirement percentiles 2-98, contours des ROI) et,
juste au-dessous, l'histogramme de chaque indice (classes des ROI en barres, image en trait noir,
seuil en tirets).

  - Tunis est decoupee par shapefile_utm.shp ; Phoenix / Moscou par leur rectangle rec_<site>*.shp
    (surcharge : --window site=chemin.shp).
  - Les histogrammes sont calcules sur l'image AFFICHEE (interieur de la fenetre) ; les ROI en entier.
  - Pour VIBI le bati donne des valeurs BASSES : sa palette est inversee pour que le bati reste en rouge.
  - Seuils : --thr site:INDICE=valeur[:le]  (:le = bati = valeurs <= seuil). NIBI : seuils optimises par
    defaut (Tunis 0.125, Phoenix 0.185, Moscou 0.050). Pour les autres indices, donnez les seuils issus de
    nibi_pipeline (evaluate) ; sinon --auto_thr calcule un seuil maximisant kappa SUR LES PIXELS DES ROI
    (bati vs reste ; optimiste, marque d'une * ; a ne pas confondre avec le seuil supervise de l'article).

Fichiers voisins : nibi_termux.py, separability_msdi_jm.py (formules des indices).
    python figure_indices_maps_histograms.py --base E:\\nibi --out D:\\figs_nibi ^
        --thr tunis:NIBI=0.125 phoenix:NIBI=0.185 moscow:NIBI=0.050 --auto_thr
"""
import os, sys, glob, argparse
import numpy as np


def _prescan(flag):
    for i, t in enumerate(sys.argv):
        if t == flag and i + 1 < len(sys.argv):
            return sys.argv[i + 1]
        if t.startswith(flag + '='):
            return t.split('=', 1)[1]
if _prescan('--base'): os.environ['NIBI_BASE'] = _prescan('--base')
if _prescan('--out'): os.environ['NIBI_OUT'] = _prescan('--out')

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from matplotlib import cm as mcm
from matplotlib.colors import Normalize

import nibi_termux as nt
from separability_msdi_jm import indices

INDS = ['NIBI', 'MDBI', 'NDBI', 'VrNIR-BI', 'VIBI']
SENSE = {'NIBI': 'ge', 'MDBI': 'ge', 'NDBI': 'ge', 'VrNIR-BI': 'ge', 'VIBI': 'le'}   # sens du bati
DEF_THR = {('tun', 'NIBI'): 0.125, ('pho', 'NIBI'): 0.185, ('mos', 'NIBI'): 0.050}
FONT, W_IN, DPI, CMAP = 7, 10.4, 300, 'RdYlGn_r'
FORMATS = ('png', 'pdf', 'tif')
ORDER = nt.DRAW_ORDER
COL = nt.COLORS
GREY = '#444444'


# ------------------------------------------------------------------ lecture
def find_window(base, key, override):
    if key in override:
        return override[key]
    root = os.path.join(base, key)
    pats = ['shapefile_utm*.shp'] if key.startswith('tun') else [f'rec_{key}*.shp', 'rec_*.shp']
    for p in pats:
        hits = sorted(glob.glob(os.path.join(root, '**', p), recursive=True))
        if hits:
            return hits[0]
    return None


def load_site(site, override, c):
    import rasterio
    from rasterio.features import rasterize, bounds as gbounds
    import rasterio.windows as rw
    key = site['folders'][0]
    root = nt.find_child(nt.BASE_DIR, site['folders'])
    landsat = nt.find_child(root, nt.LANDSAT_NAMES); roi_dir = nt.find_child(root, nt.ROI_NAMES)
    bands = nt.find_band_files(landsat)
    sensor, date = nt.parse_scene(bands[2])
    with rasterio.open(os.path.join(landsat, bands[2])) as src:
        crs = src.crs
    win = find_window(nt.BASE_DIR, key, override)
    if win is None:
        raise RuntimeError(f"fenetre introuvable pour {site['name']} (utilisez --window {key}=chemin.shp)")
    print(f"  {site['name']} : fenetre = {win}")
    gw = nt.read_polygons(win, site['crs'], crs)
    rois = {cl: nt.read_polygons(shp, site['crs'], crs) for cl, shp in nt.discover_shapefiles(roi_dir).items()}
    allg = gw + [g for gs in rois.values() for g in gs]
    bb = np.array([gbounds(g) for g in allg])
    x0, y0, x1, y1 = bb[:, 0].min(), bb[:, 1].min(), bb[:, 2].max(), bb[:, 3].max()
    B, tr = {}, None
    for b in (2, 4, 5, 6, 7):
        with rasterio.open(os.path.join(landsat, bands[b])) as src:
            w = rw.from_bounds(x0, y0, x1, y1, src.transform).round_offsets().round_lengths()
            arr = src.read(1, window=w); tr = src.window_transform(w)
        arr = arr.astype(np.float32); arr[arr == 0] = np.nan
        B[b] = np.maximum(arr * nt.SCALE + nt.OFFSET, 1e-4)
    shape = B[2].shape
    I = indices(B, c)
    wm = rasterize([(g, 1) for g in gw], out_shape=shape, transform=tr, fill=0, dtype='uint8',
                   all_touched=True).astype(bool)
    rm = {cl: rasterize([(g, 1) for g in gs], out_shape=shape, transform=tr, fill=0, dtype='uint8',
                        all_touched=True).astype(bool) for cl, gs in rois.items() if gs}
    rr, cc = np.where(wm)
    r0, r1, c0, c1 = rr.min(), rr.max() + 1, cc.min(), cc.max() + 1
    sl = (slice(r0, r1), slice(c0, c1))
    left, top = tr * (c0, r0); right, bottom = tr * (c1, r1)
    disp, vals, hist_img, roi_vals = {}, {}, {}, {}
    for k in INDS:
        v = I[k]
        disp[k] = np.where(wm, v, np.nan)[sl]
        fin = np.isfinite(v)
        hist_img[k] = v[wm & fin]
        roi_vals[k] = {cl: v[m & fin] for cl, m in rm.items()}
    return dict(name=site['name'], key=key[:3], sensor=sensor, date=date, disp=disp, img=hist_img,
                roi=roi_vals, roi_masks={cl: m[sl] for cl, m in rm.items()},
                extent=(left, right, bottom, top), px=abs(tr.a))


# ------------------------------------------------------------------ seuils
def auto_threshold(rv, sense):
    """seuil maximisant kappa, bati vs reste, sur les pixels des ROI (optimiste)."""
    pos = rv.get('Built-up'); neg = np.concatenate([v for k, v in rv.items() if k != 'Built-up'])
    if pos is None or not len(pos) or not len(neg):
        return None
    x = np.concatenate([pos, neg]); y = np.r_[np.ones(len(pos), bool), np.zeros(len(neg), bool)]
    best, bt = -9, None
    for t in np.unique(np.percentile(x, np.arange(1, 100))):
        p = x >= t if sense == 'ge' else x <= t
        tp, fp = (p & y).sum(), (p & ~y).sum(); fn, tn = (~p & y).sum(), (~p & ~y).sum()
        n = tp + fp + fn + tn; po = (tp + tn) / n
        pe = ((tp + fp) * (tp + fn) + (fn + tn) * (fp + tn)) / n ** 2
        k = (po - pe) / (1 - pe) if pe < 1 else 0
        if k > best:
            best, bt = k, float(t)
    return bt


# ------------------------------------------------------------------ dessin
def hist_pair(d, k, xlim, nb=70):
    edges = np.linspace(xlim[0], xlim[1], nb + 1)
    out = {}
    for cl in ORDER:
        v = d['roi'][k].get(cl)
        if v is not None and len(v):
            h, _ = np.histogram(v, bins=edges); out[cl] = h / max(h.max(), 1)
    h, _ = np.histogram(d['img'][k], bins=edges); out['_img'] = h / max(h.max(), 1)
    return edges, out


def draw_city(d, thr, auto_flags, path_noext, width=W_IN):
    plt.rcParams.update({'font.size': FONT, 'axes.linewidth': 0.6})
    n = len(INDS)
    ML, MR, G = 0.45, 0.10, 0.14
    cw = (width - ML - MR - G * (n - 1)) / n
    e = d['extent']; asp = (e[3] - e[2]) / (e[1] - e[0])
    mh = min(cw * asp, cw * 1.5)
    mw = mh / asp if mh < cw * asp else cw
    TT, CB, HG, XL, LEG = 0.80, 0.42, 0.10, 0.32, 0.45
    hh = cw * 0.95
    H = TT + mh + CB + HG + hh + XL + LEG
    fig = plt.figure(figsize=(width, H), facecolor='white')
    fx, fy = (lambda v: v / width), (lambda v: v / H)
    y_map = LEG + XL + hh + HG + CB
    y_hist = LEG + XL
    fig.text(ML / width, 1 - 0.08 / H, d['name'], fontsize=FONT + 3, fontweight='bold', va='top')
    fig.text(ML / width, 1 - 0.30 / H, ", ".join(t for t in (d['sensor'], d['date']) if t), fontsize=FONT - 0.5,
             color=GREY, va='top')
    letters = 'abcdefghij'
    for i, k in enumerate(INDS):
        x = ML + i * (cw + G)
        v = d['disp'][k]; fin = v[np.isfinite(v)]
        lo, hi = np.percentile(fin, [2, 98])
        cmap = CMAP if SENSE[k] == 'ge' else CMAP.replace('_r', '') if CMAP.endswith('_r') else CMAP + '_r'
        axm = fig.add_axes([fx(x + (cw - mw) / 2), fy(y_map), fx(mw), fy(mh)])
        axm.imshow(v, cmap=cmap, vmin=lo, vmax=hi, extent=e, interpolation='nearest', aspect='equal')
        for cl in ORDER:
            m = d['roi_masks'].get(cl)
            if m is not None and m.any():
                axm.contour(np.linspace(e[0], e[1], m.shape[1]), np.linspace(e[3], e[2], m.shape[0]),
                            m.astype(float), levels=[0.5], colors=[COL[cl]], linewidths=0.6)
        axm.set_xticks([]); axm.set_yticks([])
        for sp in axm.spines.values():
            sp.set_edgecolor('#666666'); sp.set_linewidth(0.6)
        L = 2000.0 if (e[1] - e[0]) > 6000 else 1000.0               # barre d'echelle
        bx, by = e[0] + 0.05 * (e[1] - e[0]), e[2] + 0.04 * (e[3] - e[2])
        axm.plot([bx, bx + L], [by, by], color='black', lw=1.6, solid_capstyle='butt', zorder=9)
        axm.text(bx + L / 2, by + 0.015 * (e[3] - e[2]), f"{int(L/1000)} km", ha='center', va='bottom',
                 fontsize=FONT - 2, bbox=dict(fc='white', ec='none', alpha=0.7, pad=0.6), zorder=10)
        fig.text(fx(x + cw / 2), fy(y_map + mh + 0.07), f"({letters[i]}) {k}", ha='center', va='bottom',
                 fontsize=FONT + 0.5, fontweight='bold')
        cax = fig.add_axes([fx(x + cw * 0.12), fy(y_map - 0.22), fx(cw * 0.76), fy(0.07)])
        cb = fig.colorbar(mcm.ScalarMappable(norm=Normalize(lo, hi), cmap=cmap), cax=cax, orientation='horizontal')
        cb.set_ticks([lo, hi]); cb.ax.set_xticklabels([f"{lo:.2f}", f"{hi:.2f}"])
        cb.ax.tick_params(labelsize=FONT - 2, length=1.5, width=0.4, pad=1); cb.outline.set_linewidth(0.4)
        # histogramme
        a, b = np.percentile(d['img'][k], [0.5, 99.5])
        for v_ in d['roi'][k].values():
            if len(v_): a, b = min(a, np.percentile(v_, 0.5)), max(b, np.percentile(v_, 99.5))
        pad = 0.04 * (b - a); xlim = (a - pad, b + pad)
        edges, hs = hist_pair(d, k, xlim)
        axh = fig.add_axes([fx(x), fy(y_hist), fx(cw), fy(hh)])
        wbin = edges[1] - edges[0]
        for cl in ORDER:
            if cl in hs:
                axh.bar(edges[:-1], hs[cl], width=wbin, align='edge', color=COL[cl], alpha=0.55,
                        edgecolor=COL[cl], linewidth=0.3, zorder=2)
        axh.step(edges, np.append(hs['_img'], hs['_img'][-1]), where='post', color='black', lw=0.9, zorder=10)
        t = thr.get(k)
        if t is not None:
            axh.axvline(t, color='black', ls='--', lw=0.9, zorder=11)
            axh.text(0.97, 0.965, f"thr = {t:.3f}" + ("*" if auto_flags.get(k) else ""), transform=axh.transAxes,
                     ha='right', va='top', fontsize=FONT - 1.5, fontweight='bold', zorder=12,
                     bbox=dict(boxstyle='round,pad=0.2', fc='white', ec='none', alpha=0.9))
        axh.set_xlim(*xlim); axh.set_ylim(0, 1.08)
        axh.grid(True, alpha=0.3, ls='--', lw=0.4)
        axh.set_xlabel(k, fontsize=FONT - 0.5, labelpad=1.5)
        axh.tick_params(length=2, width=0.5, labelsize=FONT - 1.8, pad=1.5, colors=GREY)
        for sp in axh.spines.values():
            sp.set_edgecolor('#666666'); sp.set_linewidth(0.6)
        if i == 0:
            axh.set_ylabel('Relative frequency', fontsize=FONT - 1, labelpad=2)
        else:
            axh.set_yticklabels([])
        axh.text(0.04, 0.96, f"({letters[n + i]})", transform=axh.transAxes, ha='left', va='top',
                 fontsize=FONT, fontweight='bold', zorder=20,
                 bbox=dict(boxstyle='round,pad=0.2', fc='white', ec='#666666', lw=0.5))
    kw = dict(frameon=False, fontsize=FONT - 0.8, handlelength=1.5, labelspacing=0.3)
    yl = (LEG * 0.5) / H
    h1 = [Patch(fc=COL[c], ec=COL[c], alpha=0.6, label=c) for c in ORDER if c in d['roi_masks']]
    fig.add_artist(fig.legend(handles=h1, loc='center left', bbox_to_anchor=(0.03, yl), ncol=len(h1), **kw))
    h2 = [Line2D([], [], color='black', lw=1, label='Index image (window)'),
          Line2D([], [], color='black', lw=0.9, ls='--', label='Threshold (built-up)')]
    fig.legend(handles=h2, loc='center right', bbox_to_anchor=(0.99, yl), ncol=2, **kw)
    for ext in FORMATS:
        p = f"{path_noext}.{ext}"
        try:
            fig.savefig(p, dpi=DPI, facecolor='white')
        except OSError:
            p = os.path.join(os.path.expanduser('~'), os.path.basename(p)); fig.savefig(p, dpi=DPI, facecolor='white')
        except Exception as ex:
            print(f"  ERREUR format {ext} : {ex}"); continue
        print(f"Figure enregistree : {p}")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--base'); ap.add_argument('--out')
    ap.add_argument('--sites', nargs='+', default=['tunis', 'phoenix', 'moscow'])
    ap.add_argument('--c', type=float, default=nt.C_VALUE)
    ap.add_argument('--window', nargs='*', default=[], help='site=chemin.shp')
    ap.add_argument('--thr', nargs='*', default=[], help='site:INDICE=valeur[:le]  ex. tunis:MDBI=-0.45')
    ap.add_argument('--auto_thr', action='store_true', help='seuils manquants = kappa max sur pixels des ROI (marques *)')
    ap.add_argument('--width_in', type=float, default=W_IN)
    a = ap.parse_args()
    out_dir = a.out or nt.OUTPUT_DIR
    os.makedirs(out_dir, exist_ok=True)
    override = {kv.split('=')[0].lower(): kv.split('=', 1)[1] for kv in a.window}
    user = {}
    for t in a.thr:
        site, rest = t.split(':', 1); ind, val = rest.split('=', 1)
        sense = None
        if val.endswith(':le'): val, sense = val[:-3], 'le'
        if val.endswith(':ge'): val, sense = val[:-3], 'ge'
        user[(site.lower()[:3], ind)] = float(val)
        if sense: SENSE[ind] = sense
    for site in nt.SITES:
        if site['folders'][0] not in [s.lower() for s in a.sites] and site['name'].lower() not in [s.lower() for s in a.sites]:
            continue
        print("\n" + "=" * 50 + f"\n{site['name']}\n" + "=" * 50)
        try:
            d = load_site(site, override, a.c)
        except Exception as ex:
            print(f"  ERREUR {site['name']} : {type(ex).__name__}: {ex}"); continue
        thr, flags = {}, {}
        for k in INDS:
            t = user.get((d['key'], k), DEF_THR.get((d['key'], k)))
            if t is None and a.auto_thr:
                t = auto_threshold(d['roi'][k], SENSE[k]); flags[k] = True
            if t is not None: thr[k] = t
            print(f"  {k:9s} seuil = {thr.get(k)}{'  (auto, ROI)' if flags.get(k) else ''}")
        draw_city(d, thr, flags, os.path.join(out_dir, f"Figure_indices_{d['key']}"), a.width_in)
    print("\nDONE!")


if __name__ == '__main__':
    main()
