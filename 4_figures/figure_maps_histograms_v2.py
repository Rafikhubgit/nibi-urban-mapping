#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
figure_maps_histograms.py  --  Termux / Windows (Anaconda Prompt)

Une seule figure avec, pour Tunis, Phoenix et Moscou : la carte NIBI (palette RdYlGn_r, etirement par
percentiles 2-98, ROI en contours, points de validation) ET l'histogramme correspondant (classes des ROI en
barres de couleur, histogramme de l'image en trait noir devant, seuil d'Otsu en tirets avec sa valeur).

Deux dispositions sont produites (LAYOUTS) :
  'pairs' : UNE ligne de 6 panneaux  [carte | histogramme] x 3 villes      (figure large, ~9,6 in)
  'rows'  : 2 lignes x 3 colonnes : les 3 cartes en haut, les 3 histogrammes dessous  (~6,8 in)

L'histogramme et le seuil d'Otsu sont calcules sur l'image NIBI AFFICHEE (Tunis : l'interieur du polygone
shapefile_utm ; Phoenix et Moscou : le carre de WINDOW_KM). Les valeurs des ROI viennent des memes pixels.
Les hauteurs de barres sont ramenees a un pic de 1 (formes comparables). Reglages (palette, fenetre, zone
d'etude, DPI, fichiers de points) : voir le haut de map_nibi_rois_points.py, qui est importe ici.

v2 : (1) le trait vertical n'est plus le seuil d'Otsu mais le seuil OPTIMISE (supervise, validation croisee
spatiale sur la carte SVM) fourni par site ; (2) les 3 cartes ont EXACTEMENT la meme taille (Tunis agrandie) ;
(3) options Anaconda : --base E:\\nibi --out D:\\figs_nibi.

Fichiers voisins necessaires : map_nibi_rois_points.py, nibi_termux.py, validate_points_kmz.py.
    python figure_maps_histograms_v2.py --base E:\\nibi --out D:\\figs_nibi --thr tunis=0.125 phoenix=0.185 moscow=0.050
"""
import os, sys, argparse
import numpy as np

# --base / --out doivent etre pris en compte AVANT l'import des modules voisins (ils lisent NIBI_BASE / NIBI_OUT)
def _prescan(flag):
    for i, t in enumerate(sys.argv):
        if t == flag and i + 1 < len(sys.argv): return sys.argv[i + 1]
        if t.startswith(flag + '='): return t.split('=', 1)[1]
if _prescan('--base'): os.environ['NIBI_BASE'] = _prescan('--base')
if _prescan('--out'): os.environ['NIBI_OUT'] = _prescan('--out')

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from matplotlib.colors import to_rgba, Normalize
from matplotlib import cm as mcm

import map_nibi_rois_points as mp
import nibi_termux as nt
from nibi_termux import SITES, COLORS, DRAW_ORDER, C_VALUE

# ============================================================
# CONFIGURATION
# ============================================================
LAYOUTS = ('pairs', 'rows')          # dispositions produites
WIDTH_PAIRS_IN = 10.4                # 6 panneaux en une ligne (page paysage ou pleine largeur reduite)
WIDTH_ROWS_IN = 6.8                  # 2 x 3
HIST_XLIM = (-0.5, 0.5)             # etendue fixe de l'axe x des histogrammes (--xlim a b)
HIST_BIN = 0.02                      # largeur des barres (unites de NIBI)
FINE_STEP = 0.001                    # pas fin pour le seuil d'Otsu
FINE_RANGE = (-1.5, 1.5)
HIST_RATIO = 1.45                    # 'pairs' : largeur histogramme / hauteur
HIST_H_ROWS = 2.4                    # 'rows'  : hauteur des histogrammes (pouces)
CLASS_ALPHA = 0.55
LINE_COLOR = 'black'
FONT = mp.FONT_SIZE
OUTPUT_DIR = mp.OUTPUT_DIR
THRESHOLDS = {'tun': 0.125, 'pho': 0.185, 'mos': 0.050}   # seuils optimises (CV spatiale) ; surcharge : --thr site=valeur
THR_LABEL = 'Optimised threshold'


def thr_of(name):
    return THRESHOLDS.get(str(name).strip().lower()[:3])



# ============================================================
# STATISTIQUES (pur numpy)
# ============================================================
def otsu_from_hist(counts, edges):
    """Seuil d'Otsu (bord de barre) et eta = variance inter-classes / variance totale."""
    centers = (edges[:-1] + edges[1:]) / 2
    p = counts / counts.sum()
    w0 = np.cumsum(p)
    w1 = 1.0 - w0
    mu = np.cumsum(p * centers)
    mu_t = mu[-1]
    with np.errstate(divide='ignore', invalid='ignore'):
        sb = (mu_t * w0 - mu) ** 2 / (w0 * w1)
    sb[~np.isfinite(sb)] = 0.0
    k = int(np.argmax(sb))
    var_t = float(np.sum(p * (centers - mu_t) ** 2))
    return float(edges[k + 1]), float(sb[k] / var_t)


def hist_quantile(counts, edges, q):
    cum = np.cumsum(counts) / counts.sum()
    return float(edges[1:][min(int(np.searchsorted(cum, q)), counts.size - 1)])


def site_stats(d):
    """Valeurs NIBI par classe de ROI et histogramme fin de l'image affichee."""
    nib = d['nibi']
    finite = np.isfinite(nib)
    cls_vals = {}
    for cls, gs in d['polys'].items():
        if gs:
            m = mp.polygon_mask(gs, d['extent'], nib.shape) & finite
            if m.any():
                cls_vals[cls] = nib[m]
    v = nib[finite]
    edges = np.arange(FINE_RANGE[0], FINE_RANGE[1] + FINE_STEP / 2, FINE_STEP)
    counts, _ = np.histogram(v, bins=edges)
    thr = thr_of(d['name'])
    if thr is None:
        thr, _ = otsu_from_hist(counts, edges)
        print(f"  [AVERTISSEMENT] pas de seuil optimise pour {d['name']} : Otsu utilise")
    return dict(cls=cls_vals, edges=edges, counts=counts, thr=thr, eta=float('nan'), n=int(v.size))


# ============================================================
# DESSIN
# ============================================================
def letter_box(ax, ch, x=0.04, y=0.96):
    ax.text(x, y, ch, transform=ax.transAxes, ha='left', va='top', fontsize=FONT + 0.5, fontweight='bold',
            zorder=20, bbox=dict(boxstyle='round,pad=0.25', fc='white', ec=mp.FRAME_COLOR, lw=0.5))


FORMATS = ('png', 'pdf', 'tif')       # formats ecrits pour chaque figure
def save_all(fig, path_noext):
    dpi = getattr(mp, 'DPI', 300)
    for ext in FORMATS:
        path = f"{path_noext}.{ext}"
        try:
            fig.savefig(path, dpi=dpi, facecolor='white')
        except OSError as e:                              # disque plein / fichier ouvert
            alt = os.path.join(os.path.expanduser('~'), os.path.basename(path))
            try:
                fig.savefig(alt, dpi=dpi, facecolor='white'); path = alt
            except Exception:
                print(f"  ERREUR ecriture {path} : {e}"); continue
        except Exception as e:
            print(f"  ERREUR format {ext} : {type(e).__name__}: {e}"); continue
        print(f"Figure enregistree : {path}")
    plt.close(fig)


def clip_tunis(d, base, shp=None):
    """Decoupe la carte NIBI de Tunis par shapefile_utm : pixels hors polygone -> NaN, etendue recadree."""
    import glob
    from rasterio.features import geometry_mask
    from rasterio.transform import from_bounds
    from rasterio.crs import CRS
    import rasterio
    root = os.path.join(base, 'tunis')
    cands = [shp] if shp else []
    for pat in ('shapefile_utm.shp', 'shapefile_utm*.shp'):
        cands += glob.glob(os.path.join(root, '**', pat), recursive=True)
    cands = [c for c in cands if c and os.path.exists(c)]
    if not cands:
        print('  [AVERTISSEMENT] shapefile_utm.shp introuvable sous', root, '(utilisez --tunis_mask)'); return d
    shp = cands[0]
    bands = glob.glob(os.path.join(root, '**', '*_SR_B2.[tT][iI][fF]'), recursive=True)
    with rasterio.open(bands[0]) as src: crs = src.crs
    geoms = nt.read_polygons(shp, str(crs), crs)
    nib = d['nibi']; e = d['extent']; ny, nx = nib.shape
    tr = from_bounds(e[0], e[2], e[1], e[3], nx, ny)
    inside = ~geometry_mask(geoms, out_shape=(ny, nx), transform=tr, all_touched=True)
    if not inside.any():
        print('  [AVERTISSEMENT] shapefile_utm ne recouvre pas la carte NIBI de Tunis'); return d
    rows, cols = np.where(inside)
    r0, r1, c0, c1 = rows.min(), rows.max() + 1, cols.min(), cols.max() + 1
    out = np.where(inside, nib, np.nan)[r0:r1, c0:c1]
    dx, dy = (e[1] - e[0]) / nx, (e[3] - e[2]) / ny
    d = dict(d); d['nibi'] = out
    d['extent'] = (e[0] + c0 * dx, e[0] + c1 * dx, e[3] - r1 * dy, e[3] - r0 * dy)
    print(f"  Tunis decoupee par {shp} : {out.shape[1]}x{out.shape[0]} px")
    return d


def fill_box(ax, d):
    """Force la carte a remplir toute la boite commune : le pixel reste carre si l'etendue le permet,
    sinon l'image est legerement etiree (<10 %) ; au-dela on garde le rapport d'aspect (marges blanches)."""
    e = d['extent']; a = (e[3] - e[2]) / (e[1] - e[0])
    bb = ax.get_position(); box = (bb.height * ax.figure.get_figheight()) / (bb.width * ax.figure.get_figwidth())
    if abs(a / box - 1) <= 0.10:
        ax.set_aspect('auto')
    else:
        ax.set_aspect('equal', adjustable='box', anchor='C')


def draw_hist(ax, st, xlim, first=True):
    edges = np.arange(xlim[0], xlim[1] + HIST_BIN / 2, HIST_BIN)
    for cls in DRAW_ORDER:
        v = st['cls'].get(cls)
        if v is None:
            continue
        h, _ = np.histogram(v, bins=edges)
        h = h / max(h.max(), 1)
        ax.bar(edges[:-1], h, width=HIST_BIN, align='edge', color=COLORS[cls], alpha=CLASS_ALPHA,
               edgecolor=COLORS[cls], linewidth=0.3, zorder=2)
    fc = (st['edges'][:-1] + st['edges'][1:]) / 2
    hs, _ = np.histogram(fc, bins=edges, weights=st['counts'])
    hs = hs / max(hs.max(), 1)                                           # image : pic = 1
    ax.step(edges, np.append(hs, hs[-1]), where='post', color=LINE_COLOR, linewidth=1.0, zorder=10)
    t = st['thr']
    ax.axvline(t, color=LINE_COLOR, linestyle='--', linewidth=0.9, zorder=11)
    ax.text(0.97, 0.965, f"thr = {t:.3f}", transform=ax.transAxes, ha='right', va='top',
            fontsize=FONT - 0.5, fontweight='bold', zorder=12,
            bbox=dict(boxstyle='round,pad=0.2', fc='white', ec='none', alpha=0.9))
    ax.set_xlim(*xlim)
    ax.set_ylim(0, 1.08)
    ticks = np.arange(-1.0, 1.01, 0.25)
    ax.set_xticks(ticks[(ticks >= xlim[0] - 1e-9) & (ticks <= xlim[1] + 1e-9)])
    ax.set_xlabel(f'NIBI (c = {C_VALUE})', fontsize=FONT - 0.5, labelpad=1.5)
    ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.4)
    for sp in ax.spines.values():
        sp.set_edgecolor(mp.FRAME_COLOR); sp.set_linewidth(0.7)
    ax.tick_params(length=2.2, width=0.5, labelsize=FONT - 1.5, pad=1.5, colors=mp.TEXT_GREY, color=mp.FRAME_COLOR)
    if first:
        ax.set_ylabel('Relative frequency', fontsize=FONT - 1, labelpad=2)
    else:
        ax.set_yticklabels([])


def draw_legend(fig, classes, has_aoi, vmin, vmax, W, H, leg_h):
    cax = fig.add_axes([0.05, 0.40 * leg_h / H, min(0.24, 2.0 / W), 0.12 * leg_h / H])
    sm = mcm.ScalarMappable(norm=Normalize(vmin, vmax), cmap=mp.CMAP)
    cb = fig.colorbar(sm, cax=cax, orientation='horizontal')
    cb.outline.set_linewidth(0.5)
    cb.ax.tick_params(labelsize=FONT - 1.5, length=2, width=0.5)
    cb.set_label(f'NIBI (c = {C_VALUE})', fontsize=FONT, labelpad=2)
    y = 0.5 * leg_h / H
    kw = dict(frameon=False, fontsize=FONT - 0.8, handlelength=1.5, labelspacing=0.35,
              title_fontproperties={'weight': 'bold', 'size': FONT - 0.8})
    roi = [Patch(fc=to_rgba(COLORS[c], CLASS_ALPHA), ec=COLORS[c], lw=1.0, label=c) for c in DRAW_ORDER if c in classes]
    l1 = fig.legend(handles=roi, title='Reference polygons (ROI)', loc='center left', bbox_to_anchor=(0.33, y),
                    ncol=2, columnspacing=1.0, **kw)
    l1._legend_box.align = 'left'
    fig.add_artist(l1)
    ref = [Line2D([], [], marker='o', ls='none', mfc=mp.POINT_COLOR, mec=mp.POINT_EDGE, mew=0.5, ms=5,
                  label='Reference points')]
    if has_aoi:
        ref.append(Line2D([], [], color=mp.AOI_COLOR, lw=1.0, label='Study area boundary'))
    l2 = fig.legend(handles=ref, title='Validation (Google Earth)', loc='center left',
                    bbox_to_anchor=(0.60, y), ncol=1, **kw)
    l2._legend_box.align = 'left'
    fig.add_artist(l2)
    hist = [Line2D([], [], color=LINE_COLOR, lw=1.0, label='NIBI image'),
            Line2D([], [], color=LINE_COLOR, lw=0.9, ls='--', label=THR_LABEL)]
    l3 = fig.legend(handles=hist, title='Histogram', loc='center left', bbox_to_anchor=(0.82, y), ncol=1, **kw)
    l3._legend_box.align = 'left'


def city_title(fig, x_in, name, sensor, date, W, H):
    sub = ", ".join(t for t in (sensor, date) if t)
    fig.text(x_in / W, (H - 0.10) / H, name, ha='left', va='top', fontsize=FONT + 2.5, fontweight='bold',
             color='#111111')
    fig.text(x_in / W, (H - 0.30) / H, sub, ha='left', va='top', fontsize=FONT - 0.5, color=mp.TEXT_GREY)


def x_range(data, stats):
    if HIST_XLIM is not None:
        return HIST_XLIM
    lo, hi = np.inf, -np.inf
    for st in stats:
        lo = min(lo, hist_quantile(st['counts'], st['edges'], 0.001))
        hi = max(hi, hist_quantile(st['counts'], st['edges'], 0.999))
        for v in st['cls'].values():
            lo, hi = min(lo, float(v.min())), max(hi, float(v.max()))
    return np.floor(lo * 10) / 10, np.ceil(hi * 10) / 10


def make_pairs(data, stats, path_noext):
    plt.rcParams.update({'font.size': FONT, 'axes.linewidth': 0.6})
    n, W = len(data), WIDTH_PAIRS_IN
    M_L, M_R, G_MH0, G_MH, G_HM = 0.30, 0.10, 0.40, 0.10, 0.12   # ecarts carte->hist (1er : axe y), puis resserres
    aspects = [(d['extent'][3] - d['extent'][2]) / (d['extent'][1] - d['extent'][0]) for d in data]
    aspects = [float(np.mean(aspects))] * n          # meme boite pour les 3 cartes (Tunis agrandie)
    gaps = G_MH0 + (n - 1) * G_MH + (n - 1) * G_HM
    Hp = (W - M_L - M_R - gaps) / sum(1 / a + HIST_RATIO for a in aspects)
    TT_H, XL_H, LEG_H = 0.55, 0.40, 1.0
    H = LEG_H + XL_H + Hp + TT_H
    fig = plt.figure(figsize=(W, H), facecolor='white')
    fx, fy = (lambda v: v / W), (lambda v: v / H)
    rng_c = mp.common_range(data)
    xlim = x_range(data, stats)
    classes = {c for d in data for c in d['polys']}
    x, k = M_L, 0
    for i, (d, st, a) in enumerate(zip(data, stats, aspects)):
        vmin, vmax = rng_c if mp.STRETCH == 'common' else mp.common_range([d])
        wm = Hp / a
        axm = fig.add_axes([fx(x), fy(LEG_H + XL_H), fx(wm), fy(Hp)])
        mp.draw_panel(axm, d, vmin, vmax, letter=chr(ord('a') + k))
        fill_box(axm, d)
        city_title(fig, x, d['name'], d['sensor'], d['date'], W, H)
        x += wm + (G_MH0 if i == 0 else G_MH)
        axh = fig.add_axes([fx(x), fy(LEG_H + XL_H), fx(Hp * HIST_RATIO), fy(Hp)])
        draw_hist(axh, st, xlim, first=(i == 0))
        letter_box(axh, chr(ord('a') + k + 1))
        x += Hp * HIST_RATIO + G_HM
        k += 2
    draw_legend(fig, classes, any(d.get('aoi') for d in data), *rng_c, W, H, LEG_H)
    save_all(fig, path_noext)


def make_rows(data, stats, path_noext):
    plt.rcParams.update({'font.size': FONT, 'axes.linewidth': 0.6})
    n, W = len(data), WIDTH_ROWS_IN
    M_L, M_R, GAP = 0.30, 0.12, 0.30
    slot_w = (W - M_L - M_R - GAP * (n - 1)) / n
    cap_h = slot_w * 1.3
    sizes = []
    for d in data:
        e = d['extent']
        a = (e[3] - e[2]) / (e[1] - e[0])
        sizes.append((slot_w, slot_w * a) if a <= cap_h / slot_w else (cap_h / a, cap_h))
    mw, mh = max(w for w, _ in sizes), max(h for _, h in sizes)
    sizes = [(mw, mh)] * len(sizes)                   # meme boite pour les 3 cartes
    map_h = max(h for _, h in sizes)
    TT_H, XL_M, XL_H, LEG_H = 0.52, 0.30, 0.42, 1.0
    H = LEG_H + XL_H + HIST_H_ROWS + XL_M + map_h + TT_H
    fig = plt.figure(figsize=(W, H), facecolor='white')
    fx, fy = (lambda v: v / W), (lambda v: v / H)
    rng_c = mp.common_range(data)
    xlim = x_range(data, stats)
    classes = {c for d in data for c in d['polys']}
    for i, (d, st, (w_i, h_i)) in enumerate(zip(data, stats, sizes)):
        vmin, vmax = rng_c if mp.STRETCH == 'common' else mp.common_range([d])
        left = M_L + i * (slot_w + GAP)
        axm = fig.add_axes([fx(left + (slot_w - w_i) / 2), fy(LEG_H + XL_H + HIST_H_ROWS + XL_M + map_h - h_i),
                            fx(w_i), fy(h_i)])
        mp.draw_panel(axm, d, vmin, vmax, letter=chr(ord('a') + i))
        fill_box(axm, d)
        city_title(fig, left, d['name'], d['sensor'], d['date'], W, H)
        axh = fig.add_axes([fx(left), fy(LEG_H + XL_H), fx(slot_w), fy(HIST_H_ROWS)])
        draw_hist(axh, st, xlim, first=(i == 0))
        letter_box(axh, chr(ord('a') + n + i))
    draw_legend(fig, classes, any(d.get('aoi') for d in data), *rng_c, W, H, LEG_H)
    save_all(fig, path_noext)


def main():
    global OUTPUT_DIR
    ap = argparse.ArgumentParser()
    ap.add_argument('--base', help=r'racine Anaconda, ex. E:\nibi (remplace /sdcard/nibi dans SITES)')
    ap.add_argument('--old_base', default='/sdcard/nibi')
    ap.add_argument('--tunis_mask', help='chemin de shapefile_utm.shp (sinon recherche automatique sous <base>/tunis)')
    ap.add_argument('--xlim', nargs=2, type=float, help='etendue x des histogrammes, defaut -0.5 0.5')
    ap.add_argument('--out', help=r'dossier de sortie, ex. D:\figs_nibi')
    ap.add_argument('--thr', nargs='*', default=[], help='site=seuil, ex. tunis=0.125 phoenix=0.185 moscow=0.050')
    a = ap.parse_args()
    for kv in a.thr:
        k, v = kv.split('='); THRESHOLDS[k.strip().lower()[:3]] = float(v)
    global HIST_XLIM
    if a.xlim: HIST_XLIM = tuple(a.xlim)
    if a.out:
        OUTPUT_DIR = a.out; mp.OUTPUT_DIR = a.out
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    data = []
    for site in SITES:
        try:
            d = mp.load_site(site)
        except Exception as e:
            print(f"  ERREUR {site['name']} : {type(e).__name__}: {e}")
            d = None
        if d:
            if str(d['name']).lower().startswith('tun'):
                try: d = clip_tunis(d, nt.BASE_DIR, a.tunis_mask)
                except Exception as e: print(f"  [AVERTISSEMENT] decoupe Tunis impossible : {type(e).__name__}: {e}")
            data.append(d)
    if not data:
        print("\nERREUR : aucun site traite")
        return
    stats = [site_stats(d) for d in data]
    print("\nSeuils utilises (optimises, CV spatiale) :")
    for d, st in zip(data, stats):
        print(f"  {d['name']:8s} thr = {st['thr']:+.3f}   n = {st['n']} pixels")
    if 'pairs' in LAYOUTS:
        make_pairs(data, stats, os.path.join(OUTPUT_DIR, 'Figure_maps_hist_1x6'))
    if 'rows' in LAYOUTS:
        make_rows(data, stats, os.path.join(OUTPUT_DIR, 'Figure_maps_hist_2x3'))
    print("\nDONE!")


if __name__ == "__main__":
    main()
