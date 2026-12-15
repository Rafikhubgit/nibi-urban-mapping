#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NIBI - SPECTRAL PROFILES + NIBI HISTOGRAM OVERLAP, TUNIS / PHOENIX / MOSCOW
Version Termux (Android) + micromamba ET Windows/Anaconda (chemins auto, voir BASE_DIR). One script, one pass over the data.

Folder layout (same for each site):
    /storage/emulated/0/nibi/tunis/Landsat9/*_SR_B2.TIF ... *_SR_B7.TIF
    /storage/emulated/0/nibi/tunis/ROI/*.shp   (built-up, barren, vegetation, water)

Needs only: numpy, matplotlib, rasterio, pyshp (no geopandas / fiona / pyproj import).
    micromamba install -c conda-forge rasterio matplotlib numpy pyshp
    (or: pip install pyshp)
    Android storage permission once:  termux-setup-storage

Outputs in OUTPUT_DIR:
    Figure_Spectral_Profiles_3sites.png        map on top (if found) + 3 spectral panels
    Figure_Spectral_Profiles_3sites_strip.png  the 3 spectral panels only
    Figure_NIBI_Histogram_Overlap_3sites.png   filled histograms of NIBI, same axes
    spectral_profiles_3sites.csv               mean, std, n per site/class/band
    nibi_histogram_overlap_3sites.csv          overlap coefficient of every class pair
    roi_qc_3sites.csv                          NDVI / NIBI summary per ROI (diagnostic only)
"""

import os
import re
import csv
from datetime import datetime
import numpy as np

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.image as mpimg

# ============================================================
# CONFIGURATION
# ============================================================
# Chemins : Windows/Anaconda -> E:\nibi ; Termux -> /storage/emulated/0/nibi.
# Surcharge possible sans toucher au script : variables d'environnement NIBI_BASE et NIBI_OUT
# (ou options --base / --out de figure_maps_histograms_v2.py).
_DEFAULT_BASE = r"E:\nibi" if os.name == 'nt' else "/storage/emulated/0/nibi"
BASE_DIR = os.environ.get("NIBI_BASE") or _DEFAULT_BASE
SITES = [   # 'folders': accepted folder names (case-insensitive); 'crs': used only if a .shp has no .prj
    dict(name='Tunis',   folders=['tunis'],            crs="EPSG:32632"),
    dict(name='Phoenix', folders=['phoenix'],          crs="EPSG:32612"),
    dict(name='Moscow',  folders=['moscow', 'moskow'], crs="EPSG:32637"),
]
LANDSAT_NAMES = ['landsat9', 'landsat_9', 'landsat 9']
ROI_NAMES = ['roi']
LOCATION_IMAGE = os.path.join(BASE_DIR, "Figure_Location_Map.png")   # optional
OUTPUT_DIR = os.environ.get("NIBI_OUT") or os.path.join(BASE_DIR, "output_spectral")

C_VALUE = 0.8            # single fixed value of c
L_SAVI = 0.5             # SAVI soil-adjustment factor
SCALE, OFFSET = 0.0000275, -0.2     # Landsat Collection 2 Level 2 reflectance
ALL_TOUCHED = True

FIG_WIDTH_IN = 6.3
FONT_SIZE = 7
BIN_WIDTH = 0.02         # histogram bar width (NIBI units)
ALPHA = 0.55
SHARED_Y = True          # same y-axis in the 3 histogram panels
Y_CAP = 0.5              # taller bars are cut and labelled with their true height (None = no cap)
DRAW_ORDER = ['Built-up', 'Barren', 'Vegetation', 'Water']

BAND_IDS = [2, 3, 4, 5, 6, 7]
BAND_LABELS = ['B2\nBlue', 'B3\nGreen', 'B4\nRed', 'B5\nNIR', 'B6\nSWIR1', 'B7\nSWIR2']
CLASS_PATTERNS = {
    'Built-up':   ['built', 'build', 'urban'],
    'Barren':     ['barren', 'bare', 'soil'],
    'Vegetation': ['vegetation', 'veg', 'plant'],
    'Water':      ['water', 'river', 'lake'],
}
COLORS = {'Built-up': '#E31A1C', 'Barren': '#D4A017',
          'Vegetation': '#00B000', 'Water': '#1E90FF'}
MARKERS = {'Built-up': 's', 'Barren': '^', 'Vegetation': 'o', 'Water': 'D'}


# ============================================================
# SMALL HELPERS
# ============================================================
def find_child(parent, names):
    """Sub-folder of `parent` whose name matches one of `names` (case-insensitive)."""
    if not os.path.isdir(parent):
        return None
    wanted = [n.lower() for n in names]
    for entry in sorted(os.listdir(parent)):
        if entry.lower() in wanted and os.path.isdir(os.path.join(parent, entry)):
            return os.path.join(parent, entry)
    return None


def safe_path(path):
    """`path`, or a time-stamped name if the file cannot be written."""
    try:
        with open(path, 'ab'):
            pass
        return path
    except OSError as e:
        root, ext = os.path.splitext(path)
        alt = f"{root}_{datetime.now():%H%M%S}{ext}"
        print(f"WARNING: cannot write {path} ({e}); using {alt}")
        return alt


def discover_shapefiles(roi_dir):
    all_shp = sorted(f for f in os.listdir(roi_dir) if f.lower().endswith('.shp'))
    matched = {}
    for cls, keywords in CLASS_PATTERNS.items():
        hits = [f for f in all_shp if any(k in f.lower() for k in keywords)]
        if len(hits) > 1:
            print(f"  WARNING: {len(hits)} shapefiles match '{cls}', using {hits[0]}")
        if hits:
            matched[cls] = os.path.join(roi_dir, hits[0])
            print(f"  {cls:11s} -> {hits[0]}")
    missing = set(CLASS_PATTERNS) - set(matched)
    if missing:
        print(f"  WARNING: no shapefile matched for: {sorted(missing)}")
    return matched


def find_band_files(landsat_dir):
    files = {}
    for f in sorted(os.listdir(landsat_dir)):
        m = re.search(r'_SR_B(\d)\.tif$', f, re.I)
        if m and int(m.group(1)) in BAND_IDS and int(m.group(1)) not in files:
            files[int(m.group(1))] = f
    return files


def parse_scene(filename):
    m = re.match(r'L([COTE])(\d{2})_L2S[PR]_\d{6}_(\d{8})_', filename, re.I)
    if not m:
        return 'Landsat', ''
    date = datetime.strptime(m.group(3), '%Y%m%d').strftime('%d %b %Y').lstrip('0')
    return f"Landsat {int(m.group(2))}", date


# ============================================================
# ROI POLYGONS (pyshp) AND PIXEL EXTRACTION (rasterio)
# ============================================================
def read_polygons(shp_path, fallback_crs, raster_crs):
    """ROI polygons as GeoJSON dicts in the CRS of the raster."""
    import shapefile                                   # pyshp
    from rasterio.crs import CRS
    from rasterio.warp import transform_geom
    src_crs = None
    prj = os.path.splitext(shp_path)[0] + '.prj'
    if os.path.exists(prj):
        try:
            with open(prj) as f:
                src_crs = CRS.from_wkt(f.read())
        except Exception as e:
            print(f"    WARNING: unreadable .prj ({str(e)[:50]}); using {fallback_crs}")
    if src_crs is None:
        src_crs = CRS.from_string(fallback_crs)
    geoms = []
    with shapefile.Reader(shp_path) as sf:
        for shp in sf.shapes():
            if shp.shapeType == 0:
                continue
            gi = shp.__geo_interface__
            if gi['type'] not in ('Polygon', 'MultiPolygon'):
                continue
            geoms.append(gi if src_crs == raster_crs
                         else transform_geom(src_crs, raster_crs, gi))
    return geoms


def read_roi_pixels(landsat_dir, bands, geoms):
    """Raw digital numbers of the six bands inside the ROI: {band: 1D array}."""
    import rasterio
    from rasterio.mask import mask
    raw = {}
    for b in BAND_IDS:
        try:
            with rasterio.open(os.path.join(landsat_dir, bands[b])) as src:
                out, _ = mask(src, geoms, crop=True, nodata=0, all_touched=ALL_TOUCHED)
        except ValueError:                             # ROI outside the raster
            return None
        raw[b] = out[0]
    return raw


# ============================================================
# STATISTICS (pure numpy)
# ============================================================
def nibi_formula(red, nir, swir1, swir2, c=C_VALUE, L=L_SAVI):
    savi = (nir - red) * (1 + L) / (nir + red + L)
    with np.errstate(divide='ignore', invalid='ignore'):
        ndbi = (swir1 - nir) / (swir1 + nir)
        denom = swir2 + ndbi + savi + c
        out = (swir2 - savi) / denom
    out[~np.isfinite(out) | (np.abs(denom) < 1e-6)] = np.nan
    return out


def class_stats(raw):
    """Band statistics, NIBI values and NDVI of the pixels of one ROI."""
    valid = np.ones(raw[BAND_IDS[0]].shape, bool)
    for b in BAND_IDS:
        valid &= raw[b] > 0                            # 0 = fill value
    if not valid.any():
        return None
    refl = {b: np.clip(raw[b][valid].astype(np.float32) * SCALE + OFFSET, 0, 1)
            for b in BAND_IDS}
    nibi = nibi_formula(refl[4], refl[5], refl[6], refl[7])
    dropped = int(np.isnan(nibi).sum())
    with np.errstate(divide='ignore', invalid='ignore'):
        ndvi = (refl[5] - refl[4]) / (refl[5] + refl[4])
    return dict(
        means=[float(refl[b].mean()) for b in BAND_IDS],
        stds=[float(refl[b].std()) for b in BAND_IDS],
        n=[int(refl[b].size) for b in BAND_IDS],
        nibi=nibi[np.isfinite(nibi)], dropped=dropped,
        ndvi_mean=float(np.nanmean(ndvi)))


def overlap_coefficient(a, b, edges):
    """Sum over bins of min(p_a, p_b): 0 = no overlap, 1 = identical histograms."""
    pa, _ = np.histogram(a, bins=edges)
    pb, _ = np.histogram(b, bins=edges)
    return float(np.minimum(pa / pa.sum(), pb / pb.sum()).sum())


def extract_site(site):
    import rasterio
    print("\n" + "=" * 60 + f"\n{site['name']}\n" + "=" * 60)
    base = find_child(BASE_DIR, site['folders'])
    if base is None:
        print(f"  ERROR: folder not found in {BASE_DIR}: {site['folders']}")
        return None
    landsat_dir = find_child(base, LANDSAT_NAMES)
    roi_dir = find_child(base, ROI_NAMES)
    if landsat_dir is None or roi_dir is None:
        print(f"  ERROR: Landsat or ROI folder not found in {base}")
        return None
    bands = find_band_files(landsat_dir)
    missing = [b for b in BAND_IDS if b not in bands]
    if missing:
        print(f"  ERROR: missing bands {missing} in {landsat_dir}")
        return None
    sensor, date = parse_scene(bands[BAND_IDS[0]])
    print(f"  Scene: {sensor}, {date}")
    shapefiles = discover_shapefiles(roi_dir)
    if not shapefiles:
        return None
    with rasterio.open(os.path.join(landsat_dir, bands[BAND_IDS[0]])) as src:
        raster_crs = src.crs

    classes = {}
    for cls, shp in shapefiles.items():
        geoms = read_polygons(shp, site['crs'], raster_crs)
        raw = read_roi_pixels(landsat_dir, bands, geoms) if geoms else None
        st = class_stats(raw) if raw else None
        if st is None:
            print(f"  {cls:11s} WARNING: no valid pixel (ROI outside the scene?)")
            continue
        classes[cls] = st
        flag = "  <-- check" if st['dropped'] > 0.01 * st['n'][0] else ""
        print(f"  {cls:11s} n={st['n'][0]:>6d}  NDVI={st['ndvi_mean']:.2f}  "
              f"NIBI={st['nibi'].mean():+.3f}  dropped={st['dropped']}{flag}")
    return dict(name=site['name'], sensor=sensor, date=date, classes=classes)


# ============================================================
# FIGURES
# ============================================================
def spectral_figure(results, out_path, location_image=None, first_letter='a'):
    plt.rcParams.update({'font.size': FONT_SIZE, 'axes.linewidth': 0.6})
    n, W = len(results), FIG_WIDTH_IN
    L_M, R_M, GAP = 0.48, 0.08, 0.10
    pw = (W - L_M - R_M - GAP * (n - 1)) / n
    LEG_H, XL_H, AX_H, TT_H = 0.28, 0.45, 1.45, 0.40
    strip_h = LEG_H + XL_H + AX_H + TT_H
    img, img_h = None, 0.0
    if location_image and os.path.exists(location_image):
        img = mpimg.imread(location_image)
        img_h = W * img.shape[0] / img.shape[1]
    H = strip_h + img_h
    fig = plt.figure(figsize=(W, H))
    fx, fy = (lambda v: v / W), (lambda v: v / H)
    if img is not None:
        ax_img = fig.add_axes([0, fy(strip_h), 1, fy(img_h)])
        ax_img.imshow(img)
        ax_img.axis('off')

    lo, hi = np.inf, -np.inf
    for r in results:
        for c in r['classes'].values():
            m, s = np.array(c['means']), np.array(c['stds'])
            lo, hi = min(lo, np.nanmin(m - s)), max(hi, np.nanmax(m + s))
    ymin, ymax = min(0.0, lo) - 0.015, hi + 0.02

    x, axes = np.arange(len(BAND_IDS)), []
    for i, r in enumerate(results):
        left = L_M + i * (pw + GAP)
        ax = fig.add_axes([fx(left), fy(LEG_H + XL_H), fx(pw), fy(AX_H)],
                          sharey=axes[0] if axes else None)
        axes.append(ax)
        for cls in DRAW_ORDER:
            c = r['classes'].get(cls)
            if c is None:
                continue
            ax.errorbar(x, c['means'], yerr=c['stds'], label=cls, color=COLORS[cls],
                        marker=MARKERS[cls], markersize=3.5, linewidth=1.2,
                        capsize=1.8, capthick=0.7, elinewidth=0.7, alpha=0.9)
        ax.set_xticks(x)
        ax.set_xticklabels(BAND_LABELS, fontsize=FONT_SIZE - 1)
        ax.set_xlim(-0.35, len(BAND_IDS) - 0.65)
        ax.set_ylim(ymin, ymax)
        ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.4)
        sub = ", ".join(t for t in (r['sensor'], r['date']) if t)
        ax.set_title(f"({chr(ord(first_letter) + i)}) {r['name']}\n{sub}",
                     fontsize=FONT_SIZE + 0.5, fontweight='bold', pad=3)
        if i == 0:
            ax.set_ylabel(r'Surface reflectance $\rho$')
        else:
            plt.setp(ax.get_yticklabels(), visible=False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=len(labels), frameon=False,
               fontsize=FONT_SIZE, bbox_to_anchor=(0.5, 0.0))
    out_path = safe_path(out_path)
    fig.savefig(out_path, dpi=300, facecolor='white')
    plt.close(fig)
    print(f"Figure saved: {out_path}")


def histogram_figure(results, out_path):
    """Filled NIBI histograms, same bins / x-range / y-axis in all panels."""
    plt.rcParams.update({'font.size': FONT_SIZE, 'axes.linewidth': 0.6})
    n, W = len(results), FIG_WIDTH_IN
    L_M, R_M = 0.50, 0.08
    GAP = 0.10 if SHARED_Y else 0.38
    pw = (W - L_M - R_M - GAP * (n - 1)) / n
    LEG_H, XL_H, AX_H, TT_H = 0.28, 0.48, 1.55, 0.40
    H = LEG_H + XL_H + AX_H + TT_H
    fig = plt.figure(figsize=(W, H))
    fx, fy = (lambda v: v / W), (lambda v: v / H)

    allv = np.concatenate([c['nibi'] for r in results for c in r['classes'].values()])
    lo, hi = np.percentile(allv, [0.1, 99.9])
    xmin, xmax = np.floor(lo * 10) / 10, np.ceil(hi * 10) / 10
    edges = np.arange(xmin, xmax + BIN_WIDTH / 2, BIN_WIDTH)
    centers = (edges[:-1] + edges[1:]) / 2

    def heights(v):
        h, _ = np.histogram(v, bins=edges)
        return h / v.size
    tallest = max(heights(c['nibi']).max() for r in results for c in r['classes'].values())
    ymax = tallest if Y_CAP is None else min(Y_CAP, tallest)
    ymax = np.ceil(ymax * 20) / 20

    rows, axes = [], []
    for i, r in enumerate(results):
        left = L_M + i * (pw + GAP)
        ax = fig.add_axes([fx(left), fy(LEG_H + XL_H), fx(pw), fy(AX_H)],
                          sharey=axes[0] if (SHARED_Y and axes) else None)
        axes.append(ax)
        n_labels = 0
        for cls in DRAW_ORDER:
            c = r['classes'].get(cls)
            if c is None:
                continue
            v = c['nibi']
            ax.hist(v, bins=edges, weights=np.full(v.size, 1.0 / v.size),
                    color=COLORS[cls], alpha=ALPHA, edgecolor=COLORS[cls],
                    linewidth=0.4, label=cls)
            for k in np.where(heights(v) > ymax)[0]:   # true height of cut bars
                ax.text(centers[k] + BIN_WIDTH * 0.8, ymax * (0.97 - 0.07 * n_labels),
                        f"{heights(v)[k]:.2f}", color=COLORS[cls],
                        fontsize=FONT_SIZE - 1.5, ha='left', va='top', fontweight='bold')
                n_labels += 1
        ax.set_xlim(xmin, xmax)
        ticks = np.arange(-1.0, 1.01, 0.25)
        ax.set_xticks(ticks[(ticks > xmin + 0.05) & (ticks < xmax - 0.05)])
        ax.set_ylim(0, ymax * 1.03)
        ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.4)
        ax.set_xlabel(f'NIBI (c = {C_VALUE})')
        sub = ", ".join(t for t in (r['sensor'], r['date']) if t)
        ax.set_title(f"({chr(ord('a') + i)}) {r['name']}\n{sub}",
                     fontsize=FONT_SIZE + 0.5, fontweight='bold', pad=3)
        if i == 0 or not SHARED_Y:
            ax.set_ylabel('Fraction of ROI pixels')
        if SHARED_Y and i > 0:
            plt.setp(ax.get_yticklabels(), visible=False)
        names = [k for k in DRAW_ORDER if k in r['classes']]
        for p in range(len(names)):
            for q in range(p + 1, len(names)):
                a, b = r['classes'][names[p]]['nibi'], r['classes'][names[q]]['nibi']
                rows.append([r['name'], names[p], names[q],
                             f"{overlap_coefficient(a, b, edges):.4f}", a.size, b.size])
    handles, labels = axes[0].get_legend_handles_labels()
    order = [labels.index(k) for k in DRAW_ORDER if k in labels]
    fig.legend([handles[k] for k in order], [labels[k] for k in order],
               loc='lower center', ncol=len(order), frameon=False,
               fontsize=FONT_SIZE, bbox_to_anchor=(0.5, 0.0))
    out_path = safe_path(out_path)
    fig.savefig(out_path, dpi=300, facecolor='white')
    plt.close(fig)
    print(f"Figure saved: {out_path}")
    return rows


# ============================================================
# MAIN
# ============================================================
def write_csv(path, header, rows):
    path = safe_path(path)
    with open(path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    print(f"CSV saved: {path}")


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    results = []
    for site in SITES:
        try:
            r = extract_site(site)
        except Exception as e:                         # keep going with the other sites
            print(f"  ERROR on {site['name']}: {type(e).__name__}: {e}")
            r = None
        if r and r['classes']:
            results.append(r)
    if not results:
        print("\nERROR: no site could be processed.")
        return
    out = lambda name: os.path.join(OUTPUT_DIR, name)

    spec_rows, qc_rows = [], []
    for r in results:
        for cls, c in r['classes'].items():
            for b, m, s, k in zip(BAND_IDS, c['means'], c['stds'], c['n']):
                spec_rows.append([r['name'], cls, f'B{b}', f'{m:.5f}', f'{s:.5f}', k])
            qc_rows.append([r['name'], cls, c['n'][0], f"{c['ndvi_mean']:.3f}",
                            f"{c['nibi'].mean():.4f}", f"{c['nibi'].std():.4f}", c['dropped']])
    write_csv(out('spectral_profiles_3sites.csv'),
              ['Site', 'Class', 'Band', 'Mean', 'Std', 'N_pixels'], spec_rows)
    write_csv(out('roi_qc_3sites.csv'),
              ['Site', 'Class', 'N_pixels', 'NDVI_mean', 'NIBI_mean', 'NIBI_std',
               'Pixels_dropped_NaN'], qc_rows)

    if os.path.exists(LOCATION_IMAGE):
        spectral_figure(results, out('Figure_Spectral_Profiles_3sites.png'),
                        location_image=LOCATION_IMAGE, first_letter='b')
    else:
        print(f"Note: location image not found ({LOCATION_IMAGE}); strip only.")
    spectral_figure(results, out('Figure_Spectral_Profiles_3sites_strip.png'))
    rows = histogram_figure(results, out('Figure_NIBI_Histogram_Overlap_3sites.png'))
    write_csv(out('nibi_histogram_overlap_3sites.csv'),
              ['Site', 'Class_A', 'Class_B', f'Overlap_bin{BIN_WIDTH}', 'N_A', 'N_B'], rows)
    print("\nDONE!")


if __name__ == "__main__":
    main()
