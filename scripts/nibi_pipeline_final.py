#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NIBI Pipeline - Version Finale
Correction : NoData gérés, JSON sérialisable, histogrammes propres
"""

import os
import sys
import json
import numpy as np
import rasterio
from rasterio.mask import mask
from rasterio.warp import reproject, Resampling
from rasterio.features import rasterize
import geopandas as gpd
import matplotlib.pyplot as plt
from scipy.ndimage import zoom, binary_opening, binary_closing, label
from sklearn.metrics import confusion_matrix, cohen_kappa_score, classification_report
from sklearn.model_selection import train_test_split
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks, backend as K
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# 1. CONFIGURATION
# ============================================================================
BASE_DIR = "/sdcard/nibi"
LANDSAT_DIR = os.path.join(BASE_DIR, "Landsat9")
SENTINEL_DIR = os.path.join(BASE_DIR, "Sentinel2")
ROI_DIR = os.path.join(BASE_DIR, "ROI")
OUTPUT_DIR = os.path.join(BASE_DIR, "Outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

GAIN = 0.00005969
OFFSET = -0.4546
C_NIBI = 1.5

# ============================================================================
# 2. FONCTIONS DE CONVERSION JSON
# ============================================================================
def convert_to_serializable(obj):
    """Convertit les types numpy en types Python standards pour JSON"""
    if isinstance(obj, (np.float32, np.float64)):
        return float(obj)
    if isinstance(obj, (np.int32, np.int64)):
        return int(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, dict):
        return {k: convert_to_serializable(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [convert_to_serializable(v) for v in obj]
    return obj

# ============================================================================
# 3. INDICES SPECTRAUX
# ============================================================================
def rescale_band(data):
    return np.clip(data * GAIN + OFFSET, 0, 1)

def compute_savi(nir, red, L=0.5):
    return ((nir - red) * (1 + L)) / (nir + red + L + 1e-8)

def compute_ndbi(swir1, nir):
    return (swir1 - nir) / (swir1 + nir + 1e-8)

def compute_nibi(swir2, savi, ndbi, c=1.5):
    return (swir2 - savi) / (swir2 + ndbi + savi + c + 1e-8)

def compute_mdbi(blue, nir, swir1):
    return (blue - nir - swir1) / (blue + nir + swir1 + 1e-8)

def compute_vrnir(nir, swir1):
    return (nir - swir1) / (nir + swir1 + 1e-8)

def compute_mndwi(green, swir1):
    return (green - swir1) / (green + swir1 + 1e-8)

# ============================================================================
# 4. OTSU CORRIGÉ (Ignore les NoData et les 0)
# ============================================================================
def otsu_threshold(data):
    """Otsu thresholding - ignore NaN et valeurs à 0 (NoData)"""
    # Filtrer les valeurs valides
    valid = data[~np.isnan(data)]
    valid = valid[valid > 0.001]  # Ignorer les NoData (0)
    valid = valid[~np.isinf(valid)]
    
    if len(valid) < 2:
        return 0.0, np.zeros_like(data), None, None, None
    
    hist, bin_edges = np.histogram(valid, bins=256)
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
    total = np.sum(hist)
    cumsum = np.cumsum(hist)
    cumsum_sq = np.cumsum(hist * bin_centers)
    bcv = np.zeros(len(hist) - 1)
    
    for t in range(len(hist) - 1):
        w0 = cumsum[t]
        w1 = total - w0
        if w0 == 0 or w1 == 0:
            continue
        mu0 = cumsum_sq[t] / w0
        mu1 = (cumsum_sq[-1] - cumsum_sq[t]) / w1
        bcv[t] = w0 * w1 * (mu0 - mu1) ** 2
    
    if np.max(bcv) == 0:
        binary = np.zeros_like(data)
        return 0.0, binary, hist, bin_centers, bcv
    
    opt_idx = np.argmax(bcv)
    threshold = bin_centers[opt_idx]
    binary = np.where(np.isnan(data), np.nan, np.where(data >= threshold, 1, 0))
    
    return threshold, binary, hist, bin_centers, bcv

# ============================================================================
# 5. SÉPARABILITÉ
# ============================================================================
def compute_msdi(v1, v2):
    mu1, mu2 = np.mean(v1), np.mean(v2)
    var1, var2 = np.var(v1), np.var(v2)
    return abs(mu1 - mu2) / np.sqrt(var1 + var2 + 1e-8)

def compute_jm(v1, v2):
    mu1, mu2 = np.mean(v1), np.mean(v2)
    s1, s2 = np.std(v1), np.std(v2)
    if s1 == 0 or s2 == 0:
        return 2.0
    B = (1.0/8.0) * (mu1 - mu2)**2 * (2.0/(s1**2 + s2**2) + 1.0/(s1*s2))
    return 2.0 * (1.0 - np.exp(-B))

# ============================================================================
# 6. CHARGEMENT DES DONNÉES
# ============================================================================
def load_data():
    print("\n📥 Chargement des données...")
    
    # Shapefile
    shp_path = os.path.join(LANDSAT_DIR, "shapefile_utm.shp")
    roi = gpd.read_file(shp_path)
    if roi.crs is not None and roi.crs.to_string() != 'EPSG:32632':
        roi = roi.to_crs('EPSG:32632')
    
    # Bandes
    band_names = ['blue','green','red','nir','swir1','swir2']
    band_files = ['band2.tif','band3.tif','band4.tif','band5.tif','band6.tif','band7.tif']
    bands = {}
    ref_profile = None
    
    for name, fname in zip(band_names, band_files):
        path = os.path.join(LANDSAT_DIR, fname)
        with rasterio.open(path) as src:
            out_img, out_tr = mask(src, roi.geometry, crop=True)
            data = out_img[0].astype(np.float32)
            # Appliquer rescale
            data = rescale_band(data)
            # Remplacer les NoData par NaN
            data[data == 0] = np.nan
            bands[name] = data
            if ref_profile is None:
                ref_profile = src.profile
                ref_profile.update({
                    'height': data.shape[0],
                    'width': data.shape[1],
                    'transform': out_tr
                })
            print(f"  ✅ {name}: {data.shape}, valides: {np.sum(~np.isnan(data))}")
    
    # Panchromatique
    pan_path = os.path.join(LANDSAT_DIR, "panband.tif")
    pan = None
    if os.path.exists(pan_path):
        with rasterio.open(pan_path) as src:
            pan_img, pan_tr = mask(src, roi.geometry, crop=True)
            pan = rescale_band(pan_img[0].astype(np.float32))
            pan[pan == 0] = np.nan
            print(f"  ✅ pan: {pan.shape}")
    
    return bands, pan, ref_profile

# ============================================================================
# 7. MAIN
# ============================================================================
def main():
    print("\n" + "="*70)
    print("🔬 NIBI PIPELINE - VERSION FINALE")
    print("   NoData gérés, JSON sérialisable")
    print("="*70)
    
    # --- Chargement ---
    bands, pan, ref_profile = load_data()
    blue, green, red, nir, swir1, swir2 = bands['blue'], bands['green'], bands['red'], bands['nir'], bands['swir1'], bands['swir2']
    
    # --- Indices ---
    print("\n📊 Calcul des indices...")
    savi = compute_savi(nir, red)
    ndbi = compute_ndbi(swir1, nir)
    nibi = compute_nibi(swir2, savi, ndbi)
    mdbi = compute_mdbi(blue, nir, swir1)
    vrnir = compute_vrnir(nir, swir1)
    mndwi = compute_mndwi(green, swir1)
    
    indices = {'NIBI': nibi, 'MDBI': mdbi, 'VrNIR-BI': vrnir, 'NDBI': ndbi}
    
    # --- Pansharpening ---
    if pan is not None:
        print("\n🔄 Pansharpening NIBI à 15m...")
        factor_y = nibi.shape[0] / pan.shape[0]
        factor_x = nibi.shape[1] / pan.shape[1]
        pan_resampled = zoom(pan, (factor_y, factor_x), order=1)
        nibi_15m = nibi * (pan_resampled / np.nanmean(pan_resampled))
        nibi_15m = np.clip(nibi_15m, -0.5, 0.7)
        indices['NIBI_15m'] = nibi_15m
        out_15m = os.path.join(OUTPUT_DIR, 'Indices', 'nibi_15m.tif')
        os.makedirs(os.path.dirname(out_15m), exist_ok=True)
        with rasterio.open(out_15m, 'w', **ref_profile) as dst:
            dst.write(nibi_15m.astype(np.float32), 1)
        print(f"  ✅ NIBI_15m sauvegardé: {out_15m}")
    
    # --- Otsu ---
    print("\n🎯 Otsu thresholding...")
    otsu_results = {}
    for name, data in indices.items():
        if '15m' in name:
            continue
        th, binary, hist, bc, bcv = otsu_threshold(data)
        otsu_results[name] = {'threshold': th, 'binary': binary}
        print(f"  {name}: threshold = {th:.4f}")
    
    # --- Résumé ---
    print("\n" + "="*70)
    print("📊 RÉSUMÉ DES SEUILS OTSU")
    print("="*70)
    for name, res in otsu_results.items():
        print(f"  {name}: {res['threshold']:.4f}")
    
    print("\n✅ Pipeline terminé !")
    print(f"📁 Résultats dans: {OUTPUT_DIR}")

if __name__ == '__main__':
    main()
