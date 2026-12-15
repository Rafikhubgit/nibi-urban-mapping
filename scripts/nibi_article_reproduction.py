#cd /sdcard/nibi/scripts

#cat > nibi_article_reproduction.py << 'EOF'
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
================================================================================
NIBI - REPRODUCTION EXACTE DE L'ARTICLE
================================================================================
Ce script suit pas à pas la méthodologie de l'article :
"Automated Urban Area Mapping from Landsat 9 Imagery Using NIBI"

Étapes :
1. Clipping par rec_tunis2.shp (zone aéroport) pour les histogrammes
2. Calcul des indices (NIBI, MDBI, VrNIR-BI, NDBI) avec rescale métadata
3. Pansharpening à 15m pour NIBI
4. Histogrammes et variance inter-classe (Figure 3)
5. Séparabilité MSDI/JM sur toute la zone (shapefile_utm) avec ROIs
6. Otsu thresholding sur toute la zone
7. Classification binaire (bâti/non-bâti) pour tous les indices
8. U-Net sur NIBI
9. Validation avec SVM Sentinel-2 (OA, Kappa, F1)
================================================================================
"""

import os
import sys
import numpy as np
import rasterio
from rasterio.mask import mask
from rasterio.warp import reproject, Resampling
from rasterio.features import rasterize
import geopandas as gpd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from scipy.ndimage import zoom, binary_opening, binary_closing, label
from sklearn.metrics import confusion_matrix, cohen_kappa_score, classification_report
from sklearn.model_selection import train_test_split
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks, backend as K
import warnings
import json
from datetime import datetime
warnings.filterwarnings('ignore')

# ============================================================================
# 1. CONFIGURATION
# ============================================================================
BASE_DIR = "/sdcard/nibi"
LANDSAT_DIR = os.path.join(BASE_DIR, "Landsat9")
SENTINEL_DIR = os.path.join(BASE_DIR, "Sentinel2")
ROI_DIR = os.path.join(BASE_DIR, "ROI")
OUTPUT_DIR = os.path.join(BASE_DIR, "Outputs/Article_Reproduction")
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(os.path.join(OUTPUT_DIR, "Histograms"), exist_ok=True)
os.makedirs(os.path.join(OUTPUT_DIR, "Classifications"), exist_ok=True)
os.makedirs(os.path.join(OUTPUT_DIR, "U-Net"), exist_ok=True)

# Landsat 9 rescale (metadata)
GAIN = 0.00005969
OFFSET = -0.4546
C_NIBI = 1.5

# Seuils de séparabilité
MSDI_THRESHOLD = 1.64
JM_THRESHOLD = 1.90

# U-Net parameters
PATCH_SIZE = 128
STRIDE = 64
EPOCHS = 30
BATCH_SIZE = 16

# ============================================================================
# 2. FONCTIONS DE BASE
# ============================================================================
def rescale_band(data):
    """DN -> Réflectance avec gain et offset (metadata)"""
    return np.clip(data * GAIN + OFFSET, 0, 1)

def compute_savi(nir, red, L=0.5):
    return ((nir - red) * (1 + L)) / (nir + red + L + 1e-8)

def compute_ndbi(swir1, nir):
    return (swir1 - nir) / (swir1 + nir + 1e-8)

def compute_nibi(swir2, savi, ndbi, c=1.5):
    """NIBI = (ρ_SWIR2 - SAVI) / (ρ_SWIR2 + NDBI + SAVI + c)"""
    return (swir2 - savi) / (swir2 + ndbi + savi + c + 1e-8)

def compute_mdbi(blue, nir, swir1):
    return (blue - nir - swir1) / (blue + nir + swir1 + 1e-8)

def compute_vrnir(nir, swir1):
    return (nir - swir1) / (nir + swir1 + 1e-8)

def compute_mndwi(green, swir1):
    return (green - swir1) / (green + swir1 + 1e-8)

def otsu_threshold(data):
    """Otsu thresholding avec histogramme et variance inter-classe"""
    valid = data[~np.isnan(data)]
    valid = valid[valid > 0.001]  # Ignorer NoData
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

def water_mask(mndwi, threshold=0.05):
    mask = (mndwi > threshold) & ~np.isnan(mndwi)
    struct = np.ones((3, 3))
    mask = binary_opening(mask, structure=struct)
    mask = binary_closing(mask, structure=struct)
    return mask

def post_process(pred, min_size=30):
    struct = np.ones((3, 3))
    labeled, num_features = label(pred, struct)
    cleaned = pred.copy()
    for i in range(1, num_features + 1):
        if np.sum(labeled == i) < min_size:
            cleaned[labeled == i] = 0
    return cleaned

def compute_metrics(y_true, y_pred):
    valid = ~np.isnan(y_true) & ~np.isnan(y_pred)
    yt = y_true[valid].astype(int)
    yp = y_pred[valid].astype(int)
    if len(yt) == 0:
        return None
    cm = confusion_matrix(yt, yp)
    oa = np.sum(yt == yp) / len(yt)
    kappa = cohen_kappa_score(yt, yp)
    report = classification_report(yt, yp, target_names=['Non-built', 'Built'], output_dict=True, zero_division=0)
    return {'OA': oa, 'Kappa': kappa, 'CM': cm, 'Report': report}

# ============================================================================
# 3. CHARGEMENT DES DONNÉES
# ============================================================================
def load_data_for_airport():
    """Charger les données pour la zone aéroport (rec_tunis2.shp)"""
    print("\n✈️ Chargement zone aéroport (rec_tunis2.shp)...")
    
    shp_path = os.path.join(LANDSAT_DIR, "rec_tunis2.shp")
    if not os.path.exists(shp_path):
        print("  ⚠️ rec_tunis2.shp non trouvé")
        return None, None, None
    
    roi = gpd.read_file(shp_path)
    if roi.crs is not None and roi.crs.to_string() != 'EPSG:32632':
        roi = roi.to_crs('EPSG:32632')
    
    band_names = ['blue', 'green', 'red', 'nir', 'swir1', 'swir2']
    band_files = ['band2.tif', 'band3.tif', 'band4.tif', 'band5.tif', 'band6.tif', 'band7.tif']
    
    bands = {}
    ref_profile = None
    
    for name, fname in zip(band_names, band_files):
        path = os.path.join(LANDSAT_DIR, fname)
        with rasterio.open(path) as src:
            out_img, out_tr = mask(src, roi.geometry, crop=True)
            data = out_img[0].astype(np.float32)
            data = rescale_band(data)
            data[data == 0] = np.nan
            bands[name] = data
            if ref_profile is None:
                ref_profile = src.profile
                ref_profile.update({
                    'height': data.shape[0],
                    'width': data.shape[1],
                    'transform': out_tr
                })
            print(f"  ✅ {name}: {data.shape}")
    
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

def load_data_full():
    """Charger les données pour toute la zone (shapefile_utm.shp)"""
    print("\n📥 Chargement zone complète (shapefile_utm.shp)...")
    
    shp_path = os.path.join(LANDSAT_DIR, "shapefile_utm.shp")
    if not os.path.exists(shp_path):
        print("  ⚠️ shapefile_utm.shp non trouvé")
        return None, None, None
    
    roi = gpd.read_file(shp_path)
    if roi.crs is not None and roi.crs.to_string() != 'EPSG:32632':
        roi = roi.to_crs('EPSG:32632')
    
    band_names = ['blue', 'green', 'red', 'nir', 'swir1', 'swir2']
    band_files = ['band2.tif', 'band3.tif', 'band4.tif', 'band5.tif', 'band6.tif', 'band7.tif']
    
    bands = {}
    ref_profile = None
    
    for name, fname in zip(band_names, band_files):
        path = os.path.join(LANDSAT_DIR, fname)
        with rasterio.open(path) as src:
            out_img, out_tr = mask(src, roi.geometry, crop=True)
            data = out_img[0].astype(np.float32)
            data = rescale_band(data)
            data[data == 0] = np.nan
            bands[name] = data
            if ref_profile is None:
                ref_profile = src.profile
                ref_profile.update({
                    'height': data.shape[0],
                    'width': data.shape[1],
                    'transform': out_tr
                })
            print(f"  ✅ {name}: {data.shape}")
    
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

def load_rois(ref_profile):
    """Charger les ROIs pour la séparabilité"""
    print("\n📂 Chargement des ROIs...")
    rois = {}
    
    roi_files = {
        'built_up': 'tunis_built_up.shp',
        'barren': 'tunis_barren.shp',
        'vegetation': 'tunis_vegetation.shp',
        'water': 'tunis_water.shp'
    }
    
    for name, fname in roi_files.items():
        path = os.path.join(ROI_DIR, fname)
        if os.path.exists(path):
            gdf = gpd.read_file(path)
            if gdf.crs is not None:
                gdf = gdf.to_crs(ref_profile['crs'])
            shapes = [(geom.__geo_interface__, 1) for geom in gdf.geometry if geom is not None]
            if shapes:
                mask_arr = rasterize(
                    shapes=shapes,
                    out_shape=(ref_profile['height'], ref_profile['width']),
                    transform=ref_profile['transform'],
                    fill=0,
                    dtype=np.uint8
                )
                rois[name] = mask_arr.astype(bool)
                print(f"  ✅ {name}: {np.sum(rois[name])} pixels")
        else:
            print(f"  ⚠️ {name}: non trouvé")
            rois[name] = None
    
    return rois

def load_svm_gt(ref_profile, ref_transform):
    """Charger la vérité terrain SVM (Sentinel-2)"""
    gt_path = os.path.join(SENTINEL_DIR, "clas-sent15msubs.tif")
    if not os.path.exists(gt_path):
        print("  ⚠️ SVM GT non trouvé")
        return None
    
    with rasterio.open(gt_path) as src:
        gt = src.read(1).astype(np.float32)
        # Resample à 30m
        gt_resampled = np.empty((ref_profile['height'], ref_profile['width']), dtype=np.float32)
        reproject(
            source=gt,
            destination=gt_resampled,
            src_transform=src.transform,
            src_crs=src.crs,
            dst_transform=ref_transform,
            dst_crs=ref_profile['crs'],
            resampling=Resampling.nearest
        )
        # Binariser (1 = bâti)
        gt_binary = (gt_resampled == 1).astype(np.float32)
        print(f"  ✅ SVM GT chargé: {gt_binary.shape}")
        return gt_binary

# ============================================================================
# 4. U-NET
# ============================================================================
def dice_loss(y_true, y_pred, smooth=1e-6):
    y_true_f = K.flatten(y_true)
    y_pred_f = K.flatten(y_pred)
    intersection = K.sum(y_true_f * y_pred_f)
    return 1.0 - (2.0 * intersection + smooth) / (K.sum(y_true_f) + K.sum(y_pred_f) + smooth)

def unet_model(input_shape):
    inputs = layers.Input(shape=input_shape)
    
    c1 = layers.Conv2D(64, 3, activation='relu', padding='same')(inputs)
    c1 = layers.BatchNormalization()(c1)
    c1 = layers.Conv2D(64, 3, activation='relu', padding='same')(c1)
    c1 = layers.BatchNormalization()(c1)
    p1 = layers.MaxPooling2D((2,2))(c1)
    
    c2 = layers.Conv2D(128, 3, activation='relu', padding='same')(p1)
    c2 = layers.BatchNormalization()(c2)
    c2 = layers.Conv2D(128, 3, activation='relu', padding='same')(c2)
    c2 = layers.BatchNormalization()(c2)
    p2 = layers.MaxPooling2D((2,2))(c2)
    
    c3 = layers.Conv2D(256, 3, activation='relu', padding='same')(p2)
    c3 = layers.BatchNormalization()(c3)
    c3 = layers.Conv2D(256, 3, activation='relu', padding='same')(c3)
    c3 = layers.BatchNormalization()(c3)
    p3 = layers.MaxPooling2D((2,2))(c3)
    
    b = layers.Conv2D(512, 3, activation='relu', padding='same')(p3)
    b = layers.BatchNormalization()(b)
    b = layers.Conv2D(512, 3, activation='relu', padding='same')(b)
    b = layers.BatchNormalization()(b)
    
    u3 = layers.UpSampling2D((2,2))(b)
    u3 = layers.concatenate([u3, c3])
    c4 = layers.Conv2D(256, 3, activation='relu', padding='same')(u3)
    c4 = layers.BatchNormalization()(c4)
    c4 = layers.Conv2D(256, 3, activation='relu', padding='same')(c4)
    c4 = layers.BatchNormalization()(c4)
    
    u2 = layers.UpSampling2D((2,2))(c4)
    u2 = layers.concatenate([u2, c2])
    c5 = layers.Conv2D(128, 3, activation='relu', padding='same')(u2)
    c5 = layers.BatchNormalization()(c5)
    c5 = layers.Conv2D(128, 3, activation='relu', padding='same')(c5)
    c5 = layers.BatchNormalization()(c5)
    
    u1 = layers.UpSampling2D((2,2))(c5)
    u1 = layers.concatenate([u1, c1])
    c6 = layers.Conv2D(64, 3, activation='relu', padding='same')(u1)
    c6 = layers.BatchNormalization()(c6)
    c6 = layers.Conv2D(64, 3, activation='relu', padding='same')(c6)
    c6 = layers.BatchNormalization()(c6)
    
    outputs = layers.Conv2D(1, 1, activation='sigmoid')(c6)
    model = models.Model(inputs=[inputs], outputs=[outputs])
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-4),
                  loss=dice_loss,
                  metrics=['accuracy'])
    return model

def extract_patches(image, mask, patch_size=128, stride=64):
    h, w = image.shape[:2]
    patches_x, patches_y = [], []
    for y in range(0, h - patch_size + 1, stride):
        for x in range(0, w - patch_size + 1, stride):
            img_patch = image[y:y+patch_size, x:x+patch_size]
            msk_patch = mask[y:y+patch_size, x:x+patch_size]
            if np.any(~np.isnan(msk_patch)):
                patches_x.append(img_patch)
                patches_y.append(msk_patch)
    return np.array(patches_x), np.array(patches_y)

def predict_sliding(model, image, patch_size=128, stride=64):
    h, w = image.shape[:2]
    pred = np.zeros((h, w))
    weight = np.zeros((h, w))
    for y in range(0, h - patch_size + 1, stride):
        for x in range(0, w - patch_size + 1, stride):
            patch = image[y:y+patch_size, x:x+patch_size]
            patch = np.expand_dims(patch, axis=0)
            out = model.predict(patch, verbose=0)[0, :, :, 0]
            pred[y:y+patch_size, x:x+patch_size] += out
            weight[y:y+patch_size, x:x+patch_size] += 1
    valid = weight > 0
    if np.any(valid):
        pred[~valid] = np.mean(pred[valid])
    else:
        pred.fill(0)
    return pred / np.maximum(weight, 1)

# ============================================================================
# 5. PIPELINE PRINCIPAL
# ============================================================================
def main():
    print("\n" + "="*70)
    print("📄 NIBI - REPRODUCTION EXACTE DE L'ARTICLE")
    print("   Rafik Bouhennache - 2024")
    print("="*70)
    
    # ========================================================================
    # PARTIE 1: ZONE AÉROPORT (rec_tunis2.shp) - Figure 3
    # ========================================================================
    print("\n" + "="*70)
    print("✈️ PARTIE 1: ZONE AÉROPORT (rec_tunis2.shp)")
    print("   Histogrammes et variance inter-classe (Figure 3)")
    print("="*70)
    
    bands_airport, pan_airport, ref_airport = load_data_for_airport()
    if bands_airport is None:
        print("❌ Zone aéroport non chargée")
        return
    
    blue_a, green_a, red_a, nir_a, swir1_a, swir2_a = (
        bands_airport['blue'], bands_airport['green'], bands_airport['red'],
        bands_airport['nir'], bands_airport['swir1'], bands_airport['swir2']
    )
    
    # Indices
    savi_a = compute_savi(nir_a, red_a)
    ndbi_a = compute_ndbi(swir1_a, nir_a)
    nibi_a = compute_nibi(swir2_a, savi_a, ndbi_a)
    mdbi_a = compute_mdbi(blue_a, nir_a, swir1_a)
    vrnir_a = compute_vrnir(nir_a, swir1_a)
    
    # Otsu pour chaque indice (zone aéroport)
    otsu_airport = {}
    indices_airport = {'NIBI': nibi_a, 'MDBI': mdbi_a, 'VrNIR-BI': vrnir_a, 'NDBI': ndbi_a}
    
    print("\n🎯 Otsu thresholding (zone aéroport):")
    for name, data in indices_airport.items():
        th, binary, hist, bc, bcv = otsu_threshold(data)
        otsu_airport[name] = {'threshold': th, 'binary': binary, 'hist': hist, 'bc': bc, 'bcv': bcv}
        print(f"  {name}: threshold = {th:.4f}")
    
    # Figure 3: Histogrammes + variance
    print("\n📊 Génération des histogrammes (Figure 3)...")
    fig, axes = plt.subplots(4, 2, figsize=(14, 16))
    
    for idx, (name, data) in enumerate(indices_airport.items()):
        res = otsu_airport[name]
        if res['hist'] is not None:
            # Histogramme
            axes[idx, 0].bar(res['bc'], res['hist'], width=res['bc'][1]-res['bc'][0],
                           color='steelblue', alpha=0.7)
            axes[idx, 0].axvline(res['threshold'], color='red', linestyle='--',
                               linewidth=2, label=f'Otsu = {res["threshold"]:.4f}')
            axes[idx, 0].set_xlabel('Index value')
            axes[idx, 0].set_ylabel('Frequency')
            axes[idx, 0].set_title(f'{name} Histogram (Airport)')
            axes[idx, 0].legend()
            axes[idx, 0].grid(True, alpha=0.3)
            
            # Variance inter-classe
            axes[idx, 1].plot(res['bc'][:-1], res['bcv'], color='darkgreen', linewidth=2)
            axes[idx, 1].axvline(res['threshold'], color='red', linestyle='--',
                               linewidth=2, label=f'Otsu = {res["threshold"]:.4f}')
            axes[idx, 1].set_xlabel('Index value')
            axes[idx, 1].set_ylabel('Between-class variance')
            axes[idx, 1].set_title(f'{name} Between-class Variance (Airport)')
            axes[idx, 1].legend()
            axes[idx, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    fig_path = os.path.join(OUTPUT_DIR, 'Histograms', 'figure3_airport_histograms.png')
    plt.savefig(fig_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  ✅ Figure 3 sauvegardée: {fig_path}")
    
    # ========================================================================
    # PARTIE 2: ZONE COMPLÈTE (shapefile_utm.shp) - Séparabilité + Validation
    # ========================================================================
    print("\n" + "="*70)
    print("📊 PARTIE 2: ZONE COMPLÈTE (shapefile_utm.shp)")
    print("   Séparabilité, Classification, Validation")
    print("="*70)
    
    bands_full, pan_full, ref_full = load_data_full()
    if bands_full is None:
        print("❌ Zone complète non chargée")
        return
    
    blue, green, red, nir, swir1, swir2 = (
        bands_full['blue'], bands_full['green'], bands_full['red'],
        bands_full['nir'], bands_full['swir1'], bands_full['swir2']
    )
    
    # Indices
    savi = compute_savi(nir, red)
    ndbi = compute_ndbi(swir1, nir)
    nibi = compute_nibi(swir2, savi, ndbi)
    mdbi = compute_mdbi(blue, nir, swir1)
    vrnir = compute_vrnir(nir, swir1)
    mndwi = compute_mndwi(green, swir1)
    
    indices_full = {'NIBI': nibi, 'MDBI': mdbi, 'VrNIR-BI': vrnir, 'NDBI': ndbi}
    
    # Pansharpening NIBI à 15m
    print("\n🔄 Pansharpening NIBI à 15m...")
    if pan_full is not None:
        factor_y = nibi.shape[0] / pan_full.shape[0]
        factor_x = nibi.shape[1] / pan_full.shape[1]
        pan_resampled = zoom(pan_full, (factor_y, factor_x), order=1)
        nibi_15m = nibi * (pan_resampled / np.nanmean(pan_resampled))
        nibi_15m = np.clip(nibi_15m, -0.5, 0.7)
        indices_full['NIBI_15m'] = nibi_15m
        
        # Sauvegarder NIBI_15m
        out_15m = os.path.join(OUTPUT_DIR, 'nibi_15m.tif')
        with rasterio.open(out_15m, 'w', **ref_full) as dst:
            dst.write(nibi_15m.astype(np.float32), 1)
        print(f"  ✅ NIBI_15m sauvegardé: {out_15m}")
    
    # --- Otsu sur zone complète ---
    print("\n🎯 Otsu thresholding (zone complète):")
    otsu_full = {}
    for name, data in indices_full.items():
        if '15m' in name:
            continue
        th, binary, hist, bc, bcv = otsu_threshold(data)
        otsu_full[name] = {'threshold': th, 'binary': binary}
        print(f"  {name}: threshold = {th:.4f}")
    
    # --- Masque d'eau ---
    water = water_mask(mndwi, threshold=0.05)
    print(f"\n💧 Masque d'eau: {np.sum(water)} pixels")
    
    # Appliquer masque d'eau
    for name in otsu_full:
        otsu_full[name]['binary_masked'] = np.where(water, np.nan, otsu_full[name]['binary'])
    
    # --- ROIs et Séparabilité ---
    rois = load_rois(ref_full)
    
    print("\n" + "="*70)
    print("📊 TABLEAU 1 - SÉPARABILITÉ (MSDI et JM)")
    print(f"   Critères: MSDI > {MSDI_THRESHOLD} ET JM > {JM_THRESHOLD}")
    print("="*70)
    
    pairs = [
        ('built_up', 'barren', 'Built-up vs Barren'),
        ('built_up', 'water', 'Built-up vs Water'),
        ('barren', 'vegetation', 'Barren vs Vegetation'),
        ('barren', 'water', 'Barren vs Water'),
    ]
    
    sep_results = {}
    for idx_name in ['NIBI', 'MDBI', 'VrNIR-BI', 'NDBI']:
        data = indices_full[idx_name]
        print(f"\n  {idx_name}:")
        for c1, c2, label in pairs:
            if rois.get(c1) is None or rois.get(c2) is None:
                continue
            v1 = data[rois[c1]][~np.isnan(data[rois[c1]])]
            v2 = data[rois[c2]][~np.isnan(data[rois[c2]])]
            if len(v1) < 10 or len(v2) < 10:
                print(f"    {label:20s}: Insufficient pixels")
                continue
            msdi = compute_msdi(v1, v2)
            jm = compute_jm(v1, v2)
            pass_msdi = msdi > MSDI_THRESHOLD
            pass_jm = jm > JM_THRESHOLD
            status = "✅ PASS" if (pass_msdi and pass_jm) else "❌ FAIL"
            print(f"    {label:20s}: MSDI={msdi:6.3f}  JM={jm:6.3f}  {status}")
            sep_results[f"{idx_name}_{c1}_vs_{c2}"] = {'MSDI': msdi, 'JM': jm, 'PASS': pass_msdi and pass_jm}
    
    # --- SVM GT ---
    gt_svm = load_svm_gt(ref_full, ref_full['transform'])
    
    # --- Validation ---
    print("\n" + "="*70)
    print("📋 TABLEAU 3 - MÉTRIQUES DE CLASSIFICATION")
    print("   Validation avec SVM Sentinel-2")
    print("="*70)
    
    metrics_dict = {}
    if gt_svm is not None:
        for name in ['NIBI', 'MDBI', 'VrNIR-BI', 'NDBI']:
            pred = otsu_full[name]['binary_masked']
            metrics = compute_metrics(gt_svm, pred)
            if metrics:
                metrics_dict[name] = metrics
                print(f"\n  {name}:")
                print(f"    OA = {metrics['OA']*100:.2f}%")
                print(f"    Kappa = {metrics['Kappa']:.3f}")
                if '1' in metrics['Report']:
                    print(f"    Precision = {metrics['Report']['1']['precision']:.3f}")
                    print(f"    Recall = {metrics['Report']['1']['recall']:.3f}")
                    print(f"    F1-score = {metrics['Report']['1']['f1-score']:.3f}")
    
    # --- U-Net ---
    print("\n🧠 U-NET Training on NIBI...")
    train_mask = otsu_full['NIBI']['binary_masked'].copy()
    train_mask = np.where(np.isnan(train_mask), 0, train_mask).astype(np.uint8)
    
    image_stack = np.stack([blue, green, red, nir, swir1, swir2], axis=-1)
    image_stack = np.nan_to_num(image_stack, nan=0.0)
    
    X, y = extract_patches(image_stack, train_mask, patch_size=PATCH_SIZE, stride=STRIDE)
    if len(X) > 0:
        X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)
        print(f"  Patches: {len(X)} (train: {len(X_train)}, val: {len(X_val)})")
        
        model = unet_model((PATCH_SIZE, PATCH_SIZE, 6))
        early_stop = callbacks.EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
        reduce_lr = callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=1e-7)
        
        history = model.fit(X_train, y_train, validation_data=(X_val, y_val),
                           epochs=EPOCHS, batch_size=BATCH_SIZE,
                           callbacks=[early_stop, reduce_lr], verbose=1)
        
        # Prédiction U-Net
        unet_prob = predict_sliding(model, image_stack, PATCH_SIZE, STRIDE)
        unet_bin = (unet_prob > 0.5).astype(np.uint8)
        unet_bin = post_process(unet_bin, min_size=30)
        unet_pred = np.where(water, np.nan, unet_bin)
        
        # Sauvegarder U-Net
        out_unet = os.path.join(OUTPUT_DIR, 'U-Net', 'unet_prediction.tif')
        with rasterio.open(out_unet, 'w', **ref_full) as dst:
            dst.write(unet_pred.astype(np.uint8), 1)
        print(f"  ✅ U-Net sauvegardé: {out_unet}")
        
        # Valider U-Net
        if gt_svm is not None:
            metrics = compute_metrics(gt_svm, unet_pred)
            if metrics:
                metrics_dict['U-Net'] = metrics
                print(f"\n  U-Net:")
                print(f"    OA = {metrics['OA']*100:.2f}%")
                print(f"    Kappa = {metrics['Kappa']:.3f}")
                if '1' in metrics['Report']:
                    print(f"    F1-score = {metrics['Report']['1']['f1-score']:.3f}")
    
    # --- Sauvegarde des résultats ---
    print("\n💾 Sauvegarde des résultats...")
    
    # JSON
    json_metrics = {}
    for name, m in metrics_dict.items():
        json_metrics[name] = {
            'OA': float(m['OA']),
            'Kappa': float(m['Kappa']),
            'CM': m['CM'].tolist() if hasattr(m['CM'], 'tolist') else m['CM'],
            'Report': m['Report']
        }
    
    with open(os.path.join(OUTPUT_DIR, 'validation_metrics.json'), 'w') as f:
        json.dump(json_metrics, f, indent=2)
    
    with open(os.path.join(OUTPUT_DIR, 'separability_results.json'), 'w') as f:
        json.dump(sep_results, f, indent=2)
    
    print("  ✅ Métriques sauvegardées")
    
    # --- Figure finale ---
    print("\n📊 Génération de la figure finale...")
    fig, axes = plt.subplots(3, 3, figsize=(18, 18))
    
    # RGB
    rgb = np.stack([nir, red, green], axis=-1)
    rgb = np.clip(rgb * 2, 0, 1)
    axes[0, 0].imshow(rgb)
    axes[0, 0].set_title('RGB (B5-B4-B3)')
    axes[0, 0].axis('off')
    
    # NIBI
    axes[0, 1].imshow(nibi, cmap='viridis', vmin=-0.3, vmax=0.5)
    axes[0, 1].set_title('NIBI')
    axes[0, 1].axis('off')
    
    # NIBI + Otsu
    axes[0, 2].imshow(otsu_full['NIBI']['binary_masked'], cmap='Reds')
    axes[0, 2].set_title('NIBI + Otsu')
    axes[0, 2].axis('off')
    
    # MDBI
    axes[1, 0].imshow(mdbi, cmap='viridis')
    axes[1, 0].set_title('MDBI')
    axes[1, 0].axis('off')
    
    # VrNIR-BI
    axes[1, 1].imshow(vrnir, cmap='viridis')
    axes[1, 1].set_title('VrNIR-BI')
    axes[1, 1].axis('off')
    
    # NDBI
    axes[1, 2].imshow(ndbi, cmap='viridis')
    axes[1, 2].set_title('NDBI')
    axes[1, 2].axis('off')
    
    # U-Net
    if 'U-Net' in metrics_dict:
        axes[2, 0].imshow(unet_pred, cmap='Reds')
        axes[2, 0].set_title('U-Net')
        axes[2, 0].axis('off')
    else:
        axes[2, 0].axis('off')
        axes[2, 0].set_title('U-Net not available')
    
    # Water mask
    axes[2, 1].imshow(water, cmap='Blues')
    axes[2, 1].set_title('Water mask')
    axes[2, 1].axis('off')
    
    # Métriques
    axes[2, 2].axis('off')
    text = "📊 VALIDATION SUMMARY\n" + "="*30 + "\n"
    for name, m in metrics_dict.items():
        text += f"{name}:\n  OA={m['OA']*100:.1f}%  κ={m['Kappa']:.3f}\n"
        if '1' in m['Report']:
            text += f"  F1={m['Report']['1']['f1-score']:.3f}\n"
    axes[2, 2].text(0.1, 0.9, text, fontsize=12, va='top', fontfamily='monospace')
    axes[2, 2].set_title('Performance Metrics')
    
    plt.tight_layout()
    fig_path = os.path.join(OUTPUT_DIR, 'final_comparison.png')
    plt.savefig(fig_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  ✅ Figure finale: {fig_path}")
    
    # --- Résumé final ---
    print("\n" + "="*70)
    print("✅ REPRODUCTION DE L'ARTICLE TERMINÉE")
    print("="*70)
    print(f"\n📁 Résultats dans: {OUTPUT_DIR}")
    print("\n📊 RÉSUMÉ:")
    for name, m in metrics_dict.items():
        print(f"  {name}: OA={m['OA']*100:.2f}%, Kappa={m['Kappa']:.3f}")

if __name__ == '__main__':
    main()
EOF

#chmod +x nibi_article_reproduction.py