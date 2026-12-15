#cd /sdcard/nibi/scripts

#cat > nibi_complete_figure3.py << 'EOF'
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
================================================================================
NIBI - COMPLETE FIGURE 3 REPRODUCTION
================================================================================
Reproduit exactement la Figure 3 de l'article :
- Zone aéroport (rec_tunis2.shp) : image + histogramme + variance + binaire
- Toute la scène Tunis (shapefile_utm.shp)
- Validation SVM
- U-Net inclus

Auteur: Rafik Bouhennache
Date: 2024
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
from matplotlib.gridspec import GridSpec
from scipy.ndimage import zoom, binary_opening, binary_closing, label
from sklearn.metrics import confusion_matrix, cohen_kappa_score, classification_report
from sklearn.model_selection import train_test_split
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks, backend as K
import warnings
import json
warnings.filterwarnings('ignore')

# ============================================================================
# 1. CONFIGURATION
# ============================================================================
BASE_DIR = "/sdcard/nibi"
LANDSAT_DIR = os.path.join(BASE_DIR, "Landsat9")
SENTINEL_DIR = os.path.join(BASE_DIR, "Sentinel2")
ROI_DIR = os.path.join(BASE_DIR, "ROI")
OUTPUT_DIR = os.path.join(BASE_DIR, "Outputs/Figure3_Complete")
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(os.path.join(OUTPUT_DIR, "Airport"), exist_ok=True)
os.makedirs(os.path.join(OUTPUT_DIR, "Full_Scene"), exist_ok=True)
os.makedirs(os.path.join(OUTPUT_DIR, "U-Net"), exist_ok=True)

# Landsat 9 rescale
GAIN = 0.00005969
OFFSET = -0.4546
C_NIBI = 1.5

# U-Net parameters
PATCH_SIZE = 128
STRIDE = 64
EPOCHS = 30
BATCH_SIZE = 16

# ============================================================================
# 2. FONCTIONS DE BASE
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

def otsu_threshold(data):
    """Otsu thresholding avec histogramme et variance inter-classe"""
    valid = data[~np.isnan(data)]
    valid = valid[valid > 0.001]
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
        return 0.0, np.zeros_like(data), hist, bin_centers, bcv
    
    opt_idx = np.argmax(bcv)
    threshold = bin_centers[opt_idx]
    binary = np.where(np.isnan(data), np.nan, np.where(data >= threshold, 1, 0))
    
    return threshold, binary, hist, bin_centers, bcv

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
# 3. CHARGEMENT DES DONNÉES
# ============================================================================
def load_data_with_shapefile(shp_name):
    """Charger les données avec un shapefile spécifique"""
    shp_path = os.path.join(LANDSAT_DIR, shp_name)
    if not os.path.exists(shp_path):
        print(f"  ⚠️ {shp_name} non trouvé")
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
    
    # Panchromatique
    pan_path = os.path.join(LANDSAT_DIR, "panband.tif")
    pan = None
    if os.path.exists(pan_path):
        with rasterio.open(pan_path) as src:
            pan_img, pan_tr = mask(src, roi.geometry, crop=True)
            pan = rescale_band(pan_img[0].astype(np.float32))
            pan[pan == 0] = np.nan
    
    return bands, pan, ref_profile

def load_rois(ref_profile):
    """Charger les ROIs"""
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
    gt_path = os.path.join(SENTINEL_DIR, "clas-sent15msubs.tif")
    if not os.path.exists(gt_path):
        return None
    
    with rasterio.open(gt_path) as src:
        gt = src.read(1).astype(np.float32)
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
        return (gt_resampled == 1).astype(np.float32)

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
# 5. FONCTIONS DE FIGURE 3
# ============================================================================
def create_figure3_for_index(index_data, index_name, threshold, binary, output_dir):
    """
    Crée la figure 3 pour un indice spécifique:
    - Image de l'indice (clipée)
    - Histogramme
    - Variance inter-classe
    - Binaire (bâti en rouge, non-bâti en vert)
    """
    fig, axes = plt.subplots(2, 2, figsize=(12, 12))
    
    # 1. Image de l'indice
    vmin, vmax = np.nanpercentile(index_data, [2, 98])
    im1 = axes[0, 0].imshow(index_data, cmap='viridis', vmin=vmin, vmax=vmax)
    axes[0, 0].set_title(f'{index_name} Image')
    axes[0, 0].axis('off')
    plt.colorbar(im1, ax=axes[0, 0], fraction=0.046, pad=0.04)
    
    # 2. Histogramme
    valid = index_data[~np.isnan(index_data)]
    valid = valid[valid > 0.001]
    if len(valid) > 10:
        hist, bin_edges = np.histogram(valid, bins=100)
        bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
        axes[0, 1].bar(bin_centers, hist, width=bin_centers[1]-bin_centers[0],
                      color='steelblue', alpha=0.7)
        axes[0, 1].axvline(threshold, color='red', linestyle='--', linewidth=2,
                          label=f'Otsu = {threshold:.4f}')
        axes[0, 1].set_xlabel('Index Value')
        axes[0, 1].set_ylabel('Frequency')
        axes[0, 1].set_title(f'{index_name} Histogram')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
    else:
        axes[0, 1].text(0.5, 0.5, 'No valid data', ha='center', va='center')
        axes[0, 1].set_title(f'{index_name} Histogram (No data)')
    
    # 3. Variance inter-classe
    # Recalculer pour avoir la courbe complète
    valid_full = index_data[~np.isnan(index_data)]
    valid_full = valid_full[valid_full > 0.001]
    if len(valid_full) > 10:
        hist_full, bin_edges_full = np.histogram(valid_full, bins=256)
        bin_centers_full = (bin_edges_full[:-1] + bin_edges_full[1:]) / 2
        total = np.sum(hist_full)
        cumsum = np.cumsum(hist_full)
        cumsum_sq = np.cumsum(hist_full * bin_centers_full)
        bcv = np.zeros(len(hist_full) - 1)
        for t in range(len(hist_full) - 1):
            w0 = cumsum[t]
            w1 = total - w0
            if w0 == 0 or w1 == 0:
                continue
            mu0 = cumsum_sq[t] / w0
            mu1 = (cumsum_sq[-1] - cumsum_sq[t]) / w1
            bcv[t] = w0 * w1 * (mu0 - mu1) ** 2
        
        axes[1, 0].plot(bin_centers_full[:-1], bcv, color='darkgreen', linewidth=2)
        axes[1, 0].axvline(threshold, color='red', linestyle='--', linewidth=2,
                          label=f'Otsu = {threshold:.4f}')
        axes[1, 0].set_xlabel('Index Value')
        axes[1, 0].set_ylabel('Between-class Variance')
        axes[1, 0].set_title(f'{index_name} Between-class Variance')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
    else:
        axes[1, 0].text(0.5, 0.5, 'No valid data', ha='center', va='center')
        axes[1, 0].set_title(f'{index_name} Variance (No data)')
    
    # 4. Binaire (rouge = bâti, vert = non-bâti)
    rgb = np.zeros((binary.shape[0], binary.shape[1], 3))
    # Non-bâti = vert
    rgb[(binary == 0) & ~np.isnan(binary)] = [0, 0.8, 0]
    # Bâti = rouge
    rgb[(binary == 1) & ~np.isnan(binary)] = [0.9, 0, 0]
    # NaN = blanc
    rgb[np.isnan(binary)] = [1, 1, 1]
    
    axes[1, 1].imshow(rgb)
    axes[1, 1].set_title(f'{index_name} Binary (Red=Built, Green=Non-built)')
    axes[1, 1].axis('off')
    
    # Légende
    legend_elements = [
        Patch(facecolor='red', label='Built-up'),
        Patch(facecolor='green', label='Non-built'),
    ]
    axes[1, 1].legend(handles=legend_elements, loc='lower right', fontsize=10)
    
    plt.tight_layout()
    out_path = os.path.join(output_dir, f'{index_name.lower()}_figure3.png')
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close()
    return out_path

# ============================================================================
# 6. PIPELINE PRINCIPAL
# ============================================================================
def main():
    print("\n" + "="*70)
    print("📄 NIBI - COMPLETE FIGURE 3 REPRODUCTION")
    print("   Zone aéroport + Toute la scène + U-Net")
    print("="*70)
    
    # ========================================================================
    # PARTIE 1: ZONE AÉROPORT (rec_tunis2.shp)
    # ========================================================================
    print("\n" + "="*70)
    print("✈️ PARTIE 1: ZONE AÉROPORT (rec_tunis2.shp)")
    print("="*70)
    
    bands_airport, pan_airport, ref_airport = load_data_with_shapefile("rec_tunis2.shp")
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
    mndwi_a = compute_mndwi(green_a, swir1_a)
    
    indices_airport = {
        'NIBI': nibi_a,
        'MDBI': mdbi_a,
        'VrNIR-BI': vrnir_a,
        'NDBI': ndbi_a
    }
    
    # Otsu et Figure 3 pour chaque indice (aéroport)
    print("\n🎯 Otsu thresholding (zone aéroport):")
    airport_results = {}
    for name, data in indices_airport.items():
        th, binary, hist, bc, bcv = otsu_threshold(data)
        airport_results[name] = {'threshold': th, 'binary': binary}
        print(f"  {name}: threshold = {th:.4f}")
        
        # Créer la figure 3
        out_dir = os.path.join(OUTPUT_DIR, "Airport")
        create_figure3_for_index(data, name, th, binary, out_dir)
        print(f"  ✅ Figure 3 pour {name} sauvegardée")
    
    # ========================================================================
    # PARTIE 2: TOUTE LA SCÈNE (shapefile_utm.shp)
    # ========================================================================
    print("\n" + "="*70)
    print("📊 PARTIE 2: TOUTE LA SCÈNE (shapefile_utm.shp)")
    print("="*70)
    
    bands_full, pan_full, ref_full = load_data_with_shapefile("shapefile_utm.shp")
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
    
    indices_full = {
        'NIBI': nibi,
        'MDBI': mdbi,
        'VrNIR-BI': vrnir,
        'NDBI': ndbi
    }
    
    # Pansharpening NIBI à 15m
    print("\n🔄 Pansharpening NIBI à 15m...")
    if pan_full is not None:
        factor_y = nibi.shape[0] / pan_full.shape[0]
        factor_x = nibi.shape[1] / pan_full.shape[1]
        pan_resampled = zoom(pan_full, (factor_y, factor_x), order=1)
        nibi_15m = nibi * (pan_resampled / np.nanmean(pan_resampled))
        nibi_15m = np.clip(nibi_15m, -0.5, 0.7)
        indices_full['NIBI_15m'] = nibi_15m
        
        out_15m = os.path.join(OUTPUT_DIR, 'Full_Scene', 'nibi_15m.tif')
        with rasterio.open(out_15m, 'w', **ref_full) as dst:
            dst.write(nibi_15m.astype(np.float32), 1)
        print(f"  ✅ NIBI_15m sauvegardé: {out_15m}")
    
    # Otsu sur toute la scène
    print("\n🎯 Otsu thresholding (toute la scène):")
    full_results = {}
    for name, data in indices_full.items():
        if '15m' in name:
            continue
        th, binary, hist, bc, bcv = otsu_threshold(data)
        full_results[name] = {'threshold': th, 'binary': binary}
        print(f"  {name}: threshold = {th:.4f}")
    
    # Masque d'eau
    water = water_mask(mndwi, threshold=0.05)
    print(f"\n💧 Masque d'eau: {np.sum(water)} pixels")
    
    # Appliquer masque d'eau
    for name in full_results:
        full_results[name]['binary_masked'] = np.where(water, np.nan, full_results[name]['binary'])
    
    # ========================================================================
    # PARTIE 3: U-NET
    # ========================================================================
    print("\n" + "="*70)
    print("🧠 PARTIE 3: U-NET")
    print("="*70)
    
    # Utiliser NIBI+Otsu comme masque d'entraînement
    train_mask = full_results['NIBI']['binary_masked'].copy()
    train_mask = np.where(np.isnan(train_mask), 0, train_mask).astype(np.uint8)
    
    image_stack = np.stack([blue, green, red, nir, swir1, swir2], axis=-1)
    image_stack = np.nan_to_num(image_stack, nan=0.0)
    
    # Extraire les patches
    X, y = extract_patches(image_stack, train_mask, patch_size=PATCH_SIZE, stride=STRIDE)
    
    if len(X) > 0:
        X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)
        print(f"  Patches: {len(X)} (train: {len(X_train)}, val: {len(X_val)})")
        
        # Entraîner U-Net
        model = unet_model((PATCH_SIZE, PATCH_SIZE, 6))
        early_stop = callbacks.EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
        reduce_lr = callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=1e-7)
        
        history = model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=EPOCHS,
            batch_size=BATCH_SIZE,
            callbacks=[early_stop, reduce_lr],
            verbose=1
        )
        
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
        
        # Créer Figure 3 pour U-Net (sur zone aéroport)
        # D'abord, clip U-Net sur la zone aéroport
        shp_path = os.path.join(LANDSAT_DIR, "rec_tunis2.shp")
        if os.path.exists(shp_path):
            roi = gpd.read_file(shp_path)
            if roi.crs is not None and roi.crs.to_string() != 'EPSG:32632':
                roi = roi.to_crs('EPSG:32632')
            
            # Rasteriser le masque aéroport
            from rasterio.features import rasterize
            shapes = [(geom.__geo_interface__, 1) for geom in roi.geometry if geom is not None]
            airport_mask = rasterize(
                shapes=shapes,
                out_shape=(unet_pred.shape[0], unet_pred.shape[1]),
                transform=ref_full['transform'],
                fill=0,
                dtype=np.uint8
            ).astype(bool)
            
            # Clipper U-Net sur aéroport
            unet_airport = unet_pred.copy()
            unet_airport[~airport_mask] = np.nan
            
            # Créer Figure 3 pour U-Net (avec seuil 0.5)
            out_dir = os.path.join(OUTPUT_DIR, "Airport")
            create_figure3_for_index(unet_prob, 'U-Net', 0.5, unet_airport, out_dir)
            print(f"  ✅ Figure 3 pour U-Net sauvegardée")
    else:
        print("  ⚠️ Pas de patches, U-Net ignoré")
        unet_pred = None
    
    # ========================================================================
    # PARTIE 4: VALIDATION SVM
    # ========================================================================
    print("\n" + "="*70)
    print("📋 PARTIE 4: VALIDATION SVM")
    print("="*70)
    
    gt_svm = load_svm_gt(ref_full, ref_full['transform'])
    metrics_dict = {}
    
    if gt_svm is not None:
        for name in ['NIBI', 'MDBI', 'VrNIR-BI', 'NDBI']:
            pred = full_results[name]['binary_masked']
            metrics = compute_metrics(gt_svm, pred)
            if metrics:
                metrics_dict[name] = metrics
                print(f"\n  {name}:")
                print(f"    OA = {metrics['OA']*100:.2f}%")
                print(f"    Kappa = {metrics['Kappa']:.3f}")
                if '1' in metrics['Report']:
                    print(f"    F1-score = {metrics['Report']['1']['f1-score']:.3f}")
        
        if unet_pred is not None:
            metrics = compute_metrics(gt_svm, unet_pred)
            if metrics:
                metrics_dict['U-Net'] = metrics
                print(f"\n  U-Net:")
                print(f"    OA = {metrics['OA']*100:.2f}%")
                print(f"    Kappa = {metrics['Kappa']:.3f}")
                if '1' in metrics['Report']:
                    print(f"    F1-score = {metrics['Report']['1']['f1-score']:.3f}")
    
    # ========================================================================
    # PARTIE 5: SAUVEGARDE RÉSULTATS
    # ========================================================================
    print("\n💾 Sauvegarde des résultats...")
    
    # Sauvegarder les métriques
    json_metrics = {}
    for name, m in metrics_dict.items():
        json_metrics[name] = {
            'OA': float(m['OA']),
            'Kappa': float(m['Kappa']),
            'F1': float(m['Report']['1']['f1-score']) if '1' in m['Report'] else None
        }
    
    with open(os.path.join(OUTPUT_DIR, 'metrics.json'), 'w') as f:
        json.dump(json_metrics, f, indent=2)
    
    # ========================================================================
    # PARTIE 6: FIGURE FINALE COMPARATIVE
    # ========================================================================
    print("\n📊 Génération de la figure finale comparative...")
    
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
    axes[0, 2].imshow(full_results['NIBI']['binary_masked'], cmap='Reds')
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
    if unet_pred is not None:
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
    
    # ========================================================================
    # RÉSUMÉ FINAL
    # ========================================================================
    print("\n" + "="*70)
    print("✅ FIGURE 3 REPRODUCTION TERMINÉE")
    print("="*70)
    print(f"\n📁 Résultats dans: {OUTPUT_DIR}")
    print("\n📊 RÉSUMÉ DES MÉTRIQUES:")
    for name, m in metrics_dict.items():
        print(f"  {name}: OA={m['OA']*100:.2f}%, Kappa={m['Kappa']:.3f}")

if __name__ == '__main__':
    main()
#EOF

#chmod +x nibi_complete_figure3.py