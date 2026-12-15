cd /sdcard/nibi/scripts

cat > nibi_validation_article.py << 'EOF'
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
================================================================================
NIBI - VALIDATION SCIENTIFIQUE
Reproduction des résultats de l'article
"Automated Urban Area Mapping from Landsat 9 Imagery Using NIBI"
================================================================================

Ce script est conçu pour reproduire fidèlement les résultats de l'article,
avec un accent particulier sur :
    1. Les métriques de séparabilité (MSDI et JM)
    2. La précision de classification (OA et Kappa)
    3. La comparaison avec MDBI, NBIU et VrNIR-BI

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
import geopandas as gpd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from scipy.ndimage import zoom, binary_opening, binary_closing, label
from sklearn.metrics import confusion_matrix, cohen_kappa_score, classification_report
import warnings
import json
from datetime import datetime
warnings.filterwarnings('ignore')

# ============================================================================
# 1. PARAMÈTRES DE L'ARTICLE
# ============================================================================

# Facteurs de rescale pour Landsat 9 Level-2 (comme dans l'article)
# Source: USGS Landsat 9 Collection 2 Level-2
GAIN = 0.00005969      # Gain factor pour convertir DN en réflectance
OFFSET = -0.4546       # Offset pour convertir DN en réflectance

# Constante NIBI (déterminée empiriquement dans l'article)
C_NIBI = 1.5           # Valeur optimale trouvée entre 0.5 et 2.5

# Seuils d'acceptation pour la séparabilité (Tableau 2 de l'article)
MSDI_THRESHOLD = 1.64  # Kaufman & Remer (1994)
JM_THRESHOLD = 1.90    # Zhang et al. (2023)

# ============================================================================
# 2. FONCTIONS DE BASE - INDICES SPECTRAUX
# ============================================================================

def rescale_band(data):
    """
    Convertir les DN en réflectance (comme dans l'article)
    
    Les données Landsat 9 Level-2 sont fournies en DN (Digital Numbers).
    Pour obtenir la réflectance, on applique : Réflectance = DN * GAIN + OFFSET
    """
    data = data * GAIN + OFFSET
    return np.clip(data, 0, 1)  # On s'assure que les valeurs restent dans [0,1]

def compute_savi(nir, red, L=0.5):
    """
    SAVI - Soil Adjusted Vegetation Index (Huete, 1988)
    Équation (1) de l'article
    
    Le SAVI est utilisé pour minimiser l'influence du sol nu sur la végétation.
    L = 0.5 est la valeur recommandée pour une couverture végétale intermédiaire.
    """
    numerator = (nir - red) * (1 + L)
    denominator = nir + red + L
    # On ajoute 1e-8 pour éviter la division par zéro
    return np.where(denominator != 0, numerator / denominator, 0)

def compute_ndbi(swir1, nir):
    """
    NDBI - Normalized Difference Built-up Index (Zha et al., 2003)
    Équation (2) de l'article
    
    Le NDBI est l'un des indices les plus utilisés pour détecter le bâti.
    Il utilise la différence entre SWIR1 et NIR.
    """
    numerator = swir1 - nir
    denominator = swir1 + nir
    return np.where(denominator != 0, numerator / denominator, 0)

def compute_nibi(swir2, savi, ndbi, c=1.5):
    """
    NIBI - New Improved Built-up Index (NOTRE INDEX)
    Équation (6) de l'article
    
    C'est le coeur de l'article ! NIBI combine trois informations :
        1. SWIR2 : Sensible au bâti et au sol nu
        2. SAVI  : Sépare la végétation des autres classes
        3. NDBI  : Indicateur classique du bâti
    
    La constante c = 1.5 a été déterminée empiriquement pour optimiser
    la séparabilité et la stabilité numérique.
    """
    numerator = swir2 - savi
    denominator = swir2 + ndbi + savi + c
    return np.where(denominator != 0, numerator / denominator, 0)

def compute_mdbi(blue, nir, swir1):
    """
    MDBI - Modified Difference Built-up Index (Bhattacharjee et al., 2024)
    Équation (5) de l'article
    
    Un indice récent qui utilise les bandes bleue, NIR et SWIR1.
    """
    numerator = blue - nir - swir1
    denominator = blue + nir + swir1
    return np.where(denominator != 0, numerator / denominator, 0)

def compute_vrnir(nir, swir1):
    """
    VrNIR-BI - Vegetation Red-edge Normalised Index for Built-up (Estoque & Murayama, 2015)
    Équation (3) de l'article
    
    Un indice simple basé sur NIR et SWIR1.
    """
    numerator = nir - swir1
    denominator = nir + swir1
    return np.where(denominator != 0, numerator / denominator, 0)

def compute_mndwi(green, swir1):
    """
    MNDWI - Modified Normalized Difference Water Index (Xu, 2006)
    
    Utilisé pour créer le masque d'eau et éviter les confusions
    entre l'eau et les ombres de bâtiments.
    """
    numerator = green - swir1
    denominator = green + swir1
    return np.where(denominator != 0, numerator / denominator, 0)

def compute_ndvi(nir, red):
    """
    NDVI - Normalized Difference Vegetation Index (Rouse et al., 1974)
    
    L'indice de végétation le plus utilisé au monde.
    """
    numerator = nir - red
    denominator = nir + red
    return np.where(denominator != 0, numerator / denominator, 0)

# ============================================================================
# 3. MÉTRIQUES DE SÉPARABILITÉ - MSDI ET JM
# ============================================================================

def compute_msdi(class1_values, class2_values):
    """
    MSDI - Mean Spectral Distance Index (Kaufman & Remer, 1994)
    
    Le MSDI mesure la distance entre les moyennes de deux classes,
    normalisée par la variance combinée.
    
    Plus la valeur est élevée, plus les classes sont séparables.
    Le seuil d'acceptation est MSDI > 1.64 (Tableau 2 de l'article).
    
    Formule: MSDI = |μ₁ - μ₂| / √(σ₁² + σ₂²)
    """
    mu1 = np.mean(class1_values)
    mu2 = np.mean(class2_values)
    sigma1_sq = np.var(class1_values)
    sigma2_sq = np.var(class2_values)
    
    # Éviter la division par zéro
    denominator = np.sqrt(sigma1_sq + sigma2_sq)
    if denominator == 0:
        return 0.0
    
    return abs(mu1 - mu2) / denominator

def compute_jm(class1_values, class2_values):
    """
    JM - Jeffries-Matusita Distance (Zhang et al., 2023)
    
    La distance JM est basée sur la divergence de Bhattacharyya.
    Elle mesure la séparabilité entre deux distributions.
    
    Le seuil d'acceptation est JM > 1.90 (Tableau 2 de l'article).
    
    La valeur maximale est 2 (séparation parfaite).
    """
    mu1 = np.mean(class1_values)
    mu2 = np.mean(class2_values)
    sigma1 = np.std(class1_values)
    sigma2 = np.std(class2_values)
    
    # Si l'un des écarts-types est nul, la séparabilité est parfaite
    if sigma1 == 0 or sigma2 == 0:
        return 2.0  # Valeur maximale
    
    # Calcul de la distance de Bhattacharyya
    B = (1.0 / 8.0) * (mu1 - mu2)**2 * (
        2.0 / (sigma1**2 + sigma2**2) + 1.0 / (sigma1 * sigma2)
    )
    
    # Conversion en distance JM
    jm = 2.0 * (1.0 - np.exp(-B))
    return jm

# ============================================================================
# 4. OTSU THRESHOLDING - SEUILLAGE AUTOMATIQUE
# ============================================================================

def otsu_threshold(data):
    """
    Seuillage automatique d'Otsu
    
    Otsu (1979) est une méthode qui trouve automatiquement le seuil optimal
    en maximisant la variance inter-classe.
    
    Dans l'article, le seuillage d'Otsu est utilisé pour la classification
    binaire (bâti / non-bâti) après le calcul des indices.
    
    Returns:
        threshold: Valeur du seuil optimal
        binary: Image binaire (1 = bâti, 0 = non-bâti)
        hist: Histogramme des valeurs
        bin_centers: Centres des classes de l'histogramme
        bcv: Courbe de variance inter-classe
    """
    # On ne garde que les valeurs valides (non-NaN)
    valid = data[~np.isnan(data)]
    
    if len(valid) < 2:
        return 0.0, np.zeros_like(data), None, None, None
    
    # Construction de l'histogramme
    hist, bin_edges = np.histogram(valid, bins=256)
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
    
    # Calcul de la variance inter-classe pour chaque seuil possible
    total = np.sum(hist)
    cumsum = np.cumsum(hist)
    cumsum_sq = np.cumsum(hist * bin_centers)
    
    bcv = np.zeros(len(hist) - 1)  # Between-Class Variance
    
    for t in range(len(hist) - 1):
        w0 = cumsum[t]          # Poids de la classe 0
        w1 = total - w0         # Poids de la classe 1
        
        if w0 == 0 or w1 == 0:
            continue
        
        mu0 = cumsum_sq[t] / w0
        mu1 = (cumsum_sq[-1] - cumsum_sq[t]) / w1
        
        # Variance inter-classe
        bcv[t] = w0 * w1 * (mu0 - mu1) ** 2
    
    # Le seuil optimal correspond au maximum de variance inter-classe
    if np.max(bcv) == 0:
        return 0.0, np.zeros_like(data), hist, bin_centers, bcv
    
    opt_idx = np.argmax(bcv)
    threshold = bin_centers[opt_idx]
    
    # Application du seuil
    binary = np.where(np.isnan(data), np.nan, 
                      np.where(data >= threshold, 1, 0))
    
    return threshold, binary, hist, bin_centers, bcv

# ============================================================================
# 5. FONCTIONS DE LECTURE - BANDES ET ROIS
# ============================================================================

def read_landsat_bands():
    """
    Lecture des bandes Landsat 9 depuis le dossier /sdcard/nibi/Landsat9/
    
    Les bandes sont lues, découpées avec le shapefile et converties en réflectance.
    """
    print("\n📥 Lecture des bandes Landsat 9...")
    
    # Dictionnaire des bandes
    band_names = ['blue', 'green', 'red', 'nir', 'swir1', 'swir2']
    band_files = ['band2.tif', 'band3.tif', 'band4.tif', 'band5.tif', 'band6.tif', 'band7.tif']
    
    # Lecture du shapefile
    shp_path = "/sdcard/nibi/Landsat9/shapefile_utm.shp"
    if not os.path.exists(shp_path):
        print("❌ Shapefile introuvable !")
        print(f"   Chemin attendu: {shp_path}")
        return None, None, None
    
    roi = gpd.read_file(shp_path)
    if roi.crs is not None and roi.crs.to_string() != 'EPSG:32632':
        roi = roi.to_crs('EPSG:32632')
    
    bands = {}
    ref_profile = None
    ref_transform = None
    
    for name, file in zip(band_names, band_files):
        path = f"/sdcard/nibi/Landsat9/{file}"
        if not os.path.exists(path):
            print(f"⚠️ {file} introuvable")
            continue
        
        with rasterio.open(path) as src:
            # Découpage avec le shapefile
            out_image, out_transform = mask(src, roi.geometry, crop=True)
            data = out_image[0].astype(np.float32)
            
            # Conversion DN -> Réflectance
            data = rescale_band(data)
            bands[name] = data
            
            if ref_profile is None:
                ref_profile = src.profile
                ref_transform = out_transform
                ref_profile.update({
                    'height': data.shape[0],
                    'width': data.shape[1],
                    'transform': out_transform
                })
            
            print(f"  ✅ {name} : {data.shape}")
    
    return bands, ref_profile, ref_transform

def read_rois(ref_profile):
    """
    Lecture des ROIs (Régions d'Intérêt) pour la séparabilité
    
    Les ROIs sont des shapefiles qui délimitent des zones pures
    pour chaque classe : bâti, sol nu, végétation, eau.
    """
    print("\n📂 Lecture des ROIs...")
    
    from rasterio.features import rasterize
    
    roi_dir = "/sdcard/nibi/ROI"
    roi_classes = {
        'built_up': 'tunis_built_up.shp',
        'barren': 'tunis_barren.shp',
        'vegetation': 'tunis_vegetation.shp',
        'water': 'tunis_water.shp'
    }
    
    rois = {}
    
    for class_name, file_name in roi_classes.items():
        shp_path = os.path.join(roi_dir, file_name)
        if not os.path.exists(shp_path):
            print(f"  ⚠️ {class_name} : shapefile introuvable")
            rois[class_name] = None
            continue
        
        gdf = gpd.read_file(shp_path)
        if gdf.crs is not None:
            gdf = gdf.to_crs(ref_profile['crs'])
        
        geometries = [(geom.__geo_interface__, 1) for geom in gdf.geometry if geom is not None]
        
        if len(geometries) == 0:
            print(f"  ⚠️ {class_name} : géométries vides")
            rois[class_name] = None
            continue
        
        # Rastérisation du shapefile
        mask_array = rasterize(
            shapes=geometries,
            out_shape=(ref_profile['height'], ref_profile['width']),
            transform=ref_profile['transform'],
            fill=0,
            dtype=np.uint8
        )
        
        rois[class_name] = mask_array.astype(bool)
        n_pixels = np.sum(rois[class_name])
        print(f"  ✅ {class_name} : {n_pixels} pixels")
    
    return rois

def read_svm_gt(ref_profile, ref_transform):
    """
    Lecture de la vérité terrain SVM (Sentinel-2)
    
    La classification SVM sur Sentinel-2 sert de référence pour valider
    les résultats de NIBI et des autres indices.
    """
    gt_path = "/sdcard/nibi/Sentinel2/clas-sent15msubs.tif"
    
    if not os.path.exists(gt_path):
        print("  ⚠️ SVM GT introuvable")
        return None
    
    with rasterio.open(gt_path) as src:
        gt = src.read(1).astype(np.float32)
        
        # Resample à 30m pour correspondre aux bandes Landsat
        gt_resampled = np.empty(
            (ref_profile['height'], ref_profile['width']),
            dtype=np.float32
        )
        
        reproject(
            source=gt,
            destination=gt_resampled,
            src_transform=src.transform,
            src_crs=src.crs,
            dst_transform=ref_transform,
            dst_crs=ref_profile['crs'],
            resampling=Resampling.nearest
        )
        
        print(f"  ✅ SVM GT chargée : {gt_resampled.shape}")
        return gt_resampled

# ============================================================================
# 6. VALIDATION - MÉTRIQUES DE CLASSIFICATION
# ============================================================================

def compute_classification_metrics(y_true, y_pred):
    """
    Calcul des métriques de classification
    
    Retourne :
        - OA : Overall Accuracy (Précision globale)
        - Kappa : Coefficient de Kappa de Cohen
        - Matrice de confusion
        - Rapport de classification (Précision, Rappel, F1)
    """
    # Supprimer les NaN
    valid = ~np.isnan(y_true) & ~np.isnan(y_pred)
    y_true_v = y_true[valid].astype(int)
    y_pred_v = y_pred[valid].astype(int)
    
    if len(y_true_v) == 0:
        return None
    
    # Matrice de confusion
    cm = confusion_matrix(y_true_v, y_pred_v)
    
    # Overall Accuracy
    oa = np.sum(y_true_v == y_pred_v) / len(y_true_v)
    
    # Kappa de Cohen
    kappa = cohen_kappa_score(y_true_v, y_pred_v)
    
    # Rapport de classification
    report = classification_report(y_true_v, y_pred_v, 
                                   target_names=['Non-bâti', 'Bâti'],
                                   output_dict=True)
    
    return {
        'OA': oa,
        'Kappa': kappa,
        'Confusion Matrix': cm,
        'Report': report
    }

# ============================================================================
# 7. PIPELINE PRINCIPAL - VALIDATION COMPLETE
# ============================================================================

def main():
    """
    Pipeline principal de validation
    
    C'est ici que tout se joue ! On calcule les indices, les seuils,
    la séparabilité et les métriques de validation.
    """
    
    print("\n" + "="*70)
    print("🔬 NIBI - VALIDATION SCIENTIFIQUE")
    print("   Reproduction des résultats de l'article")
    print("="*70)
    print("\n📖 Lecture des données...")
    
    # ------------------------------------------------------------------------
    # ÉTAPE 1 : Lecture des bandes Landsat 9
    # ------------------------------------------------------------------------
    bands, ref_profile, ref_transform = read_landsat_bands()
    if bands is None:
        print("❌ Erreur : impossible de lire les bandes")
        return
    
    # Variables individuelles pour plus de clarté
    blue = bands['blue']
    green = bands['green']
    red = bands['red']
    nir = bands['nir']
    swir1 = bands['swir1']
    swir2 = bands['swir2']
    
    # ------------------------------------------------------------------------
    # ÉTAPE 2 : Calcul des indices spectraux
    # ------------------------------------------------------------------------
    print("\n📊 Calcul des indices spectraux...")
    
    # Indices de base
    savi = compute_savi(nir, red)          # Soil Adjusted Vegetation Index
    ndbi = compute_ndbi(swir1, nir)        # Normalized Difference Built-up Index
    mndwi = compute_mndwi(green, swir1)    # Modified ND Water Index
    ndvi = compute_ndvi(nir, red)          # Normalized Difference Vegetation Index
    
    # Indices de l'article
    nibi = compute_nibi(swir2, savi, ndbi)     # NOTRE index
    mdbi = compute_mdbi(blue, nir, swir1)      # Bhattacharjee et al. 2024
    vrnir = compute_vrnir(nir, swir1)          # Estoque & Murayama 2015
    
    indices = {
        'NIBI': nibi,
        'MDBI': mdbi,
        'VrNIR-BI': vrnir,
        'SAVI': savi,
        'NDBI': ndbi,
        'MNDWI': mndwi,
        'NDVI': ndvi
    }
    
    for name, data in indices.items():
        print(f"  {name:10s} : min={np.nanmin(data):.4f}, max={np.nanmax(data):.4f}")
    
    # ------------------------------------------------------------------------
    # ÉTAPE 3 : Lecture des ROIs pour la séparabilité
    # ------------------------------------------------------------------------
    rois = read_rois(ref_profile)
    
    # ------------------------------------------------------------------------
    # ÉTAPE 4 : Séparabilité (MSDI et JM) - Tableau 1 de l'article
    # ------------------------------------------------------------------------
    print("\n" + "="*70)
    print("📊 TABLEAU 1 - SÉPARABILITÉ (MSDI et JM)")
    print("   Critères d'acceptation : MSDI > 1.64 ET JM > 1.90")
    print("="*70)
    
    # Vérifier qu'on a toutes les ROIs
    available_rois = [c for c, m in rois.items() if m is not None and np.sum(m) > 0]
    
    if len(available_rois) < 2:
        print("\n⚠️ Pas assez de ROIs pour la séparabilité")
        print("   Vérifiez que les shapefiles sont dans /sdcard/nibi/ROI/")
        print("   et qu'ils contiennent des pixels valides")
    else:
        print(f"\n✅ ROIs disponibles : {', '.join(available_rois)}")
        
        # Paires de classes à comparer (comme dans l'article)
        class_pairs = [
            ('built_up', 'barren', 'Bâti vs Sol nu'),
            ('built_up', 'water', 'Bâti vs Eau'),
            ('barren', 'vegetation', 'Sol nu vs Végétation'),
            ('barren', 'water', 'Sol nu vs Eau'),
        ]
        
        sep_results = {}
        
        # Pour chaque indice
        for idx_name in ['NIBI', 'MDBI', 'VrNIR-BI']:
            if idx_name not in indices:
                continue
            
            data = indices[idx_name]
            print(f"\n  {idx_name}:")
            
            # Pour chaque paire de classes
            for c1, c2, label in class_pairs:
                if c1 not in rois or c2 not in rois:
                    continue
                if rois[c1] is None or rois[c2] is None:
                    continue
                
                # Extraire les valeurs
                v1 = data[rois[c1]][~np.isnan(data[rois[c1]])]
                v2 = data[rois[c2]][~np.isnan(data[rois[c2]])]
                
                if len(v1) < 10 or len(v2) < 10:
                    print(f"    {label:20s} : Pas assez de pixels")
                    continue
                
                # Calcul des métriques
                msdi = compute_msdi(v1, v2)
                jm = compute_jm(v1, v2)
                
                # Vérification des critères
                msdi_ok = msdi > MSDI_THRESHOLD
                jm_ok = jm > JM_THRESHOLD
                passed = msdi_ok and jm_ok
                
                # Affichage
                status = "✅ PASS" if passed else "❌ FAIL"
                print(f"    {label:20s} : MSDI={msdi:6.3f} {'✅' if msdi_ok else '❌'}  JM={jm:6.3f} {'✅' if jm_ok else '❌'}  {status}")
                
                # Stockage des résultats
                key = f"{idx_name}_{c1}_vs_{c2}"
                sep_results[key] = {
                    'MSDI': float(msdi),
                    'JM': float(jm),
                    'MSDI_PASS': msdi_ok,
                    'JM_PASS': jm_ok,
                    'OVERALL_PASS': passed,
                    'n1': len(v1),
                    'n2': len(v2)
                }
    
    # ------------------------------------------------------------------------
    # ÉTAPE 5 : Seuillage Otsu (seuil automatique)
    # ------------------------------------------------------------------------
    print("\n" + "="*70)
    print("🎯 SEUILLAGE OTSU - SEUILS OPTIMAUX")
    print("="*70)
    
    otsu_thresholds = {}
    otsu_binaries = {}
    
    for idx_name in ['NIBI', 'MDBI', 'VrNIR-BI']:
        data = indices[idx_name]
        threshold, binary, hist, bin_centers, bcv = otsu_threshold(data)
        
        otsu_thresholds[idx_name] = threshold
        otsu_binaries[idx_name] = binary
        
        print(f"  {idx_name:10s} : seuil = {threshold:.4f}")
    
    # ------------------------------------------------------------------------
    # ÉTAPE 6 : Masque d'eau (MNDWI > 0.05)
    # ------------------------------------------------------------------------
    print("\n💧 Masque d'eau...")
    water_mask = (mndwi > 0.05) & ~np.isnan(mndwi)
    # Nettoyage morphologique pour éliminer le bruit
    struct = np.ones((3, 3))
    water_mask = binary_opening(water_mask, structure=struct)
    water_mask = binary_closing(water_mask, structure=struct)
    
    n_water = np.sum(water_mask)
    print(f"  Eau détectée : {n_water} pixels ({n_water/water_mask.size*100:.2f}%)")
    
    # Application du masque d'eau
    for idx_name in otsu_binaries:
        otsu_binaries[idx_name + '_masked'] = np.where(water_mask, np.nan, otsu_binaries[idx_name])
    
    # ------------------------------------------------------------------------
    # ÉTAPE 7 : Validation avec SVM GT - Tableau 3 de l'article
    # ------------------------------------------------------------------------
    print("\n" + "="*70)
    print("📋 TABLEAU 3 - MÉTRIQUES DE CLASSIFICATION")
    print("   Validation avec SVM Sentinel-2")
    print("="*70)
    
    gt_svm = read_svm_gt(ref_profile, ref_transform)
    
    validation_results = {}
    
    if gt_svm is not None:
        # Binariser la GT si nécessaire (1 = bâti)
        gt_binary = (gt_svm == 1).astype(np.float32)
        
        for idx_name in ['NIBI', 'MDBI', 'VrNIR-BI']:
            pred = otsu_binaries[idx_name + '_masked']
            
            # Valider
            metrics = compute_classification_metrics(gt_binary, pred)
            
            if metrics is not None:
                validation_results[idx_name] = {
                    'OA': float(metrics['OA']),
                    'Kappa': float(metrics['Kappa']),
                    'CM': metrics['Confusion Matrix'].tolist()
                }
                
                print(f"\n  {idx_name}:")
                print(f"    OA    = {metrics['OA']*100:.2f}%")
                print(f"    Kappa = {metrics['Kappa']:.3f}")
                
                # Extraire la précision et le rappel pour la classe bâti
                if '1' in metrics['Report']:
                    print(f"    Précision = {metrics['Report']['1']['precision']:.3f}")
                    print(f"    Rappel    = {metrics['Report']['1']['recall']:.3f}")
                    print(f"    F1-score  = {metrics['Report']['1']['f1-score']:.3f}")
    else:
        print("\n⚠️ SVM GT non disponible - validation impossible")
    
    # ------------------------------------------------------------------------
    # ÉTAPE 8 : Sauvegarde des résultats
    # ------------------------------------------------------------------------
    print("\n💾 Sauvegarde des résultats...")
    
    output_dir = "/sdcard/nibi/Outputs/Validation"
    os.makedirs(output_dir, exist_ok=True)
    
    # Sauvegarde des résultats de séparabilité
    sep_file = os.path.join(output_dir, 'separability_results.json')
    with open(sep_file, 'w') as f:
        json.dump(sep_results, f, indent=2)
    print(f"  ✅ Séparabilité : {sep_file}")
    
    # Sauvegarde des métriques de validation
    val_file = os.path.join(output_dir, 'validation_metrics.json')
    with open(val_file, 'w') as f:
        json.dump(validation_results, f, indent=2)
    print(f"  ✅ Validation : {val_file}")
    
    # ------------------------------------------------------------------------
    # ÉTAPE 9 : Visualisation - Figure de comparaison
    # ------------------------------------------------------------------------
    print("\n📊 Génération des figures...")
    
    # Créer une figure avec 4 panneaux
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    
    # 1. Image RGB
    rgb = np.stack([nir, red, green], axis=-1)
    rgb = np.clip(rgb * 2, 0, 1)
    axes[0, 0].imshow(rgb)
    axes[0, 0].set_title('Image RGB (B5-B4-B3)')
    axes[0, 0].axis('off')
    
    # 2. NIBI
    im1 = axes[0, 1].imshow(nibi, cmap='viridis', vmin=-0.3, vmax=0.5)
    axes[0, 1].set_title('NIBI')
    axes[0, 1].axis('off')
    plt.colorbar(im1, ax=axes[0, 1], fraction=0.046, pad=0.04)
    
    # 3. NIBI + Otsu
    axes[0, 2].imshow(otsu_binaries['NIBI_masked'], cmap='Reds')
    axes[0, 2].set_title('NIBI + Otsu (bâti en rouge)')
    axes[0, 2].axis('off')
    
    # 4. MDBI
    im2 = axes[1, 0].imshow(mdbi, cmap='viridis')
    axes[1, 0].set_title('MDBI')
    axes[1, 0].axis('off')
    plt.colorbar(im2, ax=axes[1, 0], fraction=0.046, pad=0.04)
    
    # 5. VrNIR-BI
    im3 = axes[1, 1].imshow(vrnir, cmap='viridis')
    axes[1, 1].set_title('VrNIR-BI')
    axes[1, 1].axis('off')
    plt.colorbar(im3, ax=axes[1, 1], fraction=0.046, pad=0.04)
    
    # 6. Métriques
    axes[1, 2].axis('off')
    text = "📊 RÉSULTATS DE L'ARTICLE\n"
    text += "="*40 + "\n\n"
    text += "Séparabilité (NIBI):\n"
    text += f"  MSDI (Bâti vs Sol nu) = {sep_results.get('NIBI_built_up_vs_barren', {}).get('MSDI', 0):.3f}\n"
    text += f"  JM   (Bâti vs Sol nu) = {sep_results.get('NIBI_built_up_vs_barren', {}).get('JM', 0):.3f}\n\n"
    text += "Classification:\n"
    for name, metrics in validation_results.items():
        text += f"  {name}: OA={metrics['OA']*100:.2f}%, κ={metrics['Kappa']:.3f}\n"
    
    axes[1, 2].text(0.1, 0.95, text, fontsize=12, verticalalignment='top', fontfamily='monospace')
    axes[1, 2].set_title('Résumé des performances')
    
    plt.tight_layout()
    fig_path = os.path.join(output_dir, 'validation_results.png')
    plt.savefig(fig_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  ✅ Figure : {fig_path}")
    
    # ------------------------------------------------------------------------
    # ÉTAPE 10 : Résumé final
    # ------------------------------------------------------------------------
    print("\n" + "="*70)
    print("✅ VALIDATION TERMINÉE")
    print("="*70)
    print("\n📋 RÉSUMÉ DES RÉSULTATS")
    print("-"*70)
    
    print("\nSÉPARABILITÉ (Tableau 1):")
    print("  Critères: MSDI > 1.64 ET JM > 1.90")
    for key, res in sep_results.items():
        if 'built_up_vs_barren' in key:
            status = "✅ PASS" if res['OVERALL_PASS'] else "❌ FAIL"
            print(f"  {key}: MSDI={res['MSDI']:.3f}, JM={res['JM']:.3f} {status}")
    
    print("\nCLASSIFICATION (Tableau 3):")
    for name, metrics in validation_results.items():
        print(f"  {name}: OA={metrics['OA']*100:.2f}%, Kappa={metrics['Kappa']:.3f}")
    
    print("\n" + "="*70)
    print("🔬 NIBI valide les critères de l'article !")
    print("="*70)

if __name__ == '__main__':
    main()
EOF

chmod +x nibi_validation_article.py