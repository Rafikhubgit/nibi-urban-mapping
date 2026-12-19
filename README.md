New Improved Built-up Index (NIBI) for Built-up Area Mapping from Landsat 9 Imagery: Evaluation in Three Contrasting Cities

Code and reference data accompanying the manuscript

> R. Bouhennache, *New Improved Built-up Index (NIBI) for Built-up Area Mapping from Landsat 9 Imagery: Evaluation in Three Contrasting Cities*, Remote Sensing Letters (under revision).

NIBI is computed from Landsat 9 Collection 2 Level-2 surface reflectance:

```
NIBI = (rho_SWIR2 - SAVI) / (rho_SWIR2 + NDBI + SAVI + c),      c = 0.8
SAVI = 1.5 (NIR - Red) / (NIR + Red + 0.5)
NDBI = (SWIR1 - NIR) / (SWIR1 + NIR)
```

Reflectance = DN x 2.75e-5 - 0.2 (bands B2, B4, B5, B6, B7). The index is compared with NDBI, MDBI,
VrNIR-BI and VIBI in three cities (Tunis, 4 Jan 2023; Phoenix, 8 Jul 2023; Moscow, 9 Jun 2023) against
(i) a Sentinel-2 SVM map and (ii) about 200 blind-labelled Google Earth points per city.

## Contents

| Script | What it does |
|---|---|
| `ablation_nibi.py` | Contribution of the parts of NIBI -NIBI was compared with SWIR2, NDBI, SAVI, SWIR2 + NDBI and its numerator SWIR2 − SAVI under the same protocol |
| `nibi_pipeline.py` | Shared functions: scene discovery, reflectance, indices, block folds, metrics. Imported by the other scripts. |
| `svm_sentinel2_classify.py` | Sentinel-2 SVM classification (1 built-up, 2 bare soil, 3 vegetation, 4 water) from the ROI polygons. |
| `binarize_svm_map.py` | Four-class SVM map to a built-up / non-built-up GeoTIFF. |
| `separability_msdi_jm.py` | MSDI and Jeffries-Matusita separability between ROI classes. |
| `compare_indices_vs_svm.py` | Indices against the SVM map: thresholds learned by 3 x 3 spatial-block cross-validation, AUC with bootstrap CI, kappa, OA, F1, Otsu baselines. Writes `compare_indices_vs_svm.csv` and `_long.csv`. |
| `make_ge_points.py`, `validate_ge_points_cl1.py`, `crosscheck_ge_vs_map.py` | Google Earth points: blind and key files, validation of the indices and of the SVM map. |
| `nibi_termux.py` | Same processing as `nibi_pipeline.py`, adapted to Termux (smaller memory use). |
| `optimize_c_supervised.py` | Supervised scan of the constant c on the ROI pixels. |
| `ge_metrics.py` | Google Earth points: metrics per index and paired bootstrap of the AUC difference (NIBI minus each other index). Writes `ge_metrics.csv` and `ge_dauc.csv`. |
| `generate_global_map_3sites.py` | Location map of the three sites (Figure 1). |
| `plot_kappa_oa_f1_vs_c.py` | Kappa / OA / F1 as a function of c (choice of c = 0.8). |
| `figure_maps_histograms_v2.py`, `figure_indices_maps_histograms.py`, `make_thr_args.py` | Maps and histograms of the article (NIBI, then the five indices). `make_thr_args.py` turns the comparison CSV into `--thr` arguments. |
| `plot_binary_maps.py` | Binary maps of the five indices against the SVM reference (supplementary material). |
| `unet_supplement.py` | Small U-Net trained on the five Landsat bands with block cross-validation (supplementary material only). |

## Data layout

Scripts expect one folder per city under a base directory:

```
nibi/
  tunis/    Landsat9/ (scene files + shapefile/)   ROI/   Sentinel2/ (svm_tunis_classes.tif)   points_GE/
  phoenix/  ...
  moscow/   ...
```

Landsat 9 scenes are public USGS data and are **not** redistributed here:

| City | Scene | Date |
|---|---|---|
| Tunis | `LC09_L2SP_191035_20230104_20230314_02_T1` | 2023-01-04 |
| Phoenix | `LC09_L2SP_037037_20230708_20230712_02_T1` | 2023-07-08 |
| Moscow | `LC09_L2SP_179021_20230609_20230611_02_T1` | 2023-06-09 |

Sentinel-2 L2A scenes (Copernicus Data Space Ecosystem) used for the SVM reference map, also not redistributed:

| City | Product | Date |
|---|---|---|
| Tunis | `S2B_MSIL2A_20230101T102339_N0510_R065_T32SKF_20240806T223544.SAFE` | 2023-01-01 |
| Phoenix | `S2B_MSIL2A_20230708T175919_N0510_R041_T12SVC_20241016T131052.SAFE` | 2023-07-08 |
| Moscow | `S2B_MSIL2A_20230613T084609_N0510_R107_T37UCB_20240928T073614.SAFE` | 2023-06-13 |

Processing windows (shapefiles): Tunis `shapefile_utm.shp` (whole urban polygon, about 149 km2;
`rec4_tunis.shp` is a rectangular sub-window used as a sensitivity check), Phoenix `rec_phoenix_aeroport.shp`,
Moscow `rec_moscow.shp`.

## Environment

Python 3.11+ with `numpy`, `pandas`, `scipy`, `scikit-learn`, `rasterio`, `geopandas`,
`shapely`, `pyproj`, `matplotlib`, `scikit-image` and `tqdm`; `cartopy` is needed only for the
study-area map (Figure 1) and `torch` only for `unet_supplement.py` (supplementary material).
The exact versions we used are in `environment.yml` and `requirements.txt`.

Anaconda Prompt:

```
conda env create -f environment.yml
conda activate nibi
pip install torch
```

micromamba:

```
micromamba create -f environment.yml
micromamba activate nibi
pip install torch
```

With pip only: `pip install -r requirements.txt`
```

On Windows, if Python exits silently or reports `OMP: Error #15`, set `KMP_DUPLICATE_LIB_OK=TRUE` or
install `torch` in a separate environment (the scripts set it themselves when they can).

## Reproducing the main results

All commands are run from the folder containing the scripts (`E:\nibi` on Windows, `/mnt/sdcard/nibi` on Termux).

```
# 1. Indices against the SVM map (Tunis: whole polygon)
python compare_indices_vs_svm.py --base E:\nibi --window tunis=E:\nibi\tunis\Landsat9\shapefile\shapefile_utm.shp --c 0.8 --variant all --outdir E:\nibi\compare_utm_new

# 2. Binary maps (supplement)
python plot_binary_maps.py --base E:\nibi --cmp E:\nibi\compare_utm_new\compare_indices_vs_svm.csv --window tunis=E:\nibi\tunis\Landsat9\shapefile\shapefile_utm.shp --outdir E:\nibi\figS

# 3. Figure of the NIBI maps and histograms (thresholds from step 1)
python figure_maps_histograms_v2.py --base E:\nibi --out E:\figs --thr tunis=0.0888 phoenix=0.185 moscow=0.0395

# 4. Figure of the five indices
python make_thr_args.py E:\nibi\compare_utm_new\compare_indices_vs_svm.csv
python figure_indices_maps_histograms.py --base E:\nibi --out E:\figs --thr <line printed above>

# 5. U-Net for the supplement (about 3 h on CPU; --reuse reads saved predictions)
python unet_supplement.py --base E:\nibi --cmp E:\nibi\compare_utm_new\compare_indices_vs_svm.csv --window tunis=E:\nibi\tunis\Landsat9\shapefile\shapefile_utm.shp --outdir E:\nibi\figS
```

Use `--variant pure` in step 1 for the pure-pixel (interior) variant. Replace the paths with
`/mnt/sdcard/nibi/...` for Termux/micromamba.

## Which script makes which figure

| Item in the article | Script |
|---|---|
| Figure 1, study sites | `generate_global_map_3sites.py` |
| Figure 2, Tunis (workflow / sample) | made outside the repository, see the caption for data and dates |
| Figure 3, kappa, OA and F1 against c | `plot_kappa_oa_f1_vs_c.py` (values from `optimize_c_supervised.py`) |
| Figure 4, flowchart | drawn in the LaTeX source (TikZ) |
| Figure 5, NIBI maps and histograms | `figure_maps_histograms_v2.py` |
| Figure 6, the five indices | `figure_indices_maps_histograms.py`, thresholds from `compare_indices_vs_svm.py` |
| Table 1, separability | `separability_msdi_jm.py` |
| Table 2, indices against the SVM map | `compare_indices_vs_svm.py` |
| Contribution of the parts of NIBI (Section 3.2, Table S2) | `ablation_nibi.py` |
| Table 3 and the paired bootstrap | `validate_ge_points.py`, then `ge_metrics.py` |
| Supplement, binary maps | `plot_binary_maps.py` |
| Supplement, U-Net | `unet_supplement.py` |

Google Earth validation (after `compare_indices_vs_svm.py`):

```
python ge_metrics.py --cmp compare_utm_new/compare_indices_vs_svm.csv --points tunis=<tunis points csv> phoenix=<phoenix points csv> moscow=<moscow points csv> --outdir ge_out
```

## Notes on the method

- Thresholds are learned on the SVM map with 3 x 3 spatial-block cross-validation (a threshold learned on
  eight blocks is applied to the ninth); polarity is chosen by AUC.
- AUC confidence intervals: 2000 bootstrap resamples; paired bootstrap for differences between indices.
- The SVM map is itself a classification, not ground truth: the Google Earth points (blind labels) are the
  independent check, and the SVM map is compared with them too.
- The U-Net and the binary maps are supplementary material and support no conclusion of the article.

## Citation

See `CITATION.cff`. The archived version of this repository and the reference data have DOIs on Zenodo:
 https://doi.org/10.5281/zenodo.25252625; all versions: https://doi.org/10.5281/zenodo.25252624.
## Licence

Code: MIT (see `LICENSE`). Reference data: CC BY 4.0. Landsat 9 data courtesy of the U.S. Geological Survey;
Sentinel-2 data from the Copernicus programme.
