#!/usr/bin/env python
"""Regroupe les scripts par role en ZIP pour le depot Zenodo (Windows, Linux, Termux).

Usage :  python make_zenodo_zips.py [--src DOSSIER_DES_SCRIPTS] [--out DOSSIER_SORTIE]
Un fichier absent est signale et ignore. nibi_pipeline.py et compare_indices_vs_svm.py sont inclus
dans chaque ZIP qui en a besoin (les scripts s'importent entre eux).
"""
import argparse, os, zipfile

ROLES = {
 "1_core_pipeline.zip": ["nibi_pipeline.py", "nibi_termux.py", "svm_sentinel2_classify.py", "binarize_svm_map.py",
                         "compare_indices_vs_svm.py", "optimize_c_supervised.py"],
 "2_separability_ablation.zip": ["separability_msdi_jm.py", "ablation_nibi.py", "nibi_pipeline.py", "compare_indices_vs_svm.py"],
 "3_validation_google_earth.zip": ["make_ge_points.py", "validate_ge_points_cl1.py", "crosscheck_ge_vs_map.py",
                                   "ge_metrics.py", "compare_indices_vs_svm.py", "nibi_pipeline.py"],
 "4_figures.zip": ["generate_global_map_3sites.py", "plot_kappa_oa_f1_vs_c.py", "figure_maps_histograms_v2.py",
                   "figure_indices_maps_histograms.py", "nibi_pipeline.py", "compare_indices_vs_svm.py"],
 "5_supplement.zip": ["plot_binary_maps.py", "unet_supplement.py", "nibi_pipeline.py", "compare_indices_vs_svm.py"],
}
ap = argparse.ArgumentParser()
ap.add_argument("--src", default="."); ap.add_argument("--out", default="zenodo_zips")
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
for z, files in ROLES.items():
    with zipfile.ZipFile(os.path.join(a.out, z), "w", zipfile.ZIP_DEFLATED) as zf:
        ok = []
        for f in files:
            p = os.path.join(a.src, f)
            if os.path.isfile(p): zf.write(p, f); ok.append(f)
            else: print("  ABSENT, ignore :", f)
    print(z, "->", len(ok), "fichiers :", ", ".join(ok))