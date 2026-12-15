#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
make_ge_points.py  (Termux / Linux)

Genere des points de validation ALEATOIRES STRATIFIES, a interpreter dans Google Earth (KML / KMZ).
Marche sur toute carte de classes a une bande : la classification SVM (1 bati, 2 sol nu, 3 vegetation,
4 eau) ou une carte BINAIRE (par ex. bati = 1, non-bati = 0 : reference binaire, ou NIBI + Otsu).

Principes (validation independante) :
  * les noms des points dans le KML sont neutres (P001, P002 ... numerotes apres melange aleatoire) : la classe de la carte n'apparait
    pas dans Google Earth, pour que l'interpretation visuelle ne soit pas influencee ;
  * la classe de la carte est gardee dans le CSV (colonne map_class) ;
  * un point n'est retenu que si les pixels voisins (fenetre --homog x --homog, 3 par defaut) ont
    la MEME classe : on evite les pixels mixtes de bordure ;
  * --min_dist : distance minimale entre deux points (m), pour les disperser ;
  * --exclude : shapefiles (ROI d'entrainement) dont les points sont tenus a distance (--exclude_buffer m),
    pour que la validation ne reutilise pas les zones d'entrainement.

Sorties (dans --outdir) :
  <nom>_points.kml, <nom>_points.kmz   a ouvrir dans Google Earth
  <nom>_points_blind.csv   id, lon, lat, label (vide), notes  -> a remplir (validation en aveugle)
  <nom>_points_KEY.csv     id, lon, lat, x, y, map_class  -> cle, a ne pas ouvrir avant la fin

Exemples :
  # 200 points sur la carte SVM : 70 bati, 70 sol nu, 30 vegetation, 30 eau
  python make_ge_points.py --map tunis/Sentinel2/svm_tunis_classes.tif --strata 1:70 2:70 3:30 4:30 \
      --name tunis --window tunis/Landsat9/shapefile_utm/xxx.shp --exclude tunis/ROI/*.shp
  # 200 points sur une carte binaire (bati = 1, non-bati = 0)
  python make_ge_points.py --map carte_binaire.tif --strata 1:100 0:100 --name tunis_bin
  python make_ge_points.py --selftest
"""
import argparse, csv, glob, os, sys, zipfile
import numpy as np


def sample_points(arr, strata, homog=3, min_dist_px=0, excl=None, valid=None, seed=0):
    """arr : carte de classes (2D, entiers). strata : {classe: nombre}. Renvoie {classe: [(row, col), ...]}."""
    from scipy.ndimage import minimum_filter, maximum_filter
    a = arr.astype(np.int32)
    ok = np.ones(a.shape, bool) if valid is None else valid.copy()
    if excl is not None:
        ok &= ~excl
    if homog and homog > 1:
        ok &= (minimum_filter(a, size=homog) == maximum_filter(a, size=homog))
    rng = np.random.default_rng(seed)
    chosen, taken = {}, []
    for cls, n in strata.items():
        rr, cc = np.nonzero(ok & (a == cls))
        order = rng.permutation(rr.size)
        pts = []
        for i in order:
            r, c = int(rr[i]), int(cc[i])
            if min_dist_px and any((r - r2) ** 2 + (c - c2) ** 2 < min_dist_px ** 2 for r2, c2 in taken):
                continue
            pts.append((r, c)); taken.append((r, c))
            if len(pts) == n:
                break
        if len(pts) < n:
            print(f"[ATTENTION] classe {cls} : {len(pts)} points seulement sur {n} demandes "
                  f"({int((ok & (a == cls)).sum())} pixels eligibles). Reduisez --homog, --min_dist ou la zone exclue.")
        chosen[cls] = pts
    return chosen


def write_kml(rows, path_kml, name, color="ffff00", date=None, rng=400):
    """rows : liste de (id, lon, lat). KML sans aucune information de classe."""
    rgb = color.lstrip("#")
    kc = "ff" + rgb[4:6] + rgb[2:4] + rgb[0:2]          # KML : aabbggrr
    when = f"<gx:TimeStamp><when>{date}</when></gx:TimeStamp>" if date else ""
    pm = "\n".join(
        f"    <Placemark><name>{i}</name>"
        f"<LookAt>{when}<longitude>{lon:.7f}</longitude><latitude>{lat:.7f}</latitude>"
        f"<altitude>0</altitude><heading>0</heading><tilt>0</tilt><range>{rng:g}</range>"
        f"<altitudeMode>relativeToGround</altitudeMode></LookAt>"
        f"<styleUrl>#pt</styleUrl>"
        f"<Point><coordinates>{lon:.7f},{lat:.7f},0</coordinates></Point></Placemark>"
        for i, lon, lat in rows)
    kml = f"""<?xml version="1.0" encoding="UTF-8"?>
<kml xmlns="http://www.opengis.net/kml/2.2" xmlns:gx="http://www.google.com/kml/ext/2.2">
  <Document>
    <name>{name}</name>
    <Style id="pt"><IconStyle><color>{kc}</color><scale>0.8</scale><Icon><href>http://maps.google.com/mapfiles/kml/shapes/placemark_circle.png</href></Icon></IconStyle>
      <LabelStyle><scale>0.8</scale></LabelStyle></Style>
    <Folder><name>{name} points a interpreter</name>
{pm}
    </Folder>
  </Document>
</kml>
"""
    open(path_kml, "w", encoding="utf-8").write(kml)
    kmz = os.path.splitext(path_kml)[0] + ".kmz"
    with zipfile.ZipFile(kmz, "w", zipfile.ZIP_DEFLATED) as z:
        z.write(path_kml, "doc.kml")
    return kmz


def run(a):
    import rasterio
    from rasterio.warp import transform as warp
    from rasterio.features import rasterize
    from rasterio.mask import mask as rio_mask
    with rasterio.open(a.map) as src:
        if a.window:
            import geopandas as gpd
            g = gpd.read_file(a.window).to_crs(src.crs)
            img, tr = rio_mask(src, g.geometry, crop=True, nodata=src.nodata if src.nodata is not None else 255, filled=True)
            arr = img[0]
            nod = src.nodata if src.nodata is not None else 255
        else:
            arr, tr, nod = src.read(1), src.transform, src.nodata
        crs = src.crs
    valid = np.ones(arr.shape, bool) if nod is None else (arr != nod)
    res = abs(tr.a)
    excl = None
    if a.exclude:
        import geopandas as gpd
        geoms = []
        for pat in a.exclude:
            for f in glob.glob(pat):
                geoms += list(gpd.read_file(f).to_crs(crs).geometry.buffer(a.exclude_buffer))
        if geoms:
            excl = rasterize([(x, 1) for x in geoms if x is not None and not x.is_empty],
                             out_shape=arr.shape, transform=tr, fill=0, dtype="uint8").astype(bool)
            print(f"zone exclue (ROI + {a.exclude_buffer:g} m) : {100 * excl.mean():.1f} % de la fenetre")
    strata = {int(k): int(v) for k, v in (s.split(":") for s in a.strata)}
    chosen = sample_points(arr, strata, a.homog, int(round(a.min_dist / res)), excl, valid, a.seed)
    # 1) tous les points, 2) ordre aleatoire, 3) numerotation P001..Pnnn dans CET ordre :
    # le numero ne renseigne donc pas sur la classe de la carte.
    pts_all = [(cls, r, c) for cls, pts in chosen.items() for r, c in pts]
    perm = np.random.default_rng(a.seed + 1).permutation(len(pts_all))
    pts_all = [pts_all[i] for i in perm]
    rows, table, n = [], [], len(pts_all)
    for k, (cls, r, c) in enumerate(pts_all, start=1):
        x, y = tr * (c + 0.5, r + 0.5)
        lon, lat = warp(crs, "EPSG:4326", [x], [y])
        pid = f"{a.prefix}{k:0{a.digits}d}"
        rows.append((pid, lon[0], lat[0]))
        table.append([pid, f"{lon[0]:.7f}", f"{lat[0]:.7f}", f"{x:.2f}", f"{y:.2f}", cls, ""])
    os.makedirs(a.outdir, exist_ok=True)
    base = os.path.join(a.outdir, f"{a.name}_points")
    kmz = write_kml(rows, base + ".kml", a.name, a.color, a.date, a.lookat_range)
    # CSV AVEUGLE : id, lon, lat, label (vide), notes. Aucune information de la carte.
    with open(base + "_blind.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "lon", "lat", "label", "notes"])
        w.writerows([[t[0], t[1], t[2], "", ""] for t in table])
    # CLE (a ne pas ouvrir avant d'avoir fini l'etiquetage) : classe de la carte
    with open(base + "_KEY.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "lon", "lat", "x", "y", "map_class"])
        w.writerows([t[:6] for t in table])
    print(f"{n} points : {base}.kml / {kmz}\n"
          f"CSV AVEUGLE a remplir : {base}_blind.csv (colonne label : built / barren / vegetation / water)\n"
          f"Cle (classe de la carte), a garder fermee : {base}_KEY.csv")


def selftest():
    rng = np.random.default_rng(1)
    arr = rng.integers(1, 5, (40, 40)).repeat(10, 0).repeat(10, 1)       # blocs homogenes 10x10
    ch = sample_points(arr, {1: 70, 2: 70, 3: 30, 4: 30}, homog=3, min_dist_px=3, seed=0)
    from scipy.ndimage import minimum_filter, maximum_filter
    for k, p in ch.items():
        assert all(arr[r, c] == k for r, c in p)
        assert all(minimum_filter(arr, 3)[r, c] == maximum_filter(arr, 3)[r, c] for r, c in p)
        print(f"classe {k} : {len(p)} points")
    rows = [(f"P{i:03d}", 10 + i * 1e-4, 36 + i * 1e-4) for i in range(5)]
    kmz = write_kml(rows, "/tmp/selftest_points.kml", "selftest")
    import xml.dom.minidom
    xml.dom.minidom.parse("/tmp/selftest_points.kml")
    print("KML valide ;", zipfile.ZipFile(kmz).namelist())
    # carte binaire
    b = (arr > 2).astype(np.uint8)
    cb = sample_points(b, {1: 100, 0: 100}, homog=3, min_dist_px=3, seed=0)
    print("binaire :", {k: len(v) for k, v in cb.items()})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", help="carte de classes (GeoTIFF, une bande)")
    ap.add_argument("--strata", nargs="+", default=["1:70", "2:70", "3:30", "4:30"], metavar="CLASSE:N")
    ap.add_argument("--name", default="site")
    ap.add_argument("--window", help="shapefile de la fenetre (facultatif)")
    ap.add_argument("--exclude", nargs="*", default=[], help="shapefiles (ROI) a eviter, jokers acceptes")
    ap.add_argument("--exclude_buffer", type=float, default=30.0, help="marge autour des ROI exclues (m)")
    ap.add_argument("--homog", type=int, default=3, help="taille de la fenetre d'homogeneite en pixels (1 = sans)")
    ap.add_argument("--min_dist", type=float, default=100.0, help="distance minimale entre points (m)")
    ap.add_argument("--color", default="ffff00", help="couleur UNIQUE des points, RRGGBB (jaune par defaut)")
    ap.add_argument("--prefix", default="P", help="prefixe du nom des points (P -> P001, P002, ...)")
    ap.add_argument("--digits", type=int, default=3, help="nombre de chiffres du numero (3 : P001..P200 ; 2 ne suffit pas pour 200 points)")
    ap.add_argument("--date", default=None, help="AAAA-MM-JJ : date de l'imagerie historique a afficher dans Google Earth Pro (date de la scene Landsat)")
    ap.add_argument("--lookat_range", type=float, default=400.0, help="distance de vue (m) quand on double-clique un point (400 = zoom homogene)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--outdir", default=".")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    if not a.map:
        ap.error("--map est requis")
    run(a)


if __name__ == "__main__":
    main()
