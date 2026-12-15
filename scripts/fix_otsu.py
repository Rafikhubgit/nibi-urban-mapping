import re

# Lire le fichier
with open('nibi_pipeline_complet.py', 'r') as f:
    content = f.read()

# Trouver et corriger la fonction otsu_threshold
# Remplacer la fonction entière par une version corrigée
new_otsu = '''
def otsu_threshold(data):
    """Otsu's automatic thresholding with histogram and between-class variance."""
    valid = data[~np.isnan(data)]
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
'''

# Remplacer l'ancienne fonction
pattern = r'def otsu_threshold\(data\).*?(?=\n\ndef |\n\n\#|\Z)'
content = re.sub(pattern, new_otsu, content, flags=re.DOTALL)

# Écrire le fichier corrigé
with open('nibi_pipeline_complet.py', 'w') as f:
    f.write(content)

print("✅ Fonction otsu_threshold corrigée")
