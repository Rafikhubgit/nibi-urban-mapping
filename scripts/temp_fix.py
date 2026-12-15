with open('nibi_pipeline_complet.py', 'r') as f:
    lines = f.readlines()

# Trouver la ligne avec le return et ajouter binary
for i, line in enumerate(lines):
    if 'return threshold, binary, hist, bin_centers, bcv' in line:
        # Vérifier si la ligne précédente définit binary
        if 'binary =' not in ''.join(lines[max(0,i-5):i]):
            # Ajouter la définition de binary avant le return
            lines.insert(i, '    binary = np.where(np.isnan(data), np.nan, np.where(data >= threshold, 1, 0))\n')
            break

with open('nibi_pipeline_complet.py', 'w') as f:
    f.writelines(lines)

print("✅ Correction appliquée")
