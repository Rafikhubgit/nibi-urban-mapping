# ... (copier tout le script ici) ...

# Remplacer la sauvegarde JSON par :
import json
import numpy as np

def convert_to_serializable(obj):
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

# Sauvegarde
with open(os.path.join(OUTPUT_DIR, 'validation_metrics.json'), 'w') as f:
    json_metrics = {}
    for name, m in metrics_dict.items():
        json_metrics[name] = {
            'OA': float(m['OA']),
            'Kappa': float(m['Kappa']),
            'CM': m['CM'].tolist() if hasattr(m['CM'], 'tolist') else m['CM'],
            'Report': convert_to_serializable(m['Report'])
        }
    json.dump(convert_to_serializable(json_metrics), f, indent=2)

with open(os.path.join(OUTPUT_DIR, 'separability_results.json'), 'w') as f:
    json.dump(convert_to_serializable(sep_results), f, indent=2)
