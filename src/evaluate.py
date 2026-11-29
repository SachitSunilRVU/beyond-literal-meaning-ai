"""Optional evaluation utility: inspect test results and export concise metrics."""
from pathlib import Path
import json
ROOT=Path(__file__).resolve().parents[1]
path=ROOT/"reports"/"baseline_metrics.json"
if not path.exists():
    print("No metrics yet. Run training first.")
else:
    data=json.loads(path.read_text())
    print(f"Accuracy: {data['accuracy']:.3f}\nMacro F1: {data['macro_f1']:.3f}\nWeighted F1: {data['weighted_f1']:.3f}")
    print("Counts:", data["class_distribution"])
