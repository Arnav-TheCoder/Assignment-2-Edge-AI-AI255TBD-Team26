
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import csv

ROOT = Path(__file__).resolve().parent

FILES = {
    "int8_scale_1": "int8_scale_1.npz",
    "int8_scale_05": "int8_scale_05.npz",
    "int8_scale_025": "int8_scale_025.npz",
    "int16_8khz_noaa": "int16_8khz_noaa.npz",
}

rows = []

for name, filename in FILES.items():
    d = np.load(ROOT / filename)

    board = d["board"]
    reference = d["reference"]
    labels = d["labels"]

    differences = np.abs(board - reference)

    # Matching-reference heatmap.
    plt.figure(figsize=(13, 6))
    plt.imshow(differences.T, aspect="auto", interpolation="nearest")
    plt.colorbar(label="Absolute difference (dB)")
    plt.xlabel("Frame")
    plt.ylabel("Mel band")
    plt.title(f"{name}: Board vs Matching Laptop Reference")
    plt.tight_layout()
    plt.savefig(ROOT / f"{name}_heatmap.png", dpi=200)
    plt.close()

    for cls in np.unique(labels):
        mask = labels == cls
        error = differences[mask]

        rows.append({
            "configuration": name,
            "class": str(cls),
            "mean_error_db": float(error.mean()),
            "max_error_db": float(error.max()),
            "within_005_percent": float(np.mean(error <= 0.05) * 100)
        })

    print(
        f"{name}: MAE={differences.mean():.8f} dB, "
        f"MAX={differences.max():.8f} dB"
    )

    # Additional 8 kHz comparison against filtered laptop reference.
    if "filtered_reference" in d.files:
        filtered = np.abs(board - d["filtered_reference"])

        plt.figure(figsize=(13, 6))
        plt.imshow(filtered.T, aspect="auto", interpolation="nearest")
        plt.colorbar(label="Absolute difference (dB)")
        plt.xlabel("Frame")
        plt.ylabel("Mel band")
        plt.title("8 kHz No-AA Board vs Filtered Laptop Reference")
        plt.tight_layout()
        plt.savefig(ROOT / "int16_8khz_filtered_reference_heatmap.png", dpi=200)
        plt.close()

        print(
            "8 kHz vs filtered reference:",
            f"MAE={filtered.mean():.6f} dB,",
            f"MAX={filtered.max():.6f} dB"
        )

with open(ROOT / "per_class_feature_errors.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)

print("\nHEATMAPS AND PER-CLASS RESULTS SAVED")
