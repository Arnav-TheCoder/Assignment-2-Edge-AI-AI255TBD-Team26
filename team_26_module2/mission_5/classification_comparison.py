
from pathlib import Path
import numpy as np
import csv
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent

EXPERIMENTS = {
    "int8_scale_1": "int8_scale_1.npz",
    "int8_scale_05": "int8_scale_05.npz",
    "int8_scale_025": "int8_scale_025.npz",
    "int16_8khz_noaa": "int16_8khz_noaa.npz",
}

def clip_vectors(features, labels, clip_ids):
    X, y = [], []

    for cid in np.unique(clip_ids):
        mask = clip_ids == cid
        classes = np.unique(labels[mask])

        if len(classes) != 1:
            raise ValueError(f"Inconsistent labels in clip {cid}")

        frames = features[mask]
        X.append(np.r_[frames.mean(axis=0), frames.std(axis=0)])
        y.append(classes[0])

    return np.asarray(X), np.asarray(y)

def split(y, seed=42):
    rng = np.random.default_rng(seed)
    train, test = [], []

    for cls in np.unique(y):
        ids = rng.permutation(np.where(y == cls)[0])
        n = int(len(ids) * 2 / 3)
        train.extend(ids[:n])
        test.extend(ids[n:])

    return np.array(train), np.array(test)

def evaluate(X, y, train, test):
    mean = X[train].mean(axis=0)
    std = X[train].std(axis=0)
    std[std < 1e-8] = 1.0

    Z = (X - mean) / std
    classes = np.unique(y)

    centroids = np.array([
        Z[train][y[train] == c].mean(axis=0)
        for c in classes
    ])

    distances = np.linalg.norm(
        Z[test, None, :] - centroids[None, :, :],
        axis=2
    )

    predictions = classes[np.argmin(distances, axis=1)]
    return float(np.mean(predictions == y[test]) * 100)

# Load baseline.
labelled = np.load(ROOT.parent / "mission_4" / "labelled_features.npz")
baseline = np.load(ROOT.parent / "mission_3" / "board_baseline.npz")
comparison = np.load(ROOT.parent / "mission_3" / "reference_comparison.npz")

lookup = {
    int(s): i
    for i, s in enumerate(baseline["first_sample"])
}

indices = np.array([
    lookup[int(s)] for s in labelled["first_sample"]
])

baseline_data = (
    comparison["board"][indices],
    comparison["reference"][indices],
    labelled["label"],
    labelled["clip_id"]
)

datasets = {"int16_16k_baseline": baseline_data}

# Load remaining experiments.
for name, filename in EXPERIMENTS.items():
    d = np.load(ROOT / filename)
    datasets[name] = (
        d["board"],
        d["reference"],
        d["labels"],
        d["clip_ids"]
    )

# Generate one fixed clip-level split.
first = next(iter(datasets.values()))
_, common_labels = clip_vectors(first[0], first[2], first[3])
train, test = split(common_labels)

results = []

for name, (board, reference, labels, clip_ids) in datasets.items():
    Xb, yb = clip_vectors(board, labels, clip_ids)
    Xr, yr = clip_vectors(reference, labels, clip_ids)

    if not np.array_equal(yb, common_labels):
        raise ValueError(f"Clip order differs in {name}")

    if not np.array_equal(yr, common_labels):
        raise ValueError(f"Laptop labels differ in {name}")

    board_acc = evaluate(Xb, yb, train, test)
    laptop_acc = evaluate(Xr, yr, train, test)

    results.append({
        "configuration": name,
        "board_accuracy_percent": board_acc,
        "laptop_accuracy_percent": laptop_acc
    })

    print(
        f"{name:24s} "
        f"Board={board_acc:.2f}% "
        f"Laptop={laptop_acc:.2f}%"
    )

with open(ROOT / "classification_comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=results[0].keys())
    writer.writeheader()
    writer.writerows(results)

names = [r["configuration"] for r in results]
board_acc = [r["board_accuracy_percent"] for r in results]
laptop_acc = [r["laptop_accuracy_percent"] for r in results]

x = np.arange(len(names))
width = 0.36

plt.figure(figsize=(12, 6))
plt.bar(x - width/2, board_acc, width, label="Board")
plt.bar(x + width/2, laptop_acc, width, label="Laptop")
plt.xticks(x, names, rotation=25, ha="right")
plt.ylabel("Classification accuracy (%)")
plt.ylim(0, 100)
plt.title("Nearest-Centroid Classification by Configuration")
plt.legend()
plt.tight_layout()
plt.savefig(ROOT / "classification_comparison.png", dpi=200)
plt.close()

print("\nClassification comparison complete.")
