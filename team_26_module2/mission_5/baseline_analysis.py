
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import csv

ROOT = Path(__file__).resolve().parent.parent
OUT = Path(__file__).resolve().parent
OUT.mkdir(exist_ok=True)

labelled = np.load(ROOT / "mission_4" / "labelled_features.npz")
baseline = np.load(ROOT / "mission_3" / "board_baseline.npz")
comparison = np.load(ROOT / "mission_3" / "reference_comparison.npz")

labels = labelled["label"]
clip_ids = labelled["clip_id"]
label_starts = labelled["first_sample"]

board_all = comparison["board"]
laptop_all = comparison["reference"]
board_starts = baseline["first_sample"]

# Match labelled frames to the original Mission 3 feature frames.
start_to_index = {int(s): i for i, s in enumerate(board_starts)}

indices = []
for start in label_starts:
    start = int(start)
    if start not in start_to_index:
        raise ValueError(f"Missing original feature frame at sample {start}")
    indices.append(start_to_index[start])

indices = np.asarray(indices)

board = board_all[indices]
laptop = laptop_all[indices]
difference = np.abs(board - laptop)

print("\nBASELINE FEATURE COMPARISON")
print("---------------------------")
print("Board shape:", board.shape)
print("Laptop shape:", laptop.shape)
print("Mean absolute difference:", float(difference.mean()), "dB")
print("Maximum absolute difference:", float(difference.max()), "dB")
print("95th percentile:", float(np.percentile(difference, 95)), "dB")
print("Within 0.05 dB:", float(np.mean(difference <= 0.05) * 100), "%")

# Per-band comparison.
band_mae = difference.mean(axis=0)
band_max = difference.max(axis=0)

with open(OUT / "baseline_band_errors.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["mel_band", "mean_absolute_error_db", "max_absolute_error_db"])
    for band in range(difference.shape[1]):
        writer.writerow([band, band_mae[band], band_max[band]])

# Per-class comparison.
print("\nPER-CLASS FEATURE ERROR")
print("-----------------------")

class_results = {}

for cls in np.unique(labels):
    mask = labels == cls
    d = difference[mask]
    class_results[str(cls)] = {
        "mae": float(d.mean()),
        "max": float(d.max()),
        "within_005": float(np.mean(d <= 0.05) * 100)
    }
    print(
        f"{str(cls):10s} "
        f"MAE={d.mean():.8f} dB  "
        f"MAX={d.max():.8f} dB  "
        f"within 0.05 dB={np.mean(d <= 0.05)*100:.2f}%"
    )

# Feature-difference heatmap.
plt.figure(figsize=(13, 6))
plt.imshow(difference.T, aspect="auto", interpolation="nearest")
plt.colorbar(label="Absolute feature difference (dB)")
plt.xlabel("Frame")
plt.ylabel("Mel band")
plt.title("Laptop vs ESP32 Feature Difference: 16 kHz int16")
plt.tight_layout()
plt.savefig(OUT / "baseline_difference_heatmap.png", dpi=200)
plt.close()

# Create one mean + standard deviation vector per clip.
def make_clip_vectors(features):
    vectors = []
    clip_labels = []
    unique_clips = np.unique(clip_ids)

    for clip in unique_clips:
        mask = clip_ids == clip
        clip_classes = np.unique(labels[mask])

        if len(clip_classes) != 1:
            raise ValueError(f"Clip {clip} has inconsistent labels")

        frames = features[mask]
        vector = np.concatenate([
            frames.mean(axis=0),
            frames.std(axis=0)
        ])

        vectors.append(vector)
        clip_labels.append(clip_classes[0])

    return (
        np.asarray(vectors, dtype=np.float64),
        np.asarray(clip_labels),
        unique_clips
    )


# Same clip split for laptop and board.
def split_clips(y, seed=42):
    rng = np.random.default_rng(seed)
    train, test = [], []

    for cls in np.unique(y):
        class_indices = np.where(y == cls)[0]
        class_indices = rng.permutation(class_indices)

        n_train = int(len(class_indices) * 2 / 3)
        train.extend(class_indices[:n_train])
        test.extend(class_indices[n_train:])

    return np.asarray(train), np.asarray(test)


def nearest_centroid(X, y, train_idx, test_idx):
    # Fit standardisation on training clips only.
    mean = X[train_idx].mean(axis=0)
    std = X[train_idx].std(axis=0)
    std[std < 1e-8] = 1.0

    X_scaled = (X - mean) / std

    classes = np.unique(y)
    centroids = np.asarray([
        X_scaled[train_idx][y[train_idx] == cls].mean(axis=0)
        for cls in classes
    ])

    distances = np.linalg.norm(
        X_scaled[test_idx, None, :] - centroids[None, :, :],
        axis=2
    )

    predictions = classes[np.argmin(distances, axis=1)]
    accuracy = float(np.mean(predictions == y[test_idx]))

    confusion = np.zeros((len(classes), len(classes)), dtype=int)
    for actual, predicted in zip(y[test_idx], predictions):
        a = np.where(classes == actual)[0][0]
        p = np.where(classes == predicted)[0][0]
        confusion[a, p] += 1

    return accuracy, predictions, classes, confusion


X_board, y, clip_list = make_clip_vectors(board)
X_laptop, y_laptop, _ = make_clip_vectors(laptop)

assert np.array_equal(y, y_laptop)

train_idx, test_idx = split_clips(y)

board_acc, board_pred, classes, board_cm = nearest_centroid(
    X_board, y, train_idx, test_idx
)

laptop_acc, laptop_pred, _, laptop_cm = nearest_centroid(
    X_laptop, y, train_idx, test_idx
)

print("\nNEAREST-CENTROID CLASSIFICATION")
print("--------------------------------")
print("Training clips:", len(train_idx))
print("Testing clips:", len(test_idx))
print("Board accuracy:", round(board_acc * 100, 2), "%")
print("Laptop accuracy:", round(laptop_acc * 100, 2), "%")

# Save confusion matrices.
for name, matrix in [
    ("board", board_cm),
    ("laptop", laptop_cm)
]:
    plt.figure(figsize=(7, 6))
    plt.imshow(matrix, interpolation="nearest")
    plt.colorbar(label="Clip count")
    plt.xticks(range(len(classes)), classes, rotation=45)
    plt.yticks(range(len(classes)), classes)
    plt.xlabel("Predicted class")
    plt.ylabel("Actual class")
    plt.title(f"{name.title()} Nearest-Centroid Confusion Matrix")
    plt.tight_layout()
    plt.savefig(OUT / f"{name}_confusion_matrix.png", dpi=200)
    plt.close()

np.savez_compressed(
    OUT / "baseline_classification.npz",
    train_indices=train_idx,
    test_indices=test_idx,
    classes=classes,
    board_accuracy=board_acc,
    laptop_accuracy=laptop_acc,
    board_confusion=board_cm,
    laptop_confusion=laptop_cm
)

print("\nFILES CREATED")
print("baseline_band_errors.csv")
print("baseline_difference_heatmap.png")
print("board_confusion_matrix.png")
print("laptop_confusion_matrix.png")
print("baseline_classification.npz")
print("\nBASELINE ANALYSIS COMPLETE")
