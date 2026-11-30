
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent

files = [
    ROOT / "mission_4" / "labelled_features.npz",
    ROOT / "mission_3" / "board_baseline.npz",
    ROOT / "mission_3" / "reference_comparison.npz",
]

for path in files:
    print(f"\n{'=' * 60}")
    print("FILE:", path.name)

    if not path.exists():
        print("NOT FOUND")
        continue

    data = np.load(path, allow_pickle=True)

    for key in data.files:
        value = data[key]
        if value.ndim == 0:
            print(f"{key}: {value.item()}")
        else:
            print(
                f"{key}: shape={value.shape}, "
                f"dtype={value.dtype}"
            )
