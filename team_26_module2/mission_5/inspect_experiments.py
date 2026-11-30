
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent

files = [
    "int8_scale_1.npz",
    "int8_scale_05.npz",
    "int8_scale_025.npz",
    "int16_8khz_noaa.npz",
]

for filename in files:
    path = ROOT / filename
    print("\n", "=" * 55)
    print(filename)

    data = np.load(path, allow_pickle=True)

    for key in data.files:
        value = data[key]
        if value.ndim == 0:
            print(key, "=", value.item())
        else:
            print(key, "=", value.shape, value.dtype)
