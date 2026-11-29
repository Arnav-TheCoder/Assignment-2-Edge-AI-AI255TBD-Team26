
from pathlib import Path
import sys
import csv

import numpy as np
import matplotlib.pyplot as plt

MODULE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(MODULE_DIR))

from team_audio import clip_list, get_clip

TEAM = 26
OUT = Path(__file__).resolve().parent
PLOTS = OUT / "plots"
PLOTS.mkdir(parents=True, exist_ok=True)

RESULTS = OUT / "quantisation_results.csv"


# --------------------------------------------------
# Quantisation
# --------------------------------------------------

def quantise(x, bits=16, scale=1.0):
    if bits not in (8, 16):
        raise ValueError("bits must be 8 or 16")

    if scale <= 0:
        raise ValueError("scale must be positive")

    qmax = 2 ** (bits - 1) - 1
    qmin = -(2 ** (bits - 1))

    q = np.clip(
        np.rint(x / scale * qmax),
        qmin,
        qmax
    )

    if bits == 16:
        return q.astype("<i2")

    return q.astype(np.int8)


def pack(x, bits=16, scale=1.0):
    return quantise(x, bits, scale).tobytes()


def unpack(data, bits=16, scale=1.0):
    qmax = 2 ** (bits - 1) - 1

    if bits == 16:
        q = np.frombuffer(data, dtype="<i2")
    elif bits == 8:
        q = np.frombuffer(data, dtype=np.int8)
    else:
        raise ValueError("bits must be 8 or 16")

    return q.astype(np.float32) * scale / qmax


def sqnr_db(original, reconstructed):
    signal_power = np.mean(np.square(original))
    error_power = np.mean(np.square(original - reconstructed))

    if error_power == 0:
        return float("inf")

    if signal_power == 0:
        return float("-inf")

    return 10 * np.log10(signal_power / error_power)


# --------------------------------------------------
# Select clips
# --------------------------------------------------

clips = clip_list(TEAM)

silence_items = [
    (clip_id, label)
    for clip_id, label in clips
    if label == "_silence"
]

word_items = [
    (clip_id, label)
    for clip_id, label in clips
    if label not in ("_silence", "_unknown")
]

if not silence_items or not word_items:
    raise RuntimeError("Could not find silence and word clips")

silence_id = silence_items[0][0]
word_id = word_items[0][0]

silence = get_clip(
    TEAM, silence_id, fs=16000, antialias=True
).astype(np.float32)

word = get_clip(
    TEAM, word_id, fs=16000, antialias=True
).astype(np.float32)


# --------------------------------------------------
# Quantisation experiments
# --------------------------------------------------

rows = []

tests = [
    ("word", word, 16, 1.0),
    ("word", word, 8, 1.0),
    ("word", word, 8, 0.5),
    ("word", word, 8, 0.25),
    ("word", word, 8, 0.1),
    ("silence", silence, 16, 1.0),
    ("silence", silence, 8, 1.0),
    ("silence", silence, 8, 0.5),
    ("silence", silence, 8, 0.25),
    ("silence", silence, 8, 0.1),
]

for name, x, bits, scale in tests:
    packed = pack(x, bits, scale)
    reconstructed = unpack(packed, bits, scale)

    qmax = 2 ** (bits - 1) - 1
    qmin = -(2 ** (bits - 1))
    q = quantise(x, bits, scale)

    clipped = np.mean((x / scale * qmax < qmin) |
                      (x / scale * qmax > qmax)) * 100

    row = {
        "clip": name,
        "bits": bits,
        "scale": scale,
        "sqnr_db": sqnr_db(x, reconstructed),
        "max_abs_error": float(np.max(np.abs(x - reconstructed))),
        "clipped_percent": float(clipped),
        "original_bytes": x.nbytes,
        "packed_bytes": len(packed)
    }

    rows.append(row)
    print(row)


with RESULTS.open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)


# --------------------------------------------------
# Spectrum helpers
# --------------------------------------------------

def plot_spectrum(x, fs, title, filename):
    x = np.asarray(x, dtype=np.float32)
    x = x - np.mean(x)

    window = np.hanning(len(x))
    spectrum = np.abs(np.fft.rfft(x * window))
    frequencies = np.fft.rfftfreq(len(x), 1 / fs)

    db = 20 * np.log10(np.maximum(spectrum, 1e-12))

    plt.figure(figsize=(10, 4))
    plt.plot(frequencies, db)
    plt.xlabel("Frequency (Hz)")
    plt.ylabel("Magnitude (dB)")
    plt.title(title)
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(PLOTS / filename, dpi=160)
    plt.close()

    # Print the strongest non-DC peaks
    indices = np.argsort(spectrum[1:])[-8:] + 1
    indices = indices[np.argsort(spectrum[indices])[::-1]]

    print("\n", title)
    for i in indices[:8]:
        print(
            f"Peak: {frequencies[i]:.2f} Hz, "
            f"{db[i]:.2f} dB"
        )

    return frequencies, spectrum


# --------------------------------------------------
# Anti-aliasing experiment
# --------------------------------------------------

silence_48k = get_clip(
    TEAM, silence_id, fs=48000, antialias=False
)

silence_8k_no_filter = get_clip(
    TEAM, silence_id, fs=8000, antialias=False
)

silence_8k_filtered = get_clip(
    TEAM, silence_id, fs=8000, antialias=True
)

plot_spectrum(
    silence_48k,
    48000,
    "Silence clip at 48 kHz",
    "silence_48k.png"
)

plot_spectrum(
    silence_8k_no_filter,
    8000,
    "Silence clip at 8 kHz without anti-aliasing",
    "silence_8k_no_filter.png"
)

plot_spectrum(
    silence_8k_filtered,
    8000,
    "Silence clip at 8 kHz with anti-aliasing",
    "silence_8k_filtered.png"
)


# --------------------------------------------------
# Aliasing frequency helper
# --------------------------------------------------

def alias_frequency(true_frequency, sampling_rate):
    folded = abs(
        true_frequency -
        round(true_frequency / sampling_rate) * sampling_rate
    )

    if folded > sampling_rate / 2:
        folded = sampling_rate - folded

    return folded


print("\nExpected alias examples:")
for frequency in (5000, 6000, 7000, 9000, 11000):
    print(
        frequency,
        "Hz ->",
        alias_frequency(frequency, 8000),
        "Hz at 8 kHz sampling"
    )

print("\nSaved CSV:", RESULTS)
print("Saved plots:", PLOTS)
