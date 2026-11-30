
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
data = np.load(HERE / "board_baseline.npz")

board = data["features"].astype(np.float32)
first_samples = data["first_sample"].astype(int)
audio_i16 = data["audio_i16"]

FS = 16000
WIN = 480
NFFT = 512
MELS = 40

# Reproduce the board's int16 dequantisation.
audio = audio_i16.astype(np.float32) / np.float32(32767.0)

# Symmetric Hann window.
window = np.hanning(WIN).astype(np.float32)

# HTK mel conversion, matching features.h.
def hz2mel(f):
    return 2595.0 * np.log10(1.0 + f / 700.0)

def mel2hz(m):
    return 700.0 * (10.0 ** (m / 2595.0) - 1.0)

m0 = hz2mel(20.0)
m1 = hz2mel(FS / 2.0)

edges = np.array([
    mel2hz(m0 + (m1 - m0) * i / (MELS + 1))
    for i in range(MELS + 2)
])

nb = NFFT // 2 + 1
melw = np.zeros((MELS, nb), dtype=np.float32)

for m in range(MELS):
    for k in range(nb):
        f = k * FS / NFFT
        lo, ce, hi = edges[m:m + 3]

        if f > lo and f <= ce:
            w = (f - lo) / (ce - lo)
        elif f > ce and f < hi:
            w = (hi - f) / (hi - ce)
        else:
            w = 0.0

        melw[m, k] = np.float32(w)

reference = np.zeros((len(first_samples), MELS), dtype=np.float32)

for i, start in enumerate(first_samples):
    frame = audio[start:start + WIN]

    if len(frame) != WIN:
        raise ValueError(f"Incomplete frame at index {i}, start={start}")

    frame = (frame * window).astype(np.float32)

    padded = np.zeros(NFFT, dtype=np.float32)
    padded[:WIN] = frame

    spectrum = np.fft.rfft(padded)
    power = (
        spectrum.real ** 2 + spectrum.imag ** 2
    ).astype(np.float32) / np.float32(NFFT)

    mel = np.zeros(MELS, dtype=np.float32)

    for m in range(MELS):
        s = np.float32(0.0)
        for k in range(nb):
            s += melw[m, k] * power[k]

        mel[m] = np.float32(
            10.0 * np.log10(max(float(s), 1e-10))
        )

    reference[i] = mel

# Compare board and NumPy outputs.
diff = np.abs(board - reference)

print("\nNUMERICAL ACCURACY")
print("------------------")
print("Board shape:", board.shape)
print("Reference shape:", reference.shape)
print("Mean absolute difference:", float(np.mean(diff)), "dB")
print("Maximum absolute difference:", float(np.max(diff)), "dB")
print("95th percentile difference:", float(np.percentile(diff, 95)), "dB")
print("Values within 0.05 dB:", float(np.mean(diff <= 0.05) * 100), "%")

if np.max(diff) <= 0.05:
    print("\nPASS: Every feature is within 0.05 dB.")
else:
    print("\nFAIL: Some features exceed 0.05 dB.")

np.savez_compressed(
    HERE / "reference_comparison.npz",
    reference=reference,
    board=board,
    absolute_difference=diff
)
