
from pathlib import Path
import sys
import numpy as np

MODULE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(MODULE_DIR))

from team_audio import clip_list, get_clip
from board_link import Board

TEAM = 26
PORT = "COM9"
BAUD = 921600

FS = 16000
SAMPLES_PER_CLIP = 16000
SAMPLES_PER_PACKET = 320
WIN = 480
HOP = 320

# Generate all 144 original clips in their fixed order.
clips = clip_list(TEAM)
audio = [
    get_clip(TEAM, clip_id, fs=FS, antialias=True)
    for clip_id, label in clips
]

labels_by_id = {clip_id: label for clip_id, label in clips}

x = np.concatenate(audio)

payload = np.clip(
    np.round(x * 32767), -32768, 32767
).astype("<i2").tobytes()

print("Clips:", len(clips))
print("Audio samples:", len(x))
print("Audio duration:", len(x) / FS, "seconds")

# Run the complete dataset at the required real-time speed.
b = Board(PORT, baud=BAUD)

try:
    result = b.stream(
        payload,
        fs=FS,
        fmt="i16",
        scale=1.0,
        win=WIN,
        hop=HOP,
        nfft=512,
        mels=40,
        mfcc=0,
        feat=True,
        store="none",
        speed=1.0,
        samples_per_packet=SAMPLES_PER_PACKET
    )
finally:
    b.close()

board = result["board"]

print("\nBOARD SUMMARY:")
print(board)

print("\nFEATURE SHAPE:", result["features"].shape)
print("EXPECTED FEATURES:", result["expected_features"])
print("LOST FEATURES:", result["lost_features"])

# No-loss validation.
assert board["seq_gaps"] == 0
assert board["bad_crc"] == 0
assert board["bad_len"] == 0
assert board["uart_errors"] == 0
assert board["samples"] == len(x)

features = result["features"]
starts = result["first_sample"]

# Assign labels using original sample positions.
X = []
y = []
clip_ids = []
first_samples = []
frame_numbers = []

for i, start in enumerate(starts):
    clip_id = int(start // SAMPLES_PER_CLIP)

    if clip_id not in labels_by_id:
        continue

    clip_start = clip_id * SAMPLES_PER_CLIP
    clip_end = clip_start + SAMPLES_PER_CLIP

    # Discard frames crossing a clip boundary.
    if start < clip_start or start + WIN > clip_end:
        continue

    X.append(features[i])
    y.append(labels_by_id[clip_id])
    clip_ids.append(clip_id)
    first_samples.append(start)
    frame_numbers.append(result["frame_numbers"][i])

X = np.asarray(X, dtype=np.float32)
y = np.asarray(y)
clip_ids = np.asarray(clip_ids, dtype=np.int32)
first_samples = np.asarray(first_samples, dtype=np.int64)
frame_numbers = np.asarray(frame_numbers, dtype=np.int64)

# Every one-second clip should contribute 49 complete frames.
assert len(X) == 144 * 49, (
    f"Expected 7056 valid frames, got {len(X)}"
)

output = Path(__file__).resolve().parent / "labelled_features.npz"

np.savez_compressed(
    output,
    features=X,
    label=y,
    clip_id=clip_ids,
    first_sample=first_samples,
    frame_number=frame_numbers,
    fs=FS,
    win=WIN,
    hop=HOP,
    nfft=512,
    mels=40,
    team=TEAM
)

print("\nDATASET CREATED")
print("Output:", output)
print("Feature matrix:", X.shape)
print("Labels:", len(y))
print("Unique clips:", len(np.unique(clip_ids)))

print("\nFRAMES PER CLASS:")
for label in sorted(set(y)):
    print(label, int(np.sum(y == label)))

print("\nPASS: Dataset generated with no packet loss.")
