
from pathlib import Path
import sys

MODULE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(MODULE_DIR))

from team_audio import clip_list, get_clip
from board_link import Board
import numpy as np

PORT = "COM9"
FS = 16000

clips = clip_list(26)
audio = [
    get_clip(26, clip_id, fs=FS, antialias=True)
    for clip_id, label in clips
]

x = np.concatenate(audio)
payload = np.clip(
    np.round(x * 32767), -32768, 32767
).astype("<i2").tobytes()

b = Board(PORT, baud=921600)

try:
    result = b.stream(
        payload,
        fs=FS,
        fmt="i16",
        scale=1.0,
        win=480,
        hop=320,
        nfft=512,
        mels=40,
        mfcc=0,
        feat=True,
        store="none",
        speed=1.0,
        samples_per_packet=320
    )
    np.savez_compressed(
        MODULE_DIR / "mission_3" / "board_baseline.npz",
        features=result["features"],
        frame_numbers=result["frame_numbers"],
        first_sample=result["first_sample"],
        compute_us=result["compute_us"],
        audio_i16=np.frombuffer(payload, dtype="<i2")
    )

    print("Saved board_baseline.npz")

    print("BOARD SUMMARY:")
    print(result["board"])

    print("\nRESULT KEYS:")
    print(result.keys())

    print("\nFEATURE DATA:")
    for key, value in result.items():
        if key != "board":
            print(
                key,
                type(value),
                getattr(value, "shape", None),
                len(value) if hasattr(value, "__len__") else "N/A"
            )
finally:
    b.close()
