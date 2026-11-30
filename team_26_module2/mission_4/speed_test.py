
from pathlib import Path
import sys
import numpy as np
import csv

MODULE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(MODULE_DIR))

from team_audio import clip_list, get_clip
from board_link import Board

PORT = "COM9"
BAUD = 921600
FS = 16000
SAMPLES_PER_PACKET = 320

clips = clip_list(26)
audio = [
    get_clip(26, clip_id, fs=FS, antialias=True)
    for clip_id, label in clips
]

x = np.concatenate(audio)
payload = np.clip(
    np.round(x * 32767), -32768, 32767
).astype("<i2").tobytes()

speeds = [40.0, 48.0, 64.0, 80.0, 100.0]

results = []

for speed in speeds:
    print(f"\nTesting speed: {speed}x")

    b = Board(PORT, baud=BAUD)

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
            speed=speed,
            samples_per_packet=SAMPLES_PER_PACKET
        )

        board = result["board"]

        row = {
            "speed": speed,
            "packets_sent": result["packets_sent"],
            "frames_ok": board["frames_ok"],
            "samples": board["samples"],
            "features": board["features"],
            "seq_gaps": board["seq_gaps"],
            "bad_crc": board["bad_crc"],
            "bad_len": board["bad_len"],
            "uart_errors": board["uart_errors"],
            "avg_us": board["avg_us"],
            "max_us": board["max_us"],
            "ms": board["ms"]
        }

        results.append(row)
        print(row)

    finally:
        b.close()

output = MODULE_DIR / "mission_4" / "speed_results.csv"

with open(output, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=results[0].keys())
    writer.writeheader()
    writer.writerows(results)

print("\nSAVED:", output)
