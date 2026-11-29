
from pathlib import Path
import sys
import csv
import numpy as np

MODULE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(MODULE_DIR))

from team_audio import get_clip
from board_link import Board

TEAM = 26
PORT = "COM9"
BAUD = 921600
SECONDS = 10

OUT = Path(__file__).resolve().parent
RESULTS = OUT / "realtime_results.csv"


def make_payload(fs, fmt):
    x = np.tile(
        get_clip(TEAM, 0, fs=fs, antialias=True),
        SECONDS
    )

    if fmt == "f32":
        return x.astype("<f4").tobytes()

    if fmt == "i16":
        return np.clip(
            np.rint(x * 32767), -32768, 32767
        ).astype("<i2").tobytes()

    if fmt == "i8":
        return np.clip(
            np.rint(x * 127), -128, 127
        ).astype(np.int8).tobytes()


def main():
    rows = []

    tests = [
        (16000, "f32"),
        (16000, "i16"),
        (16000, "i8"),
        (8000, "i16"),
        (8000, "i8"),
    ]

    for fs, fmt in tests:
        payload = make_payload(fs, fmt)

        b = Board(PORT, baud=BAUD)

        try:
            r = b.stream(
                payload,
                fs=fs,
                fmt=fmt,
                feat=False,
                store="none",
                speed=1.0,
                samples_per_packet=320
            )

            summary = r.get("board") or {}

            row = {
                "fs": fs,
                "format": fmt,
                "required_Bps": fs * {
                    "f32": 4,
                    "i16": 2,
                    "i8": 1
                }[fmt],
                "bytes_sent": r["bytes_sent"],
                "packets_sent": r["packets_sent"],
                "frames_ok": summary.get("frames_ok"),
                "seq_gaps": summary.get("seq_gaps"),
                "bad_crc": summary.get("bad_crc"),
                "board_ms": summary.get("ms"),
                "lag_s": r.get("lag_s"),
                "lost_features": r.get("lost_features")
            }

            rows.append(row)
            print(row)

        finally:
            b.close()

    with RESULTS.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    print("\nSaved:", RESULTS)


if __name__ == "__main__":
    main()
