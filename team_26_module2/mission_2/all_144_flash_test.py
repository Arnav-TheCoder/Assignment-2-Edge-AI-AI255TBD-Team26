
from pathlib import Path
import sys
import json
import zlib
import numpy as np

MODULE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(MODULE_DIR))

from team_audio import clip_list, get_clip
from board_link import Board

TEAM = 26
PORT = "COM9"
BAUD = 921600
FS = 16000
SCALE = 1.0

OUT = Path(__file__).resolve().parent
OUT.mkdir(parents=True, exist_ok=True)

def main():
    clips = clip_list(TEAM)
    print(f"Preparing {len(clips)} clips...")

    audio = [
        get_clip(TEAM, clip_id, fs=FS, antialias=True)
        for clip_id, label in clips
    ]

    x = np.concatenate(audio)
    q = np.clip(np.round(x / SCALE * 32767), -32768, 32767)
    payload = q.astype("<i2").tobytes()

    expected_crc = zlib.crc32(payload) & 0xFFFFFFFF

    print(f"Clips: {len(clips)}")
    print(f"Samples: {len(x):,}")
    print(f"Payload: {len(payload):,} bytes")
    print(f"Expected CRC: 0x{expected_crc:08x}")

    b = Board(PORT, baud=BAUD)

    try:
        print("\nBOARD INFO:")
        print(b.info())

        print("\nStreaming all 144 clips in real time...")
        result = b.stream(
            payload,
            fs=FS,
            fmt="i16",
            scale=SCALE,
            feat=False,
            store="psram",
            max_bytes=len(payload),
            speed=1.0,
            samples_per_packet=1024
        )

        print("\nSTREAM RESULT:")
        print({
            k: v for k, v in result.items()
            if k not in ("features", "frame_numbers", "first_sample",
                         "compute_us", "lag_s")
        })

        print("\nSaving complete recording to flash...")
        saved = b.save()
        print("SAVE:", saved)

        psram_crc = b.crc("psram")
        flash_crc = b.crc("flash")

        print("PSRAM CRC:", psram_crc)
        print("FLASH CRC:", flash_crc)

        report = {
            "team": TEAM,
            "clips": len(clips),
            "sample_rate": FS,
            "format": "int16",
            "scale": SCALE,
            "antialias": True,
            "payload_bytes": len(payload),
            "expected_crc": f"{expected_crc:08x}",
            "stream": {
                k: v for k, v in result.items()
                if k not in ("features", "frame_numbers", "first_sample",
                             "compute_us", "lag_s")
            },
            "save": saved,
            "psram_crc": psram_crc,
            "flash_crc": flash_crc,
        }

        (OUT / "all_144_flash_results.json").write_text(
            json.dumps(report, indent=2, default=str)
        )

        print("\nEXPECTED CRC:", f"0x{expected_crc:08x}")
        print("MISSION 2 STREAM/SAVE:",
              "PASS" if (
                  result["board"]["samples"] == 144 * FS
                  and result["board"]["stored"] == len(payload)
                  and result["board"]["seq_gaps"] == 0
                  and result["board"]["bad_crc"] == 0
                  and psram_crc["crc"] == flash_crc["crc"]
                  and int(flash_crc["crc"]) == expected_crc
              ) else "CHECK RESULTS")

    finally:
        b.close()

if __name__ == "__main__":
    main()
