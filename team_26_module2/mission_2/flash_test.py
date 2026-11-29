
from pathlib import Path
import sys
import zlib
import numpy as np

MODULE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(MODULE_DIR))

from team_audio import get_clip
from board_link import Board

PORT = "COM9"
BAUD = 921600

# Create a 10-second recording.
clip = get_clip(26, 0, fs=16000, antialias=True)
audio = np.tile(clip, 10)

payload = (
    np.round(audio * 32767)
    .clip(-32768, 32767)
    .astype("<i2")
    .tobytes()
)

expected_crc = zlib.crc32(payload) & 0xFFFFFFFF

b = Board(PORT, baud=BAUD)

try:
    print("BOARD INFO:", b.info())

    result = b.stream(
        payload,
        fs=16000,
        fmt="i16",
        feat=False,
        store="psram",
        max_bytes=len(payload),
        speed=0,
        samples_per_packet=320
    )

    print("STREAM:", result["board"])

    print("\nSaving to flash...")
    print("SAVE:", b.save())

    print("PSRAM CRC:", b.crc("psram"))
    print("FLASH CRC:", b.crc("flash"))
    print("EXPECTED CRC:", hex(expected_crc))

finally:
    b.close()
