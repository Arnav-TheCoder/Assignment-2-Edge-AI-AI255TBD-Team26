
from pathlib import Path
import sys

MODULE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(MODULE_DIR))

from team_audio import get_clip
from board_link import Board

TEAM = 26
PORT = "COM9"
BAUD = 921600
FS = 16000
SECONDS = 10

x = get_clip(TEAM, 0, fs=FS, antialias=True)
payload = (
    __import__("numpy").tile(x, SECONDS) * 32767
).round().clip(-32768, 32767).astype("<i2").tobytes()

tests = [
    ("sram", 150000),
    ("sram", 200000),
    ("psram", 400000),
    ("psram", 800000),
    ("psram", 1600000),
]

for where, capacity in tests:
    b = Board(PORT, baud=BAUD)
    try:
        r = b.stream(
            payload,
            fs=FS,
            fmt="i16",
            feat=False,
            store=where,
            max_bytes=capacity,
            speed=0,
            samples_per_packet=320
        )
        print(where, capacity, r.get("board"))
    finally:
        b.close()
