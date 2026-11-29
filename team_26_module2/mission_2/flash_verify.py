import sys
from pathlib import Path

MODULE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(MODULE_DIR))

from board_link import Board
import zlib

b = Board("COM9", baud=921600)

try:
    print("INFO:", b.info())
    print("FLASH CRC:", b.crc("flash"))

    recovered = b.dump("flash")
    recovered_crc = zlib.crc32(recovered) & 0xFFFFFFFF

    print("Recovered bytes:", len(recovered))
    print("Recovered CRC:", hex(recovered_crc))

finally:
    b.close()
