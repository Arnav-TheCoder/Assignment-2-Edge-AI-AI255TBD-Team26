
from pathlib import Path
import sys
import numpy as np

MODULE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(MODULE_DIR))

from team_audio import clip_list, get_clip
from board_link import Board

PORT = "COM9"
BAUD = 921600
FS = 16000
SAMPLES_PER_PACKET = 320
SKIP = (10, 11, 200)

# Build all 144 clips.
clips = clip_list(26)

audio = [
    get_clip(26, clip_id, fs=FS, antialias=True)
    for clip_id, label in clips
]

x = np.concatenate(audio)

payload = np.clip(
    np.round(x * 32767), -32768, 32767
).astype("<i2").tobytes()

total_samples = len(x)
total_packets = (total_samples + SAMPLES_PER_PACKET - 1) // SAMPLES_PER_PACKET

print("EXPECTED PACKETS:", total_packets)
print("INTENTIONALLY SKIPPED:", SKIP)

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
        speed=1.0,
        samples_per_packet=SAMPLES_PER_PACKET,
        skip=SKIP
    )

    board = result["board"]

    print("\nPACKET LOSS TEST RESULTS")
    print("------------------------")
    print("Packets expected:", total_packets)
    print("Packets actually sent:", result["packets_sent"])
    print("Board frames received:", board["frames_ok"])
    print("Sequence gaps:", board["seq_gaps"])
    print("Bad CRC:", board["bad_crc"])
    print("Bad length:", board["bad_len"])
    print("Duplicates:", board["dup"])
    print("Samples received:", board["samples"])
    print("Expected original samples:", total_samples)
    print("Features received:", len(result["features"]))
    print("Expected original features:", result["expected_features"])
    print("Lost features (board_link estimate):", result["lost_features"])
    print("Board feature count:", board["features"])

    print("\nFIRST SAMPLE POSITIONS:")
    print(result["first_sample"][:20])

    print("\nFINAL BOARD SUMMARY:")
    print(board)

    np.savez_compressed(
        MODULE_DIR / "mission_4" / "packet_loss_results.npz",
        features=result["features"],
        frame_numbers=result["frame_numbers"],
        first_sample=result["first_sample"],
        compute_us=result["compute_us"],
        audio_i16=np.frombuffer(payload, dtype="<i2"),
        skipped_packets=np.array(SKIP)
    )

    print("\nSaved packet_loss_results.npz")

finally:
    b.close()
