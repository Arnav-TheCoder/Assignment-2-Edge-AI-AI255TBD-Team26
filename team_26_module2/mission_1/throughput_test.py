from pathlib import Path
import csv, time
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import sys

MODULE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(MODULE_DIR))

from team_audio import get_clip
from board_link import Board

TEAM = 26
FS = 16000
SECONDS = 10
PORT_COM = "COM9"
PORT_USB = "COM11"
OUT = Path(__file__).resolve().parent
(OUT / "plots").mkdir(parents=True, exist_ok=True)
RESULTS = OUT / "throughput_results.csv"

def make_payload(fmt):
    x = np.tile(get_clip(TEAM, 0, fs=FS, antialias=True), SECONDS)
    if fmt == "f32":
        return x.astype("<f4").tobytes()
    if fmt == "i16":
        return np.clip(np.rint(x * 32767), -32768, 32767).astype("<i2").tobytes()
    if fmt == "i8":
        return np.clip(np.rint(x * 127), -128, 127).astype(np.int8).tobytes()
    raise ValueError(fmt)

def run(port, port_type, fmt, baud=None, spp=320):
    payload = make_payload(fmt)
    b = Board(port, baud=921600)
    try:
        if port_type == "COM" and baud is not None:
            b.set_baud(baud)
        start = time.perf_counter()
        r = b.stream(payload, fs=FS, fmt=fmt, feat=False, store="none",
                     speed=0, samples_per_packet=spp)
        wall = time.perf_counter() - start
        summary = r.get("board") or {}
        board_seconds = summary.get("ms", 0) / 1000
        row = {
            "port": port, "port_type": port_type, "baud": baud or "USB-default",
            "format": fmt, "samples_per_packet": spp,
            "bytes": r["bytes_sent"], "send_seconds": r["send_seconds"],
            "wall_seconds": wall,
            "send_Bps": r["bytes_sent"] / max(r["send_seconds"], 1e-9),
            "board_Bps": r["bytes_sent"] / max(board_seconds, 1e-9),
            "board_ms": summary.get("ms", 0),
            "packets_sent": r["packets_sent"],
            "frames_ok": summary.get("frames_ok", ""),
            "seq_gaps": summary.get("seq_gaps", ""),
            "bad_crc": summary.get("bad_crc", ""),
            "uart_errors": summary.get("uart_errors", ""),
        }
        print(row)
        return row
    finally:
        try:
            if port_type == "COM":
                b.set_baud(921600)
        except Exception:
            pass
        b.close()

def save(rows):
    if not rows:
        return
    with RESULTS.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def main():
    rows = []
    # COM: required baud rates and all three formats
    for baud in (115200, 921600, 2000000):
        for fmt in ("f32", "i16", "i8"):
            rows.append(run(PORT_COM, "COM", fmt, baud=baud))
    # Native USB: all three formats; baud value is ignored by USB CDC
    for fmt in ("f32", "i16", "i8"):
        rows.append(run(PORT_USB, "USB", fmt))
    # Packet-size experiment: int16, all required packet sizes
    for spp in (8, 64, 320, 1024):
        rows.append(run(PORT_COM, "COM", "i16", baud=921600, spp=spp))
    save(rows)

    # Plot measured throughput against UART baud; separate line per format.
    fig, ax = plt.subplots()
    for fmt in ("f32", "i16", "i8"):
        xs, ys = [], []
        for row in rows:
            if row["port_type"] == "COM" and row["samples_per_packet"] == 320 and row["format"] == fmt:
                xs.append(int(row["baud"]))
                ys.append(row["board_Bps"])
        ax.plot(xs, ys, marker="o", label=fmt)
    ax.set_xlabel("COM/UART baud rate")
    ax.set_ylabel("Board-measured throughput (bytes/s)")
    ax.set_title("Team 26: COM throughput")
    ax.grid(True); ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "plots" / "com_throughput.png", dpi=160)
    plt.close(fig)

    # USB results as bars
    usb = [r for r in rows if r["port_type"] == "USB" and r["samples_per_packet"] == 320]
    fig, ax = plt.subplots()
    ax.bar([r["format"] for r in usb], [r["board_Bps"] for r in usb])
    ax.set_ylabel("Board-measured throughput (bytes/s)")
    ax.set_title("Team 26: Native USB CDC throughput")
    ax.grid(axis="y")
    fig.tight_layout()
    fig.savefig(OUT / "plots" / "usb_throughput.png", dpi=160)
    plt.close(fig)
    print(f"\nSaved {RESULTS}")

if __name__ == "__main__":
    main()
