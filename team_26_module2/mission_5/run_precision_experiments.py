
from pathlib import Path
import sys
import csv
import time
import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from team_audio import clip_list, get_clip
from board_link import Board

TEAM = 26
PORT = "COM9"
BAUD = 921600

OUT = Path(__file__).resolve().parent
OUT.mkdir(exist_ok=True)

NFFT = 512
MELS = 40


def quantise_i8(x, scale):
    q = np.rint(x / scale * 127)
    clipped = np.mean((q < -128) | (q > 127)) * 100
    q = np.clip(q, -128, 127).astype(np.int8)
    return q, float(clipped)


def mel_filterbank(fs, nfft=512, mels=40):
    hz2mel = lambda f: 2595.0 * np.log10(1.0 + f / 700.0)
    mel2hz = lambda m: 700.0 * (10.0 ** (m / 2595.0) - 1.0)

    m0 = hz2mel(20.0)
    m1 = hz2mel(fs / 2.0)
    edges = mel2hz(
        m0 + (m1 - m0) * np.arange(mels + 2) / (mels + 1)
    )

    frequencies = np.arange(nfft // 2 + 1) * fs / nfft
    weights = np.zeros((mels, len(frequencies)), dtype=np.float32)

    for m in range(mels):
        lo, center, hi = edges[m:m + 3]

        left = (frequencies > lo) & (frequencies <= center)
        right = (frequencies > center) & (frequencies < hi)

        weights[m, left] = (
            (frequencies[left] - lo) / (center - lo)
        )
        weights[m, right] = (
            (hi - frequencies[right]) / (hi - center)
        )

    return weights


def laptop_features(x, fs, win, hop):
    x = np.asarray(x, dtype=np.float32)

    window = np.hanning(win).astype(np.float32)
    weights = mel_filterbank(fs, NFFT, MELS)

    starts = np.arange(0, len(x) - win + 1, hop)
    output = []

    for start in starts:
        frame = x[start:start + win] * window

        spectrum = np.fft.rfft(frame, n=NFFT)
        power = (
            np.abs(spectrum) ** 2 / NFFT
        ).astype(np.float32)

        mel = weights @ power
        features = 10.0 * np.log10(
            np.maximum(mel, 1e-10)
        )

        output.append(features)

    return np.asarray(output, dtype=np.float32), starts


def label_valid_frames(features, starts, clips, lengths, win):
    labels = []
    clip_ids = []
    kept_features = []
    kept_starts = []

    offset = 0

    boundaries = []
    for (clip_id, label), length in zip(clips, lengths):
        boundaries.append((offset, offset + length, clip_id, label))
        offset += length

    for feature, start in zip(features, starts):
        for clip_start, clip_end, clip_id, label in boundaries:
            if clip_start <= start and start + win <= clip_end:
                kept_features.append(feature)
                kept_starts.append(start)
                clip_ids.append(clip_id)
                labels.append(label)
                break

    return (
        np.asarray(kept_features, dtype=np.float32),
        np.asarray(labels),
        np.asarray(clip_ids, dtype=np.int32),
        np.asarray(kept_starts, dtype=np.int64)
    )


def run_experiment(name, fs, antialias, fmt, scale, win, hop):
    print("\n" + "=" * 65)
    print("EXPERIMENT:", name)
    print("=" * 65)

    clips = clip_list(TEAM)

    audio = [
        get_clip(
            TEAM, clip_id,
            fs=fs,
            antialias=antialias
        )
        for clip_id, label in clips
    ]

    lengths = [len(x) for x in audio]
    x = np.concatenate(audio).astype(np.float32)

    if fmt == "i8":
        q, clipping = quantise_i8(x, scale)
        payload = q.tobytes()
        reconstructed = q.astype(np.float32) * scale / 127.0
    elif fmt == "i16":
        q = np.clip(
            np.rint(x / scale * 32767),
            -32768, 32767
        ).astype("<i2")
        payload = q.tobytes()
        clipping = float(np.mean(
            (x / scale * 32767 < -32768) |
            (x / scale * 32767 > 32767)
        ) * 100)
        reconstructed = q.astype(np.float32) * scale / 32767.0
    else:
        raise ValueError(fmt)

    print("Clips:", len(clips))
    print("Samples:", len(x))
    print("Duration:", len(x) / fs, "seconds")
    print("Format:", fmt)
    print("Scale:", scale)
    print("Clipped samples:", f"{clipping:.6f}%")

    print("\nConnecting to board...")
    board = Board(PORT, baud=BAUD)

    try:
        result = board.stream(
            payload,
            fs=fs,
            fmt=fmt,
            scale=scale,
            win=win,
            hop=hop,
            nfft=NFFT,
            mels=MELS,
            mfcc=0,
            feat=True,
            store="none",
            speed=1.0,
            samples_per_packet=320
        )
    finally:
        board.close()

    summary = result["board"]

    print("\nBOARD SUMMARY:")
    print(summary)

    print("Packets sent:", result["packets_sent"])
    print("Board features:", result["features"].shape)
    print("Expected features:", result["expected_features"])
    print("Lost features:", result["lost_features"])

    assert summary["seq_gaps"] == 0
    assert summary["bad_crc"] == 0
    assert summary["bad_len"] == 0
    assert summary["uart_errors"] == 0
    assert summary["samples"] == len(x)
    assert result["lost_features"] == 0

    board_features = result["features"]
    starts = result["first_sample"]

    # Laptop reference using exactly the samples reconstructed by the board.
    reference_same, ref_starts = laptop_features(
        reconstructed, fs, win, hop
    )

    assert np.array_equal(starts, ref_starts)
    assert board_features.shape == reference_same.shape

    same_diff = np.abs(board_features - reference_same)

    print("\nBOARD VS MATCHING LAPTOP REFERENCE")
    print("Mean absolute difference:", float(same_diff.mean()), "dB")
    print("Maximum absolute difference:", float(same_diff.max()), "dB")
    print("95th percentile:", float(np.percentile(same_diff, 95)), "dB")
    print("Within 0.05 dB:", float(np.mean(same_diff <= 0.05) * 100), "%")

    # For 8 kHz, compare the unfiltered board stream with a filtered
    # laptop reference as a separate anti-aliasing comparison.
    filtered_diff = None

    if fs == 8000 and not antialias:
        filtered_audio = [
            get_clip(TEAM, clip_id, fs=8000, antialias=True)
            for clip_id, label in clips
        ]
        filtered_x = np.concatenate(filtered_audio).astype(np.float32)

        filtered_ref, filtered_starts = laptop_features(
            filtered_x, fs, win, hop
        )

        assert np.array_equal(starts, filtered_starts)

        filtered_diff = np.abs(board_features - filtered_ref)

        print("\nBOARD NO-ANTIALIAS VS FILTERED LAPTOP")
        print("Mean absolute difference:", float(filtered_diff.mean()), "dB")
        print("Maximum absolute difference:", float(filtered_diff.max()), "dB")

    # Keep only complete frames contained inside each clip.
    valid_board, labels, clip_ids, valid_starts = label_valid_frames(
        board_features, starts, clips, lengths, win
    )

    valid_reference, _, _, _ = label_valid_frames(
        reference_same, starts, clips, lengths, win
    )

    valid_diff = np.abs(valid_board - valid_reference)

    output = OUT / f"{name}.npz"

    save_data = dict(
        board=valid_board,
        reference=valid_reference,
        labels=labels,
        clip_ids=clip_ids,
        first_sample=valid_starts,
        fs=fs,
        win=win,
        hop=hop,
        scale=scale,
        fmt=fmt,
        antialias=antialias,
        clipping_percent=clipping,
        mean_difference=float(valid_diff.mean()),
        max_difference=float(valid_diff.max())
    )

    if filtered_diff is not None:
        valid_filtered, _, _, _ = label_valid_frames(
            filtered_ref, starts, clips, lengths, win
        )
        save_data["filtered_reference"] = valid_filtered
        save_data["filtered_difference"] = np.abs(
            valid_board - valid_filtered
        )

    np.savez_compressed(output, **save_data)

    plt.figure(figsize=(12, 6))
    plt.imshow(valid_diff.T, aspect="auto", interpolation="nearest")
    plt.colorbar(label="Absolute difference (dB)")
    plt.xlabel("Valid frame")
    plt.ylabel("Mel band")
    plt.title(f"{name}: Board vs Matching Laptop Reference")
    plt.tight_layout()
    plt.savefig(OUT / f"{name}_heatmap.png", dpi=200)
    plt.close()

    print("\nVALID LABELLED FRAMES:", valid_board.shape)
    print("UNIQUE CLIPS:", len(np.unique(clip_ids)))
    print("SAVED:", output)

    return {
        "experiment": name,
        "fs": fs,
        "format": fmt,
        "scale": scale,
        "clipping_percent": clipping,
        "frames": len(valid_board),
        "mean_difference_db": float(valid_diff.mean()),
        "max_difference_db": float(valid_diff.max()),
        "within_005_percent": float(
            np.mean(valid_diff <= 0.05) * 100
        ),
        "board_avg_compute_us": summary["avg_us"],
        "board_max_compute_us": summary["max_us"]
    }


def main():
    experiments = [
        ("int8_scale_1", 16000, True, "i8", 1.0, 480, 320),
        ("int8_scale_05", 16000, True, "i8", 0.5, 480, 320),
        ("int8_scale_025", 16000, True, "i8", 0.25, 480, 320),
        ("int16_8khz_noaa", 8000, False, "i16", 1.0, 240, 160),
    ]

    rows = []

    for config in experiments:
        rows.append(run_experiment(*config))

    csv_path = OUT / "precision_experiment_results.csv"

    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    print("\n" + "=" * 65)
    print("ALL EXPERIMENTS COMPLETE")
    print("=" * 65)

    for row in rows:
        print(row)

    print("\nResults saved:", csv_path)


if __name__ == "__main__":
    main()
