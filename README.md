# The Doorbell's Ears
## AI255TBD Edge AI Assignment 2

**Team 26: ByteNeurons**

An ESP32-S3-based Edge AI audio-processing system that receives audio from a computer, extracts Mel-frequency features on the microcontroller, stores recordings in flash memory and evaluates feature accuracy under different configurations.

---

# 1. Project Overview

This project evaluates an embedded audio-processing pipeline using an ESP32-S3 development board.

The system performs the following operations:

1. Loads audio clips from the supplied dataset.
2. Converts audio into the required sampling rate and numerical format.
3. Transmits audio to the ESP32-S3 over serial communication.
4. Extracts 40-band Mel features directly on the board.
5. Stores audio recordings in flash memory.
6. Recovers recordings after a power cycle.
7. Evaluates packet loss, transmission speed and feature accuracy.
8. Compares board-generated features against Python reference implementations.
9. Evaluates audio classification using a nearest-centroid classifier.

## Technology Stack

| Component | Technology |
|---|---|
| Microcontroller | ESP32-S3 DevKitC-1 N16R8 |
| Programming language | Python, C++ |
| Embedded development | Arduino IDE |
| Audio processing | NumPy, SciPy |
| Serial communication | PySerial |
| Feature extraction | Mel filterbank, FFT |
| Visualisation | Matplotlib |
| Dataset storage | NumPy NPZ, CSV |
| Filesystem | LittleFS |
| Communication | UART |

---

# 2. Hardware Requirements

You will need:

- ESP32-S3 DevKitC-1 N16R8 development board.
- USB cable for connecting the board to the computer.
- Computer running Windows, Linux or macOS.
- Arduino IDE.
- Python 3.13 recommended.

The tested hardware has:
- 240 MHz CPU.
- 16 MB flash.
- 8 MB PSRAM.

## Arduino IDE Configuration

Install Arduino IDE and the ESP32 board support package.

Select:

| Setting | Value |
|---|---|
| Board | ESP32S3 Dev Module |
| USB CDC On Boot | Enabled |
| CPU Frequency | 240 MHz (WiFi) |
| Core Debug Level | None |
| Flash Mode | QIO 80 MHz |
| Flash Size | 16 MB (128 Mb) |
| PSRAM | OPI PSRAM |
| Upload Mode | UART0 / Hardware CDC |
| Upload Speed | 921600 |
| USB Mode | Hardware CDC and JTAG |
| USB DFU On Boot | Disabled |
| Erase All Flash Before Sketch Upload | Disabled |

The project uses a custom partition table:

```csv
# Name,     Type, SubType, Offset,   Size,      Flags
nvs,        data, nvs,     0x9000,   0x5000,
phy_init,   data, phy,     0xf000,   0x1000,
factory,    app,  factory, 0x10000,  0x300000,
spiffs,     data, spiffs, 0x310000, 0xCF0000,
```

Select this partition CSV in the Arduino IDE before uploading the firmware.

**Important:** The project firmware uses LittleFS with the configured filesystem partition. Do not change the partition layout when testing the existing project.

---

# 3. Repository Structure

The project is organised into five missions.

```text
team_26_module2/
│
├── team_audio.py
├── board_link.py
├── speech_pool.npz
│
├── firmware/
│   └── doorbell_board_starter/
│       ├── doorbell_board_starter.ino
│       ├── features.h
│       └── partitions.csv
│
├── mission_1/
│   ├── throughput_test.py
│   ├── realtime_test.py
│   ├── throughput_results.csv
│   ├── realtime_results.csv
│   └── plots/
│
├── mission_2/
│   ├── quantisation_experiments.py
│   ├── storage_test.py
│   ├── flash_test.py
│   ├── all_144_flash_test.py
│   ├── quantisation_results.csv
│   └── plots/
│
├── mission_3/
│   ├── baseline_test.py
│   ├── compare_reference.py
│   ├── board_baseline.npz
│   ├── reference_comparison.npz
│   └── plots/
│
├── mission_4/
│   ├── packet_loss_test.py
│   ├── speed_test.py
│   ├── build_dataset.py
│   ├── labelled_features.npz
│   ├── packet_loss_results.npz
│   └── speed_results.csv
│
└── mission_5/
    ├── baseline_analysis.py
    ├── inspect_experiments.py
    ├── classification_comparison.py
    ├── generate_heatmaps.py
    ├── precision_experiment_results.csv
    ├── labelled feature experiment files (.npz)
    └── generated plots
```

The files `team_audio.py`, `speech_pool.npz` and `board_link.py` are shared by the mission scripts. Keep them in the project root.

---

# 4. Software Installation

## Step 1: Install Python

Install Python 3.13.

Verify the installation:

```powershell
py -3.13 --version
```

## Step 2: Open the project

Open the `team_26_module2` directory in VS Code.

Open the integrated terminal:

**Terminal → New Terminal**

Make sure the terminal is inside the project root.

## Step 3: Create a virtual environment

```powershell
py -3.13 -m venv .venv
```

Activate it:

```powershell
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, use:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

Then activate the environment again.

## Step 4: Install dependencies

```powershell
python -m pip install --upgrade pip
python -m pip install numpy scipy pyserial matplotlib
```

Verify:

```powershell
python -c "import numpy, scipy, serial, matplotlib; print('Dependencies installed successfully')"
```

---

# 5. Connecting to the ESP32-S3

Connect the board to the computer.

The tested configuration used:

- COM9: USB-UART bridge.
- COM11: Native USB connection.

The experiments use **COM9 at 921600 baud**.

Your computer may assign different COM port numbers. Identify the correct port before running the tests.

List available serial ports:

```powershell
python board_link.py ports
```

Check board communication:

```powershell
python board_link.py --port COM9 ping
```

Expected result:

```text
PONG
```

Retrieve board information:

```powershell
python board_link.py --port COM9 info
```

The board information includes CPU frequency, available heap, PSRAM capacity and filesystem information.

**Before running Python experiments, close Arduino Serial Monitor and any other application using the same COM port.**

---

# 6. Running the Missions

Run the missions in numerical order when reproducing the experiments from scratch.

All commands below assume that the terminal is in the `team_26_module2` project root and the virtual environment is activated.

## Mission 1: Transmission and Throughput

**Objective:** Measure data-transfer performance and determine whether the communication link can support real-time audio transmission.

Run:

```powershell
python mission_1\throughput_test.py
```

Then:

```powershell
python mission_1\realtime_test.py
```

The experiments evaluate:

- Different UART baud rates.
- float32, int16 and int8 input formats.
- Different packet sizes.
- Real-time transmission at 16 kHz and 8 kHz.
- Sequence gaps and CRC errors.

Generated results include:

- `throughput_results.csv`
- `realtime_results.csv`
- Performance plots.

The tested configuration achieved reliable real-time transmission over COM9 at 921600 baud.

## Mission 2: Storage and Flash Recovery

**Objective:** Verify audio storage, flash persistence and recovery after a power cycle.

The individual experiments include:

```powershell
python mission_2\quantisation_experiments.py
```

```powershell
python mission_2\storage_test.py
```

```powershell
python mission_2\flash_test.py
```

For the complete 144-clip recording and recovery test:

```powershell
python mission_2\all_144_flash_test.py
```

The full-dataset test:

1. Loads all 144 audio clips.
2. Streams the audio to the ESP32-S3.
3. Stores the recording.
4. Saves the recording to flash.
5. Verifies the stored data using CRC.
6. Checks recovery after a power cycle.

The completed experiment recorded:

| Metric | Result |
|---|---:|
| Clips | 144 |
| Samples | 2,304,000 |
| Audio bytes | 4,608,000 |
| Storage location | Flash |
| CRC verification | Passed |
| Power-cycle recovery | Passed |

**Important:** The full flash experiment takes time. Do not disconnect the board during a save operation.

## Mission 3: Feature Extraction and Optimisation

**Objective:** Implement and optimise feature extraction on the ESP32-S3 and compare it against a Python reference.

Run:

```powershell
python mission_3\baseline_test.py
```

Then:

```powershell
python mission_3\compare_reference.py
```

The feature pipeline uses:

| Parameter | Value |
|---|---:|
| Sampling rate | 16,000 Hz |
| Window | 480 samples |
| Hop | 320 samples |
| FFT size | 512 |
| Mel bands | 40 |
| MFCC | Disabled |

The firmware uses a radix-2 Cooley-Tukey FFT.

The numerical comparison checks the board output against the NumPy reference.

Completed result:

- 7,199 feature frames.
- 40 features per frame.
- Mean absolute difference: approximately 0.000019 dB.
- Maximum absolute difference: approximately 0.010945 dB.
- 100% of values within 0.05 dB.

## Mission 4: Robustness and Dataset Generation

**Objective:** Test packet loss, transmission speed and generate a labelled feature dataset.

Run the full-dataset packet-loss-free test:

```powershell
python mission_4\build_dataset.py
```

Run the intentional packet-loss test:

```powershell
python mission_4\packet_loss_test.py
```

Run the transmission-speed experiment:

```powershell
python mission_4\speed_test.py
```

The packet-loss experiment deliberately skips packets 10, 11 and 200. The board should detect three sequence gaps.

The speed experiment increases the requested transmission speed and records the resulting performance.

The dataset-generation script produces:

```text
mission_4/labelled_features.npz
```

This dataset contains:

- 7,056 valid frames.
- 40 Mel features per frame.
- 144 clip IDs.
- Six balanced classes.
- Original sample positions.
- Frame numbers.

Each class contains 1,176 labelled frames.

Frames crossing clip boundaries are discarded to avoid mixing audio from adjacent clips.

## Mission 5: Precision and Classification

**Objective:** Evaluate quantisation, sampling rate, feature accuracy and classification performance.

First inspect the existing data:

```powershell
python mission_5\inspect_experiments.py
```

Run the baseline analysis:

```powershell
python mission_5\baseline_analysis.py
```

Run the precision experiments using the experiment driver included in `mission_5`. These tests evaluate:

- int8 with scale 1.0.
- int8 with scale 0.5.
- int8 with scale 0.25.
- int16 at 8 kHz without antialiasing.

The experiment outputs are stored as compressed NumPy files.

Run the classification comparison:

```powershell
python mission_5\classification_comparison.py
```

Generate feature-difference heatmaps:

```powershell
python mission_5\generate_heatmaps.py
```

The classification experiment uses:

- Mean and standard deviation of each Mel feature.
- Nearest-centroid classification.
- A clip-level training/testing split.
- Training-only feature standardisation.
- The same split across configurations.

Completed classification results:

| Configuration | Accuracy |
|---|---:|
| int16, 16 kHz | 81.25% |
| int8, scale 1.0 | 81.25% |
| int8, scale 0.5 | 81.25% |
| int8, scale 0.25 | 75.00% |
| int16, 8 kHz, no AA | 70.83% |

The selected deployment configuration is **16 kHz int8, scale 1.0, with antialiasing enabled**.

---

# 7. Understanding the Generated Files

The project uses several file formats.

| Extension | Purpose |
|---|---|
| `.py` | Python experiment scripts |
| `.ino` | Arduino firmware |
| `.h` | Embedded C++ header |
| `.npz` | Compressed NumPy arrays |
| `.csv` | Experiment measurements |
| `.png` | Generated plots and heatmaps |

To inspect an NPZ file:

```python
import numpy as np

data = np.load("mission_4/labelled_features.npz")

print(data.files)

for key in data.files:
    print(key, data[key].shape)
```

To read a CSV file:

```python
import pandas as pd

results = pd.read_csv("mission_1/throughput_results.csv")
print(results)
```

---

# 8. Troubleshooting

### Problem: COM port is not available

1. Disconnect and reconnect the ESP32.
2. Check Device Manager → Ports (COM & LPT).
3. Run:

```powershell
python board_link.py ports
```

4. Update the `PORT` variable in the relevant experiment script.

### Problem: Access denied or port busy

Close Arduino Serial Monitor, other serial terminals and any previous Python process using the board.

### Problem: No response from the board

Check that the correct firmware is uploaded and that the selected COM port is correct.

Try:

```powershell
python board_link.py --port COM9 ping
```

### Problem: Missing Python module

Activate the virtual environment and install the missing package.

For example:

```powershell
python -m pip install pyserial
```

### Problem: Wrong Python version

Verify:

```powershell
python --version
```

The project was tested using Python 3.13. Avoid mixing packages from different Python installations or virtual environments.

### Problem: Packet loss or CRC errors

Check:

- The correct serial port is selected.
- Baud rate is 921600.
- No other application is using the port.
- The board is running the expected firmware.
- The USB cable and connection are stable.

### Problem: Flash storage fails

Check the partition configuration and filesystem capacity. Do not interrupt the board while writing to flash.

---

# 9. Recommended Deployment Configuration

Based on the completed experiments, the recommended configuration is:

| Parameter | Selected value |
|---|---|
| Board | ESP32-S3 DevKitC-1 N16R8 |
| Sampling rate | 16 kHz |
| Input format | int8 |
| Quantisation scale | 1.0 |
| Antialiasing | Enabled |
| Window | 480 samples |
| Hop | 320 samples |
| FFT | 512 |
| Mel bands | 40 |
| UART baud rate | 921600 |
| Feature classification accuracy | 81.25% |

The selected int8 configuration matches the int16 baseline classification accuracy while avoiding input clipping.

---

# 10. Reproducibility Notes

- Keep `team_audio.py` and `speech_pool.npz` unchanged.
- Keep the shared `board_link.py` in the project root.
- Upload the correct firmware before running hardware experiments.
- Use the same board configuration and partition table for reproducible results.
- Close other serial applications before starting an experiment.
- Keep the generated `.npz`, `.csv` and `.png` files as experimental evidence.
- Do not edit measured result files manually.
- Some experiments overwrite their output files when run again.
- Full-dataset tests can take several minutes and require the physical ESP32-S3 board.

For someone who only wants to inspect the completed results, the generated CSV, NPZ and PNG files can be opened without connecting the board.

---

# 11. Final Project Outcome

The project successfully demonstrates:

1. Real-time audio transmission over UART.
2. Audio storage and flash recovery after a power cycle.
3. Optimised FFT-based feature extraction on an ESP32-S3.
4. Packet-loss detection and speed testing.
5. Generation of a balanced labelled feature dataset.
6. Numerical comparison between embedded and laptop feature extraction.
7. Quantisation and sampling-rate evaluation.
8. Nearest-centroid classification using embedded-generated features.

**Final selected configuration:** 16 kHz, int8, scale 1.0, antialiasing enabled.

**Team:** ByteNeurons, Team 26  
**Course:** AI255TBD Edge AI  
**Project:** Assignment 2 – The Doorbell's Ears
