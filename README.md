<div align="center">

<img height="120" src="https://i.imgur.com/dI56gV3.png" alt="SIDEK logo" />

# SIDEK

[![GitHub License](https://img.shields.io/github/license/hizo9/sidek)](https://github.com/hizo9/sidek/blob/main/LICENSE)
[![WYIE 2025 Gold Medal](https://img.shields.io/badge/WYIE_2025-Gold_Medal-gold)](https://github.com/hizo9/sidek)

**Sensor-based waste detector for ricefield irrigation (*subak*).**

</div>

SIDEK watches an irrigation channel with a Raspberry Pi camera and edge sensors. It detects floating waste with YOLO11 running on an NCNN-optimized model, estimates how much of the channel surface is covered, and sends a Telegram alert with the current temperature, humidity, and light readings when waste crosses a configurable threshold.

## How it works

- Each camera frame is split into a 3×3 grid.
- YOLO11 detects waste in the frame. Every detected box is assigned to a grid cell using its center point.
- When at least 6 of the 9 cells contain waste, SIDEK computes the waste level as `filled cells / 9 × 100%`.
- It then reads the DHT22 temperature and humidity sensor and the BH1750 light sensor.
- A `GRID LIMIT` banner is drawn on the frame and a status message is sent to Telegram.
- The alert is sent once per event and re-arms after the filled-cell count drops below the threshold.
- The live preview shows the FPS counter, detection boxes, grid lines, and filled-cell count. Press `q` to quit.

## Hardware

Runs on a Raspberry Pi with Raspberry Pi OS.

| Component | Connection |
|---|---|
| Camera module or USB webcam | camera index `0` |
| DHT22 temperature and humidity sensor | GPIO 23 |
| BH1750 ambient light sensor | I²C bus 1, address `0x23` |

`sidek.py` targets the hardware above; `predict.py` runs the model on any computer.

## Project structure

```text
sidek.py             edge-device loop: detection, grid logic, sensors, Telegram alerts
predict.py           runs the model on images/ without any hardware
best_ncnn_model/     YOLO11 model exported to NCNN
images/sample.jpg    sample frame from the irrigation channel
images/preview.jpg   annotated prediction output for images/sample.jpg
.env.example         template for Telegram credentials
requirements.txt     Python dependencies
```

## Getting started

### Prerequisites

- Raspberry Pi with Raspberry Pi OS and the camera enabled
- Python 3
- `python3-smbus` system package for the BH1750 light sensor

### Installation

```bash
git clone https://github.com/hizo9/sidek.git
cd sidek
pip install -r requirements.txt
sudo apt install python3-smbus
cp .env.example .env
```

### Telegram configuration

Create a bot with [@BotFather](https://t.me/BotFather), add it to the target chat, then fill in `.env`:

```dotenv
TELEGRAM_BOT_TOKEN=123456789:your-bot-token
TELEGRAM_CHAT_ID=-1001234567890
```

## Usage

On the Raspberry Pi:

```bash
python sidek.py
```

Run the model on `images/` without hardware:

```bash
python predict.py
```

## Configuration

| Setting | Where | Default | Purpose |
|---|---|---|---|
| `TELEGRAM_BOT_TOKEN` | `.env` | — | Bot token from @BotFather |
| `TELEGRAM_CHAT_ID` | `.env` | — | Chat or group that receives alerts |
| `GRID_DETECTION_THRESHOLD` | `sidek.py` | `6` | Filled cells needed before an alert |
| `CONFIDENCE_THRESHOLD` | `sidek.py` | `0.25` | Minimum YOLO detection confidence |
| `MIN_LUX` / `MAX_LUX` | `sidek.py` | `1` / `65000` | Range mapped to the 0–100% light reading |
| `SHOW_CLASS_NAMES` | `sidek.py` | `True` | Draw class labels and confidence next to boxes |
| `STREAM_RESULTS` | `sidek.py` | `True` | Stream inference results from the model |

The Telegram alert reports the timestamp, waste level, temperature and humidity, and light level. Missing sensor readings are reported as `N/A`.

## Preview

![YOLO11 waste detections on images/sample.jpg](images/preview.jpg)
