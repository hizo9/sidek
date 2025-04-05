import os
import time
from datetime import datetime
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_DIR / "best_ncnn_model"
WINDOW_TITLE = "@evandanendraa - sidek"

MIN_LUX = 1
MAX_LUX = 65000

GRID_SIZE = 3
GRID_CELL_COUNT = GRID_SIZE * GRID_SIZE
GRID_DETECTION_THRESHOLD = 6
CONFIDENCE_THRESHOLD = 0.25
STREAM_RESULTS = True
SHOW_CLASS_NAMES = True

I2C_ADDRESS = 0x23
POWER_ON = 0x01
RESET = 0x07
CONTINUOUS_HIGH_RES_MODE_1 = 0x10

TELEGRAM_REQUEST_TIMEOUT = 10


def send_telegram_message(bot_token, chat_id, message):
    import requests

    url = f"https://api.telegram.org/bot{bot_token}/sendMessage"
    payload = {"chat_id": chat_id, "text": message}
    try:
        response = requests.post(url, json=payload, timeout=TELEGRAM_REQUEST_TIMEOUT)
        response.raise_for_status()
    except requests.exceptions.RequestException as error:
        print(f"Error sending message: {error}")


def lux_to_percentage(lux):
    percentage = (lux - MIN_LUX) / (MAX_LUX - MIN_LUX) * 100
    return max(0, min(100, percentage))


def read_dht22(dht_device):
    try:
        temperature_c = dht_device.temperature
        humidity = dht_device.humidity
    except RuntimeError:
        return None
    if temperature_c is None or humidity is None:
        return None
    return {"temp": temperature_c, "humidity": humidity}


def read_light(bus):
    try:
        bus.write_byte(I2C_ADDRESS, POWER_ON)
        bus.write_byte(I2C_ADDRESS, RESET)
        bus.write_byte(I2C_ADDRESS, CONTINUOUS_HIGH_RES_MODE_1)
        time.sleep(0.15)
        data = bus.read_i2c_block_data(I2C_ADDRESS, 0x00, 2)
    except OSError:
        return None
    raw_value = (data[0] << 8) | data[1]
    return raw_value / 1.2


def grid_position(x1, y1, x2, y2, frame_width, frame_height):
    grid_x = int((x1 + x2) / 2) // (frame_width // GRID_SIZE)
    grid_y = int((y1 + y2) / 2) // (frame_height // GRID_SIZE)
    return grid_x, grid_y


def waste_level_from_grid_count(grid_count):
    return (grid_count / GRID_CELL_COUNT) * 100


def format_alert_message(waste_level, dht_reading, lux):
    formatted_time = datetime.now().strftime("%Y-%m-%d %H:%M")
    if dht_reading:
        temperature_humidity = f"{dht_reading['temp']}°C, {dht_reading['humidity']}%"
    else:
        temperature_humidity = "N/A"
    if lux is not None:
        light_reading = f"{lux:.1f} Lux, {lux_to_percentage(lux):.1f}%"
    else:
        light_reading = "N/A"
    return (
        "SIDEK System Status\n"
        f"Time : {formatted_time}\n"
        f"Waste Level : {waste_level:.1f}%\n"
        f"Temperature & Humidity : {temperature_humidity}\n"
        f"Light : {light_reading}\n"
    )


def main():
    import adafruit_dht
    import board
    import cv2
    import smbus
    from dotenv import load_dotenv
    from ultralytics import YOLO

    load_dotenv(PROJECT_DIR / ".env")
    telegram_bot_token = os.getenv("TELEGRAM_BOT_TOKEN")
    telegram_chat_id = os.getenv("TELEGRAM_CHAT_ID")
    if not telegram_bot_token or not telegram_chat_id:
        raise SystemExit("Set TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID in .env")

    model = YOLO(str(MODEL_PATH), task="detect")
    dht_device = adafruit_dht.DHT22(board.D23)
    light_sensor_bus = smbus.SMBus(1)
    capture = cv2.VideoCapture(0)
    notification_sent = False
    last_frame_time = time.time()

    try:
        while True:
            frame_read, frame = capture.read()
            if not frame_read:
                break

            results = model(
                frame,
                show=False,
                conf=CONFIDENCE_THRESHOLD,
                stream=STREAM_RESULTS,
            )

            current_time = time.time()
            frame_delta = current_time - last_frame_time
            fps = 1.0 / frame_delta if frame_delta > 0 else 0
            last_frame_time = current_time

            detected_grids = set()
            height, width, _ = frame.shape

            for result in results:
                class_names = result.names
                for box in result.boxes:
                    x1, y1, x2, y2 = box.xyxy[0]
                    confidence = box.conf[0]
                    class_id = int(box.cls[0])
                    label = f"{class_names[class_id]}: {confidence:.2f}"

                    cv2.rectangle(
                        frame,
                        (int(x1), int(y1)),
                        (int(x2), int(y2)),
                        (0, 255, 0),
                        2,
                    )

                    if SHOW_CLASS_NAMES:
                        cv2.putText(
                            frame,
                            label,
                            (int(x1), int(y1) - 10),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.5,
                            (0, 255, 0),
                            2,
                        )

                    detected_grids.add(
                        grid_position(x1, y1, x2, y2, width, height)
                    )

            cv2.putText(
                frame,
                f"FPS: {fps:.2f}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (255, 0, 0),
                2,
            )

            grid_color = (255, 255, 255)
            for index in range(1, GRID_SIZE):
                x = int(index * width / GRID_SIZE)
                cv2.line(frame, (x, 0), (x, height), grid_color, 1)

                y = int(index * height / GRID_SIZE)
                cv2.line(frame, (0, y), (width, y), grid_color, 1)

            if len(detected_grids) >= GRID_DETECTION_THRESHOLD:
                if not notification_sent:
                    waste_level = waste_level_from_grid_count(len(detected_grids))
                    dht_reading = read_dht22(dht_device)
                    lux = read_light(light_sensor_bus)
                    message = format_alert_message(waste_level, dht_reading, lux)

                    alert_text = "GRID LIMIT"
                    alert_text_size = cv2.getTextSize(
                        alert_text, cv2.FONT_HERSHEY_SIMPLEX, 1, 2
                    )[0]
                    alert_x = (width - alert_text_size[0]) // 2
                    alert_y = height // 2
                    cv2.putText(
                        frame,
                        alert_text,
                        (alert_x, alert_y),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1,
                        (0, 0, 255),
                        2,
                    )

                    send_telegram_message(
                        telegram_bot_token, telegram_chat_id, message
                    )
                    time.sleep(3)
                    notification_sent = True
            else:
                notification_sent = False

            cv2.putText(
                frame,
                f"Filled Grids: {len(detected_grids)}",
                (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (255, 0, 0),
                2,
            )

            cv2.imshow(WINDOW_TITLE, frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    except KeyboardInterrupt:
        pass
    finally:
        capture.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
