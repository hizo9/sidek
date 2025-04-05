from pathlib import Path

from ultralytics import YOLO

PROJECT_DIR = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_DIR / "best_ncnn_model"
SOURCE_PATH = PROJECT_DIR / "images"
CONFIDENCE_THRESHOLD = 0.1


def main():
    model = YOLO(str(MODEL_PATH), task="detect")
    results = model(str(SOURCE_PATH), stream=True, conf=CONFIDENCE_THRESHOLD)
    for result in results:
        result.show()


if __name__ == "__main__":
    main()
