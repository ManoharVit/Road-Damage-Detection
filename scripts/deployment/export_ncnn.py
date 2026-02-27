from ultralytics import YOLO
from pathlib import Path

def export_for_edge(weights_path: str, image_size: int = 640):
    if not Path(weights_path).exists():
        raise FileNotFoundError(f"Weights not found at {weights_path}")
    print(f"Exporting {weights_path} to NCNN format...")
    model = YOLO(weights_path)
    model.export(format="ncnn", imgsz=image_size)
    print("Export complete. Ready for deployment.")

if __name__ == "__main__":
    export_for_edge("yolov12n_best.pt")