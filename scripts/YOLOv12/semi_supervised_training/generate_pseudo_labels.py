from ultralytics import YOLO
from pathlib import Path

def generate_ssl_labels(weights_path: str, img_dir: str, output_dir: str, conf_thresh: float):
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    model = YOLO(weights_path)
    print(f"Generating pseudo-labels for {img_dir}...")
    model.predict(source=img_dir, save_txt=True, save_conf=True, conf=conf_thresh, project=output_dir, name="labels", exist_ok=True)
    print(f"Pseudo-labels saved to {output_dir}/labels")

if __name__ == "__main__":
    generate_ssl_labels("/home/armand/ext_data/yolov12/runs/detect/yolo12x_training_full_2/weights/best.pt", "/home/armand/ext_data/data_upload/images/train", "/home/armand/ext_data/yolov12_semi_supervised_learning", 0.294)