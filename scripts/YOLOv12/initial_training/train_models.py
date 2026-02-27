import time
from datetime import timedelta
from pathlib import Path
from ultralytics import YOLO

def train_yolo(model_name: str, config_path: str, log_file: str):
    start_time = time.time()
    print(f"Starting training for: {model_name}")
    model = YOLO(model_name)
    run_name = f"{Path(model_name).stem}_training"
    model.train(data=config_path, epochs=200, imgsz=640, batch=-1, device=0, save_period=25, cos_lr=True, name=run_name, patience=10)
    elapsed_time = time.time() - start_time
    formatted_time = str(timedelta(seconds=int(elapsed_time)))
    with Path(log_file).open('a') as f:
        f.write(f"{model_name}: Execution time: {formatted_time}.\n")
    print(f"Finished {model_name} in {formatted_time}")

if __name__ == "__main__":
    YAML_CONFIG = '/ext_data/armand/yolo_config.yaml'
    LOG_FILE = 'training_execution_times.txt'
    models_to_train = ['yolo12n.pt', 'yolo12s.pt', 'yolo12m.pt']
    for model in models_to_train:
        train_yolo(model, YAML_CONFIG, LOG_FILE)