import cv2
from ultralytics import YOLO

def process_video(input_path: str, output_path: str, model_path: str):
    model = YOLO(model_path)
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        print(f"Error: Cannot open {input_path}")
        return
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    print("Processing video...")
    while cap.isOpened():
        success, frame = cap.read()
        if not success: break
        results = model(frame)
        annotated_frame = results[0].plot()
        inf_time_ms = results[0].speed['inference']
        if inf_time_ms > 0:
            cv2.putText(annotated_frame, f"FPS: {1000 / inf_time_ms:.1f}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2, cv2.LINE_AA)
        out.write(annotated_frame)
    cap.release()
    out.release()
    print(f"Done! Annotated video saved as {output_path}")

if __name__ == "__main__":
    process_video("input.mp4", "output_annotated.mp4", "yolov12n_ncnn_model")