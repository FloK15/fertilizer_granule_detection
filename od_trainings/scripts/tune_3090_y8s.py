from ultralytics import YOLO

# 1) Model laden
model = YOLO("yolov8s.pt")

# 2) Tuning starten (Default search space, wenn space=None)
model.tune(
    data="data/dataset.yaml",
    imgsz=416,
    epochs=40,
    iterations=60,
    batch=192,
    seed=42,
    device=0,
    project="runs",
    name="tune_3090_y8s_dataset_v2",
    # Optional: wenn es unterbrochen wird,mit resume=True fortsetzen
    resume=False,
)