from pathlib import Path
from ultralytics import YOLO

# Finales Modell (Lauf besthyp_dataset_v2_3090_y8m); Pfad relativ zu od_trainings/
ROOT = Path(__file__).resolve().parents[1]

model = YOLO(ROOT / "runs" / "detect" / "runs" / "besthyp_dataset_v2_3090_y8m" / "weights" / "best.pt")
model.export(format="onnx", imgsz=640, opset=15, simplify=True)