from ultralytics import YOLO

model = YOLO(r"C:\Users\digi\fertilizer_granule_detection\runs\detect\runs\besthyp_3090_y8m_dataset_v2\weights\best.pt")
model.export(format="onnx", imgsz=640, opset=15, simplify=True)