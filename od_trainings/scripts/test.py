from pathlib import Path
from ultralytics import YOLO
from multiprocessing import freeze_support

def main():
    # Finales Modell der Arbeit (Lauf besthyp_dataset_v2_3090_y8m); Pfad relativ zu od_trainings/
    root = Path(__file__).resolve().parents[1]
    model = YOLO(root / "runs" / "detect" / "runs" / "besthyp_dataset_v2_3090_y8m" / "weights" / "best.pt")

    metrics = model.val(
        data="data/dataset.yaml",
        split="test",
        imgsz=416,
        batch=32,
        conf=0.25,
        device=0,
        workers=0,
        project="runs/test_compare",
        name="besthyp_dataset_v2_3090_y8m"
    )

    print(metrics)

if __name__ == "__main__":
    freeze_support()
    main()