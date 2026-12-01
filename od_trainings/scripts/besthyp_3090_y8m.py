from ultralytics import YOLO
import yaml

def main():
    # Load tuned hyperparameters (from your YOLOv8s tuning)
    with open("configs/tune_3090_y8s_dataset_v2/best_hyperparameters.yaml", "r") as f:
        hyp = yaml.safe_load(f)

    # YOLOv8m model
    model = YOLO("yolov8m.pt")

    model.train(
        data="data/dataset.yaml",   
        imgsz=416,
        batch=128,                   
        epochs=150,
        patience=100,               
        seed=42,
        device=0,
        project="runs",
        name="besthyp_dataset_v2_3090_y8m",
        **hyp
    )

if __name__ == "__main__":
    main()