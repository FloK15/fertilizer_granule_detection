from ultralytics import YOLO
import yaml

def main():

    model = YOLO("yolov8s.pt")

    with open("configs/tune_3090_y8s/best_hyperparameters.yaml", "r") as f:
        hyp = yaml.safe_load(f)

    model.train(
        data="data/dataset.yaml",
        imgsz=416,
        batch=192,
        epochs=150,
        seed=42,
        device=0,
        project="runs",
        name="besthyp_3090_y8s_dataset_v2",
        **hyp
    )

if __name__ == "__main__":
    main()