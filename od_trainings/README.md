# YOLOv8-Training

Alle Befehle aus diesem Ordner (`od_trainings/`) ausführen. Umgebung: `conda env create -f environment.yml` (Python 3.10, PyTorch mit CUDA, Ultralytics 8.4.14).

| Skript | Zweck |
|---|---|
| `scripts/prepare_dataset_grouped_split.py` | Gruppierter Split der annotierten Kacheln in Train/Val/Test (seed 42) → `data/splits/` |
| `scripts/tune_3090_y8s.py` | Hyperparameter-Tuning mit YOLOv8s → `configs/tune_*/best_hyperparameters.yaml` |
| `scripts/besthyp_3090_y8m.py` | **Finales Training** YOLOv8m mit den getunten Hyperparametern → Lauf `besthyp_dataset_v2_3090_y8m` |
| `scripts/besthyp_3090_y8s.py`, `red_besthyp_3090_y8s.py` | Vergleichsläufe mit YOLOv8s |
| `scripts/test.py` | Auswertung eines Modells auf dem Test-Split |
| `scripts/generate_onnx.py` | Export von `best.pt` nach ONNX (imgsz 640, Opset 15) für das QGIS-Plugin Deepness |
| `scripts/ValidationBox.py` | QGIS-Processing-Skript: Validierung der Bounding Boxes gegen die Ground-Truth-Punkte (Point-in-Box) |

- `configs/` – Trainings- und Tuning-Konfigurationen
- `experiments/` – `args.yaml` und `results.csv` aller Läufe, `dataset_notes.md` (Korrektur Datensatz v2)
- `data/dataset.yaml`, `data/splits/` – Datensatzdefinition (Klassen: white, red, brown) und Splits

Die Bilder und Labels (`data/dataset/`) sowie die Gewichte (`*.pt`) sind nicht im Repository. Die finalen Gewichte liegen im GitHub-Release.
