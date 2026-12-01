# Fertilizer Granule Detection

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24731395.svg)](https://doi.org/10.5281/zenodo.24731395)

Code und Auswertungsdaten zur Masterarbeit

**„Automatisierte Detektion von Mineraldüngerkörnern mittels bildbasierter Verfahren im Vergleich zu manuellen Referenzmethoden“**
Florian Köck, Universität für Bodenkultur Wien (BOKU), Institut für Landtechnik, 2026
Betreuung: Dipl.-Ing. Dr. Florian Kitzler, BS; Assoc. Prof. Priv.-Doz. DI Dr. nat. techn. Alexander Bauer

*English summary: Code and evaluation data for a master's thesis comparing catch trays, the AMAZONE EasyCheck mat, a classical computer-vision pipeline and a YOLOv8 object detector for counting mineral fertilizer granules in UAV images across five field trials.*

---

## Inhalt

| Ordner | Inhalt | Kapitel der Arbeit |
|---|---|---|
| `cv_pipeline/` | Klassische CV-Pipeline als QGIS-Processing-Skript, dreistufige Hyperparameter-Suche, Punkt-Validierung (10 mm) | 3.12 |
| `od_trainings/` | YOLOv8-Training, Hyperparameter-Tuning, Konfigurationen, Datensatz-Splits, ONNX-Export, Box-Validierung | 3.13 |
| `analysis/` | R-Skripte der statistischen Auswertung (Übereinstimmung, Detektion, Querverteilung, VK) | 3.14, 4 |
| `mat_counting/` | Computergestützte Vorzählung der EasyCheck-Matten aus Smartphone-Fotos (Entzerrung über die violetten Eckquadrate, Kalibrierung auf das 54 × 34 cm-Messfeld) | 3 (Auswertungsmatten) |
| `figures/` | Python-Skripte für Heatmap und Beispielbilder der Diskussion | 4, 5 |
| `data/results/` | Auswertungsdaten je Versuch (Kornanzahl, Masse je Position und Methode), Detektionsmetriken, Heatmap-Daten | – |

Die fünf Feldversuche sind durchgehend als **Versuch 1–5** bezeichnet.

## Finales Modell

Das in der Arbeit verwendete Modell ist der Lauf **`besthyp_dataset_v2_3090_y8m`** (YOLOv8m, Hyperparameter aus `od_trainings/configs/tune_3090_y8s_dataset_v2/best_hyperparameters.yaml`, imgsz 416, batch 128, 150 Epochen, seed 42).
Die Gewichte (`best.pt`) und das für das QGIS-Plugin Deepness exportierte ONNX-Modell (imgsz 640, Opset 15) liegen als Anhang im **GitHub-Release** dieses Repositorys.

## Ausführen

### Statistische Auswertung (R)

R 4.5.1 mit den Paketen `readr`, `dplyr`, `tidyr`, `tibble`, `purrr`, `stringr`, `ggplot2`:

```r
install.packages(c("readr", "dplyr", "tidyr", "tibble", "purrr", "stringr", "ggplot2"))
```

`fertilizer_granule_detection.Rproj` in RStudio öffnen (setzt das Arbeitsverzeichnis auf den Hauptordner) und die Skripte in `analysis/` in Nummernreihenfolge ausführen. Skript 06 benötigt die Ausgaben von 01 und 02. Ergebnisse landen in `output/tables/` und `output/figures/`.

### Abbildungen (Python)

```bash
pip install -r requirements.txt
python figures/11_Heatmap_Drohnenzone.py
```

Skript 11 läuft mit den Daten in `data/results/`. Die Skripte 12–17 benötigen zusätzlich die Rohdaten (Orthofotos und Punktlayer, siehe unten). Deren Ordner wird über die Umgebungsvariable `MA_DATA` angegeben (Standard: `data/raw/`), Struktur `<MA_DATA>/Versuch1 … Versuch5`.

### CV-Pipeline (QGIS)

Die drei Skripte in `cv_pipeline/` werden in QGIS (3.28–3.38, mit OpenCV im QGIS-Python) über *Verarbeitung → Werkzeugkiste → Skripte → Skript zur Werkzeugkiste hinzufügen* registriert. Die Hyperparameter-Suche ruft den Detektor (`script:fertilizer_detector_v3`) und die Validierung (`script:cv_detection_validation`) auf.

### Mattenzählung

```bash
python mat_counting/easycheck_kornzaehler.py BILD.jpg          # interaktiv, Regler einstellen, 's' speichert die Einstellungen
python mat_counting/easycheck_kornzaehler.py --batch ORDNER    # alle Fotos eines Ordners mit den gespeicherten Einstellungen
```

### YOLOv8-Training

Siehe `od_trainings/README.md`.

## Daten

`data/results/` enthält alle Daten, die für die statistische Auswertung (Kapitel 4) nötig sind. Die Rohdaten (UAV-Einzelaufnahmen, Orthomosaike, Ground-Truth- und Detektionslayer, annotierte Trainingskacheln) sind wegen ihres Umfangs nicht enthalten und können beim Autor angefragt werden.

## Lizenz

Der Code steht unter der MIT-Lizenz (siehe `LICENSE`). Das YOLOv8-Training nutzt die Bibliothek [Ultralytics](https://github.com/ultralytics/ultralytics) (AGPL-3.0).

## Zitieren

Code und Modell (Version 1.0):

> Köck, F. (2026). *fertilizer_granule_detection: Code und Modell zur Masterarbeit* (Version 1.0) [Software]. Zenodo. https://doi.org/10.5281/zenodo.24731395

```bibtex
@software{koeck_2026_fertilizer,
  author    = {Köck, Florian},
  title     = {fertilizer\_granule\_detection: Code und Modell zur Masterarbeit},
  year      = {2026},
  version   = {v1.0},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.24731395},
  url       = {https://doi.org/10.5281/zenodo.24731395}
}
```
