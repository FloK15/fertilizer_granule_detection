# -*- coding: utf-8 -*-
"""
Versuchsspezifische Hyperparameter-Optimierung der CV-Pipeline (Masterarbeit Koeck, Abschnitt 3.12.3)

Dreistufiges Grid-Search als QGIS-Processing-Algorithmus:
  Phase 1  HSV-Farbmaske     : alle (V_min, S_max); Kandidaten = F1 >= F1_max - EPSILON (0,03)
  Phase 2  Flaechenfilter    : je Kandidat alle (A_min, A_max), beste Kombination je Kandidat (Look-ahead);
                               die drei besten Quadrupel gehen in Phase 3
  Phase 3  Form und Textur   : je Quadrupel alle (Rundheit, Textur)
Finale Parameter = Kombination mit hoechstem F1 in Phase 3 (aus der Ergebnis-CSV).

Feste Startwerte: Phase 1 A_min 50, A_max 350, Rundheit 0,0, Textur 40; Phase 2 Rundheit 0,0, Textur 40.
Seitenverhaeltnis (ASPECT) in allen Phasen fest 1,0 (= umschliessendes Rechteck Breite/Hoehe <= 2).
Die Wertelisten (V_LIST ... TEXTURE_LIST) wurden je Versuch anhand einer Sichtpruefung angepasst.

Benoetigt die im QGIS-Processing registrierten Skripte
  script:fertilizer_detector_v3   (cv_pipeline.py)
  script:cv_detection_validation  (ValidationPoint.py, Matching-Radius 10 mm)
"""

from qgis.core import (
    QgsProcessing,
    QgsProcessingAlgorithm,
    QgsProcessingParameterMultipleLayers,
    QgsProcessingParameterVectorLayer,
    QgsProcessingParameterFileDestination,
    QgsProcessingException
)
from qgis import processing
import csv


class FertilizerHyperparameterSearch(QgsProcessingAlgorithm):

    RASTERS = 'RASTERS'
    GT = 'GT'
    OUTCSV = 'OUTCSV'

    EPSILON = 0.03   # Robust-Auswahl Phase 1: Kandidaten mit F1 >= F1_max - EPSILON

    def name(self):
        return 'fertilizer_hyperparameter_search'

    def displayName(self):
        return 'Fertilizer Detector – Hyperparameter-Suche (Phase 1–3, Look-ahead)'

    def group(self):
        return 'Agrar – Bildauswertung'

    def groupId(self):
        return 'ag_image_tools'

    def createInstance(self):
        return FertilizerHyperparameterSearch()

    def initAlgorithm(self, config=None):

        self.addParameter(
            QgsProcessingParameterMultipleLayers(
                self.RASTERS,
                'Raster (ein Versuch)',
                layerType=QgsProcessing.TypeRaster
            )
        )

        self.addParameter(
            QgsProcessingParameterVectorLayer(
                self.GT,
                'Ground Truth Punktlayer',
                types=[QgsProcessing.TypeVectorPoint]
            )
        )

        self.addParameter(
            QgsProcessingParameterFileDestination(
                self.OUTCSV,
                'Ergebnis CSV',
                'CSV (*.csv)'
            )
        )

    # --------------------------------------------------

    def _filter_gt_by_det_ids(self, gt_layer, det_layer, context, feedback):
        id_idx = det_layer.fields().indexFromName('id')
        if id_idx == -1:
            raise QgsProcessingException("DET hat kein Feld 'id'.")

        det_ids = sorted(det_layer.uniqueValues(id_idx))
        if not det_ids:
            return gt_layer

        ids_sql = ",".join("'" + str(i).replace("'", "''") + "'" for i in det_ids)
        expr = "\"id\" IN ({})".format(ids_sql)

        return processing.run(
            "qgis:extractbyexpression",
            {"INPUT": gt_layer, "EXPRESSION": expr, "OUTPUT": "TEMPORARY_OUTPUT"},
            context=context, feedback=feedback
        )["OUTPUT"]

    def _run_detector(self, rasters, vmin, smax, min_area, max_area,
                  round_thr, texture_thr, context, feedback):
        return processing.run(
            'script:fertilizer_detector_v3',
            {
                'RASTER_LIST': rasters,
                'VMIN': vmin,
                'SMAX': smax,
                'MIN_AREA': min_area,
                'MAX_AREA': max_area,
                'ROUND': round_thr,
                'ASPECT': 1.0,
                'TEXTURE': texture_thr,
                'CREATE_HEATMAP': False,
                'HEATMAP': 'TEMPORARY_OUTPUT',   # ← DAS hat gefehlt
                'POINTS': 'TEMPORARY_OUTPUT'
            },
            context=context, feedback=feedback
        )['POINTS']


    def _run_validation(self, gt_layer, det_layer, context, feedback, radius=0.01):
        stats = processing.run(
            'script:cv_detection_validation',
            {
                'GT': gt_layer,
                'DET': det_layer,
                'RADIUS': radius,
                'TP': 'TEMPORARY_OUTPUT',
                'FP': 'TEMPORARY_OUTPUT',
                'FN': 'TEMPORARY_OUTPUT',
                'STATS': 'TEMPORARY_OUTPUT'
            },
            context=context, feedback=feedback
        )

        with open(stats['STATS'], encoding='utf-8') as f:
            r = list(csv.DictReader(f, delimiter=';'))[0]

        TP, FP, FN = int(r['TP']), int(r['FP']), int(r['FN'])
        precision = TP / (TP + FP) if (TP + FP) > 0 else 0.0
        recall    = TP / (TP + FN) if (TP + FN) > 0 else 0.0
        f1        = (2 * precision * recall / (precision + recall)
                     if (precision + recall) > 0 else 0.0)

        return TP, FP, FN, precision, recall, f1

    # --------------------------------------------------

    def processAlgorithm(self, parameters, context, feedback):

        rasters = self.parameterAsLayerList(parameters, self.RASTERS, context)
        gt = self.parameterAsVectorLayer(parameters, self.GT, context)
        out_csv = self.parameterAsFileOutput(parameters, self.OUTCSV, context)

        if not rasters or gt is None:
            raise QgsProcessingException('Raster oder Ground Truth fehlen.')

        # Parameter-Räume (je Versuch angepasst; hier die Ausgangswerte)
        V_LIST = [60,80,100,120,140,160]
        S_LIST = [20,40,60,80,100,120,140,160]

        MIN_AREA_LIST = [20,40,60,80]
        MAX_AREA_LIST = [250,350,450,600]

        ROUND_LIST = [0.0,0.2,0.4,0.6]
        TEXTURE_LIST = [10,20,30,40,50]

        rows = []

        # ========= PHASE 1: HSV-Farbmaske (V_min, S_max) =========
        phase1_all = []

        for v in V_LIST:
            for s in S_LIST:
                det = self._run_detector(rasters, v, s, 50, 350, 0.0, 40.0, context, feedback)
                gt_f = self._filter_gt_by_det_ids(gt, det, context, feedback)
                TP, FP, FN, p, r, f1 = self._run_validation(gt_f, det, context, feedback)

                rows.append(['1', v, s, '', '', '', '',
                             TP, FP, FN, round(p,4), round(r,4), round(f1,4)])

                phase1_all.append((f1, v, s))

        best_f1_phase1 = max(f1 for f1,_,_ in phase1_all)
        phase1_candidates = [(v,s) for f1,v,s in phase1_all
                              if f1 >= best_f1_phase1 - self.EPSILON]

        feedback.pushInfo(f"PHASE 1 Kandidaten (ε={self.EPSILON}): {phase1_candidates}")

        # ========= PHASE 2: Flächenfilter (A_min, A_max), Look-ahead =========
        phase2_best = []

        for v, s in phase1_candidates:
            best_local_f1 = -1
            best_pair = None

            for min_a in MIN_AREA_LIST:
                for max_a in MAX_AREA_LIST:
                    det = self._run_detector(rasters, v, s, min_a, max_a, 0.0, 40.0, context, feedback)
                    gt_f = self._filter_gt_by_det_ids(gt, det, context, feedback)
                    TP, FP, FN, p, r, f1 = self._run_validation(gt_f, det, context, feedback)

                    rows.append(['2', v, s, min_a, max_a, '', '',
                                 TP, FP, FN, round(p,4), round(r,4), round(f1,4)])

                    if f1 > best_local_f1:
                        best_local_f1 = f1
                        best_pair = (v, s, min_a, max_a)

            if best_pair:
                phase2_best.append((best_local_f1, *best_pair))

        top3_phase2 = sorted(phase2_best, reverse=True)[:3]
        feedback.pushInfo(f"TOP-3 nach Phase 2 (Look-ahead): {top3_phase2}")

        # ========= PHASE 3: Form- und Texturfilter (Rundheit, Textur) =========
        for f1_p2, v, s, min_a, max_a in top3_phase2:
            for rnd in ROUND_LIST:
                for tex in TEXTURE_LIST:
                    det = self._run_detector(
                        rasters, v, s, min_a, max_a,
                        rnd, tex, context, feedback
                    )
                    gt_f = self._filter_gt_by_det_ids(gt, det, context, feedback)
                    TP, FP, FN, p, r, f1 = self._run_validation(gt_f, det, context, feedback)

                    rows.append(['3', v, s, min_a, max_a, rnd, tex,
                                 TP, FP, FN, round(p,4), round(r,4), round(f1,4)])

        # ========= CSV =========
        with open(out_csv, 'w', newline='', encoding='utf-8') as f:
            w = csv.writer(f, delimiter=';')
            w.writerow([
                'PHASE',
                'VMIN','SMAX',
                'MIN_AREA','MAX_AREA',
                'ROUND','TEXTURE',
                'TP','FP','FN',
                'Precision','Recall','F1'
            ])
            for r in rows:
                w.writerow(r)

        return {'OUTCSV': out_csv}
