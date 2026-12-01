# -*- coding: utf-8 -*-
"""
Validierung der CV-Detektionen gegen die Ground Truth (Masterarbeit Koeck, Kap. 3, „Detektionsleistung auf Einzelobjekt-Ebene“)
Treffer (TP), wenn ein Detektionspunkt <= RADIUS (Standard 0,01 m = 10 mm) vom naechsten noch
freien Ground-Truth-Punkt entfernt ist. Jeder GT-Punkt wird hoechstens einmal zugeordnet,
weitere Detektionen am selben Punkt zaehlen als FP. Nicht zugeordnete GT-Punkte = FN.
"""

from qgis.core import (
    QgsProcessing,
    QgsProcessingAlgorithm,
    QgsProcessingParameterVectorLayer,
    QgsProcessingParameterNumber,
    QgsProcessingParameterFeatureSink,
    QgsProcessingParameterFileDestination,
    QgsSpatialIndex,
    QgsFeatureSink
)
import csv


class CVDetectionValidation(QgsProcessingAlgorithm):

    GT = 'GT'
    DET = 'DET'
    RADIUS = 'RADIUS'
    TP = 'TP'
    FP = 'FP'
    FN = 'FN'
    STATS = 'STATS'

    def name(self):
        return 'cv_detection_validation'

    def displayName(self):
        return 'CV Point Detection Validation (TP / FP / FN)'

    def group(self):
        return 'Computer Vision'

    def groupId(self):
        return 'computer_vision'

    def createInstance(self):
        return CVDetectionValidation()

    def initAlgorithm(self, config=None):

        self.addParameter(
            QgsProcessingParameterVectorLayer(
                self.GT, 'Ground Truth Punkte',
                types=[QgsProcessing.TypeVectorPoint]
            )
        )

        self.addParameter(
            QgsProcessingParameterVectorLayer(
                self.DET, 'Detection Punkte',
                types=[QgsProcessing.TypeVectorPoint]
            )
        )

        self.addParameter(
            QgsProcessingParameterNumber(
                self.RADIUS, 'Matching-Radius',
                QgsProcessingParameterNumber.Double,
                defaultValue=0.01
            )
        )

        # IMPORTANT: sinks bleiben drin, aber wir erlauben "SKIP" als Wert
        self.addParameter(QgsProcessingParameterFeatureSink(self.TP, 'True Positives'))
        self.addParameter(QgsProcessingParameterFeatureSink(self.FP, 'False Positives'))
        self.addParameter(QgsProcessingParameterFeatureSink(self.FN, 'False Negatives'))

        self.addParameter(
            QgsProcessingParameterFileDestination(
                self.STATS, 'Statistik (CSV)', 'CSV (*.csv)'
            )
        )

    def _wants_sink(self, parameters, key):
        """Return True if sink should be created (not SKIP)."""
        val = parameters.get(key, None)
        if val is None:
            return False
        if isinstance(val, str) and val.strip().upper() == 'SKIP':
            return False
        return True

    def processAlgorithm(self, parameters, context, feedback):

        gt_layer = self.parameterAsVectorLayer(parameters, self.GT, context)
        det_layer = self.parameterAsVectorLayer(parameters, self.DET, context)
        radius = self.parameterAsDouble(parameters, self.RADIUS, context)

        # 🔒 GT einmal holen (stabiler + schneller)
        gt_features_list = list(gt_layer.getFeatures())

        # Spatial index
        gt_index = QgsSpatialIndex()
        gt_features = {}
        for f in gt_features_list:
            gt_index.insertFeature(f)
            gt_features[f.id()] = f

        matched_gt_ids = set()
        tp_features = []
        fp_features = []

        for det in det_layer.getFeatures():
            geom = det.geometry()
            nearest_ids = gt_index.intersects(geom.buffer(radius, 8).boundingBox())

            min_dist = None
            matched_gt = None

            for gid in nearest_ids:
                if gid in matched_gt_ids:
                    continue

                dist = geom.distance(gt_features[gid].geometry())
                if dist <= radius:
                    if min_dist is None or dist < min_dist:
                        min_dist = dist
                        matched_gt = gid

            if matched_gt is not None:
                matched_gt_ids.add(matched_gt)
                tp_features.append(det)
            else:
                fp_features.append(det)

        fn_features = [f for f in gt_features_list if f.id() not in matched_gt_ids]

        # Statistik
        TP = len(tp_features)
        FP = len(fp_features)
        FN = len(fn_features)

        precision = TP / (TP + FP) if (TP + FP) > 0 else 0.0
        recall    = TP / (TP + FN) if (TP + FN) > 0 else 0.0
        f1        = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

        stats_path = self.parameterAsFileOutput(parameters, self.STATS, context)
        with open(stats_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f, delimiter=';')
            writer.writerow(['TP', 'FP', 'FN', 'Precision', 'Recall', 'F1'])
            writer.writerow([TP, FP, FN, precision, recall, f1])

        results = {self.STATS: stats_path}

        # ✅ Sinks nur erzeugen, wenn NICHT "SKIP"
        if self._wants_sink(parameters, self.TP):
            tp_sink, tp_id = self.parameterAsSink(
                parameters, self.TP, context,
                det_layer.fields(), det_layer.wkbType(), det_layer.sourceCrs()
            )
            if tp_sink is not None:
                for f in tp_features:
                    tp_sink.addFeature(f, QgsFeatureSink.FastInsert)
                results[self.TP] = tp_id

        if self._wants_sink(parameters, self.FP):
            fp_sink, fp_id = self.parameterAsSink(
                parameters, self.FP, context,
                det_layer.fields(), det_layer.wkbType(), det_layer.sourceCrs()
            )
            if fp_sink is not None:
                for f in fp_features:
                    fp_sink.addFeature(f, QgsFeatureSink.FastInsert)
                results[self.FP] = fp_id

        if self._wants_sink(parameters, self.FN):
            fn_sink, fn_id = self.parameterAsSink(
                parameters, self.FN, context,
                gt_layer.fields(), gt_layer.wkbType(), gt_layer.sourceCrs()
            )
            if fn_sink is not None:
                for f in fn_features:
                    fn_sink.addFeature(f, QgsFeatureSink.FastInsert)
                results[self.FN] = fn_id

        return results
