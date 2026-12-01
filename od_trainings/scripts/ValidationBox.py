# -*- coding: utf-8 -*-
"""
Validierung der OD-Detektionen (YOLOv8-Bounding-Boxes) gegen die Ground Truth (Masterarbeit Koeck, Kap. 3, „Detektionsleistung auf Einzelobjekt-Ebene“)
Treffer (TP), wenn eine Box mindestens einen noch freien Ground-Truth-Punkt umschliesst (Point-in-Polygon).
Jeder GT-Punkt wird hoechstens einmal zugeordnet. Boxen ohne GT-Punkt = FP, nicht zugeordnete GT-Punkte = FN.
"""

from qgis.core import (
    QgsProcessing,
    QgsProcessingAlgorithm,
    QgsProcessingParameterVectorLayer,
    QgsProcessingParameterFeatureSink,
    QgsProcessingParameterFileDestination,
    QgsSpatialIndex,
    QgsFeatureSink
)
import csv


class CVDetectionValidationBBox(QgsProcessingAlgorithm):

    GT = 'GT'
    DET = 'DET'
    TP = 'TP'
    FP = 'FP'
    FN = 'FN'
    STATS = 'STATS'

    def name(self):
        return 'cv_detection_validation_bbox'

    def displayName(self):
        return 'OD Box Detection Validation (TP / FP / FN)'

    def group(self):
        return 'Computer Vision'

    def groupId(self):
        return 'computer_vision'

    def createInstance(self):
        return CVDetectionValidationBBox()

    def initAlgorithm(self, config=None):

        self.addParameter(
            QgsProcessingParameterVectorLayer(
                self.GT, 'Ground Truth Punkte',
                types=[QgsProcessing.TypeVectorPoint]
            )
        )

        self.addParameter(
            QgsProcessingParameterVectorLayer(
                self.DET, 'Detection Bounding Boxes',
                types=[QgsProcessing.TypeVectorPolygon]
            )
        )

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

        gt_features_list = list(gt_layer.getFeatures())
        det_features_list = list(det_layer.getFeatures())

        # Spatial Index für GT-Punkte
        gt_index = QgsSpatialIndex()
        gt_features = {}
        for f in gt_features_list:
            gt_index.insertFeature(f)
            gt_features[f.id()] = f

        matched_gt_ids = set()
        tp_features = []
        fp_features = []

        # Jede Bounding Box prüfen
        for det in det_features_list:
            det_geom = det.geometry()
            bbox = det_geom.boundingBox()

            # Kandidaten-GT-Punkte über Spatial Index holen
            candidate_gt_ids = gt_index.intersects(bbox)

            matched_gt = None

            for gid in candidate_gt_ids:
                if gid in matched_gt_ids:
                    continue

                gt_geom = gt_features[gid].geometry()

                # Prüfen, ob GT-Punkt wirklich in Polygon/Bounding Box liegt
                if det_geom.contains(gt_geom) or det_geom.intersects(gt_geom):
                    matched_gt = gid
                    break

            if matched_gt is not None:
                matched_gt_ids.add(matched_gt)
                tp_features.append(det)
            else:
                fp_features.append(det)

        # GT-Punkte ohne passende Bounding Box = FN
        fn_features = [f for f in gt_features_list if f.id() not in matched_gt_ids]

        # Statistik
        TP = len(tp_features)
        FP = len(fp_features)
        FN = len(fn_features)

        precision = TP / (TP + FP) if (TP + FP) > 0 else 0.0
        recall = TP / (TP + FN) if (TP + FN) > 0 else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

        stats_path = self.parameterAsFileOutput(parameters, self.STATS, context)
        with open(stats_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f, delimiter=';')
            writer.writerow(['TP', 'FP', 'FN', 'Precision', 'Recall', 'F1'])
            writer.writerow([TP, FP, FN, precision, recall, f1])

        results = {self.STATS: stats_path}

        # TP-Sink
        if self._wants_sink(parameters, self.TP):
            tp_sink, tp_id = self.parameterAsSink(
                parameters, self.TP, context,
                det_layer.fields(), det_layer.wkbType(), det_layer.sourceCrs()
            )
            if tp_sink is not None:
                for f in tp_features:
                    tp_sink.addFeature(f, QgsFeatureSink.FastInsert)
                results[self.TP] = tp_id

        # FP-Sink
        if self._wants_sink(parameters, self.FP):
            fp_sink, fp_id = self.parameterAsSink(
                parameters, self.FP, context,
                det_layer.fields(), det_layer.wkbType(), det_layer.sourceCrs()
            )
            if fp_sink is not None:
                for f in fp_features:
                    fp_sink.addFeature(f, QgsFeatureSink.FastInsert)
                results[self.FP] = fp_id

        # FN-Sink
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