# -*- coding: utf-8 -*-
"""
Fertilizer Detector (Processing) – v3.3 (Color + Texture aware, stable, multi-raster)
Kompatibel mit QGIS 3.28–3.38, crash-safe ohne readAll()

Masterarbeit Koeck, Abschnitt 3.12.2. Ablauf: RGB -> HSV, Farbmaske (V >= VMIN, S <= SMAX),
Opening 3x3, findContours (RETR_EXTERNAL), Filter je Kontur in der Reihenfolge Flaeche,
Seitenverhaeltnis, Rundheit, Textur (Mittel des Laplacian-Betrags), Ausgabe Schwerpunkt als Punkt.
In der Arbeit verwendet: ASPECT = 1,0 (nur Breite/Hoehe <= 2 wird geprueft).
"""

from qgis.PyQt.QtCore import QCoreApplication, QVariant
from qgis.core import (
    QgsProcessing, QgsProcessingAlgorithm,
    QgsProcessingParameterRasterLayer, QgsProcessingParameterMultipleLayers,
    QgsProcessingParameterNumber, QgsProcessingParameterFeatureSink,
    QgsProcessingParameterBoolean, QgsProcessingParameterRasterDestination,
    QgsProcessingException, QgsFields, QgsField, QgsFeature,
    QgsGeometry, QgsPointXY, QgsWkbTypes,
    QgsCoordinateTransform, QgsCoordinateReferenceSystem, QgsProject
)
import os
import numpy as np

try:
    import cv2
    _HAS_CV2 = True
except Exception:
    _HAS_CV2 = False


class FertilizerDetectorV3(QgsProcessingAlgorithm):
    # Params
    P_RASTER='RASTER'             # optional: Einzelraster (wie bisher)
    P_RASTER_LIST='RASTER_LIST'   # NEU: mehrere Raster
    P_MIN_AREA='MIN_AREA'; P_MAX_AREA='MAX_AREA'
    P_ROUND='ROUND'; P_ASPECT='ASPECT'; P_TEXTURE='TEXTURE'
    P_SMAX='SMAX'; P_VMIN='VMIN'
    P_CREATE_HEATMAP='CREATE_HEATMAP'; P_HEATMAP='HEATMAP'
    # Outputs
    O_POINTS='POINTS'

    def tr(self, t): return QCoreApplication.translate('Processing', t)
    def createInstance(self): return FertilizerDetectorV3()
    def name(self): return 'fertilizer_detector_v3'
    def displayName(self): return self.tr('Fertilizer Detector (Color & Texture Aware) – multi raster')
    def group(self): return self.tr('Agrar – Bildauswertung')
    def groupId(self): return 'ag_image_tools'
    def shortHelpString(self):
        return self.tr(
            "Erkennt Düngerkörner anhand von Farbe (HSV), Textur (Laplacian) und Form.\n"
            "Unterstützt jetzt mehrere Eingaberaster (gemeinsamer Output mit Feld 'id')."
        )

    def initAlgorithm(self, config=None):
        # Einzelraster (kompatibel zu v3.2)
        self.addParameter(QgsProcessingParameterRasterLayer(
            self.P_RASTER, self.tr('Eingabe-Raster (8-bit RGB GeoTIFF) – einzeln'), optional=True))
        # NEU: Mehrfachauswahl
        self.addParameter(QgsProcessingParameterMultipleLayers(
            self.P_RASTER_LIST, self.tr('Eingabe-Raster (8-bit RGB GeoTIFF) – mehrere'),
            layerType=QgsProcessing.TypeRaster, optional=True))

        self.addParameter(QgsProcessingParameterNumber(
            self.P_VMIN, self.tr('Min. Helligkeit V (0–255)'),
            QgsProcessingParameterNumber.Integer, defaultValue=170, minValue=0, maxValue=255))
        self.addParameter(QgsProcessingParameterNumber(
            self.P_SMAX, self.tr('Max. Sättigung S (0–255)'),
            QgsProcessingParameterNumber.Integer, defaultValue=40, minValue=0, maxValue=255))
        self.addParameter(QgsProcessingParameterNumber(
            self.P_MIN_AREA, self.tr('Min. Fläche (Pixel)'),
            QgsProcessingParameterNumber.Integer, defaultValue=3, minValue=1))
        self.addParameter(QgsProcessingParameterNumber(
            self.P_MAX_AREA, self.tr('Max. Fläche (Pixel)'),
            QgsProcessingParameterNumber.Integer, defaultValue=60, minValue=1))
        self.addParameter(QgsProcessingParameterNumber(
            self.P_ROUND, self.tr('Mindest-Rundheit (0–1)'),
            QgsProcessingParameterNumber.Double, defaultValue=0.6, minValue=0.0, maxValue=1.0))
        self.addParameter(QgsProcessingParameterNumber(
            self.P_ASPECT, self.tr('Max. Abweichung Aspect Ratio (1 ± x)'),
            QgsProcessingParameterNumber.Double, defaultValue=0.3, minValue=0.0, maxValue=1.0))
        self.addParameter(QgsProcessingParameterNumber(
            self.P_TEXTURE, self.tr('Max. Texturwert (Laplacian-Mean)'),
            QgsProcessingParameterNumber.Double, defaultValue=15.0, minValue=0.0, maxValue=255.0))

        self.addParameter(QgsProcessingParameterFeatureSink(
            self.O_POINTS, self.tr('Ausgabe-Punkte'), type=QgsProcessing.TypeVectorPoint))

        self.addParameter(QgsProcessingParameterBoolean(
            self.P_CREATE_HEATMAP, self.tr('Heatmap zusätzlich erzeugen'), defaultValue=False))
        self.addParameter(QgsProcessingParameterRasterDestination(
            self.P_HEATMAP, self.tr('Heatmap (optional)')))

    # ---- intern: ein Raster verarbeiten und Features in sink schreiben ----
    def _process_single_raster(self, rl, fields, sink, dest_crs, v_min, s_max, min_a, max_a, min_r, asp_dev, tex_thr, feedback):
        prov = rl.dataProvider()
        if prov.bandCount() < 3:
            feedback.reportError(f"Raster '{rl.name()}' hat <3 Bänder – übersprungen.")
            return 0

        extent = rl.extent()
        w = prov.xSize(); h = prov.ySize()

        # sichere Kopie
        bands = []
        for i in range(3):
            block = prov.block(i + 1, extent, w, h)
            buf = bytes(block.data())
            arr = np.frombuffer(buf, dtype=np.uint8).reshape((h, w)).copy()
            bands.append(arr)

        # QGIS liefert Bänder in RGB-Reihenfolge
        img = np.dstack(bands)  # (H,W,3) RGB

        # HSV aus RGB (korrekt)
        hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
        H, S, V = cv2.split(hsv)

        # Farbmaske
        mask = cv2.inRange(hsv, (0, 0, v_min), (180, s_max, 255))

        # Textur (Laplacian-Mean) – wie v3.2
        lap = cv2.Laplacian(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY), cv2.CV_64F)
        lap_abs = cv2.convertScaleAbs(lap)

        # Opening
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3,3), np.uint8), iterations=1)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        # CRS-Transform, falls nötig
        src_crs = rl.crs()
        need_tx = (src_crs != dest_crs)
        if need_tx:
            tx = QgsCoordinateTransform(src_crs, dest_crs, QgsProject.instance())

        # Pixel → Welt
        px_w = extent.width()/w
        px_h = extent.height()/h
        pixel_area = px_w * px_h
        x_min = extent.xMinimum()
        y_max = extent.yMaximum()

        # id: Layername oder Dateiname
        layer_id = rl.name()
        if not layer_id and rl.source():
            layer_id = os.path.splitext(os.path.basename(rl.source()))[0]

        count = 0
        for cnt in contours:
            area = cv2.contourArea(cnt)
            area_m2 = area * pixel_area
            if area < min_a or area > max_a:
                continue

            x,y,ww,hh = cv2.boundingRect(cnt)
            asp = ww/float(hh) if hh > 0 else 0.0
            if not (1.0-asp_dev <= asp <= 1.0+asp_dev):
                continue

            perim = cv2.arcLength(cnt, True)
            if perim == 0:
                continue
            roundness = 4*np.pi*area/(perim**2)
            if roundness < min_r:
                continue

            M = cv2.moments(cnt)
            if M['m00'] == 0:
                continue
            cx = M['m10']/M['m00']
            cy = M['m01']/M['m00']

            obj = np.zeros_like(V, dtype=np.uint8)
            cv2.drawContours(obj, [cnt], -1, 255, -1)
            tex = float(np.mean(lap_abs[obj==255]))
            if tex > tex_thr:
                continue

            meanV = float(np.mean(V[obj==255]))
            meanS = float(np.mean(S[obj==255]))

            X = x_min + (cx + 0.5) * px_w
            Y = y_max - (cy + 0.5) * px_h
            pt = QgsPointXY(X, Y)
            if need_tx:
                try:
                    pt = tx.transform(pt)
                except Exception:
                    pass

            f = QgsFeature(fields)
            f.setGeometry(QgsGeometry.fromPointXY(pt))
            f['id'] = layer_id
            f['area_px'] = float(area)
            f['area_m2'] = round(area_m2, 20)
            f['round'] = round(float(roundness), 3)
            f['aspect'] = round(float(asp), 3)
            f['texture'] = round(tex, 1)
            f['meanV'] = round(meanV, 1)
            f['meanS'] = round(meanS, 1)
            sink.addFeature(f)
            count += 1

        feedback.pushInfo(f"{count} Düngerkörner in '{layer_id}' erkannt.")
        return count

    def processAlgorithm(self, parameters, context, feedback):
        if not _HAS_CV2:
            raise QgsProcessingException('OpenCV (cv2) ist nicht verfügbar.')

        # Eingaben
        rl_single = self.parameterAsRasterLayer(parameters, self.P_RASTER, context)
        rl_list = self.parameterAsLayerList(parameters, self.P_RASTER_LIST, context) or []
        layers = []
        if rl_list:
            layers = [lyr for lyr in rl_list if hasattr(lyr, 'dataProvider')]
        if not layers and rl_single is not None:
            layers = [rl_single]
        if not layers:
            raise QgsProcessingException('Kein Raster ausgewählt.')

        v_min  = self.parameterAsInt(parameters, self.P_VMIN, context)
        s_max  = self.parameterAsInt(parameters, self.P_SMAX, context)
        min_a  = self.parameterAsInt(parameters, self.P_MIN_AREA, context)
        max_a  = self.parameterAsInt(parameters, self.P_MAX_AREA, context)
        min_r  = self.parameterAsDouble(parameters, self.P_ROUND, context)
        asp_dev= self.parameterAsDouble(parameters, self.P_ASPECT, context)
        tex_thr= self.parameterAsDouble(parameters, self.P_TEXTURE, context)
        make_heat = self.parameterAsBool(parameters, self.P_CREATE_HEATMAP, context)

        # Felder inkl. 'id'
        fields = QgsFields()
        fields.append(QgsField('id', QVariant.String))
        for f in ['area_px','area_m2','round','aspect','texture','meanV','meanS']:
            fields.append(QgsField(f, QVariant.Double))

        # Output-CRS = CRS des ersten Rasters
        dest_crs = layers[0].crs()

        sink, dest_id = self.parameterAsSink(parameters, self.O_POINTS, context, fields, QgsWkbTypes.Point, dest_crs)
        if sink is None:
            raise QgsProcessingException('Konnte Output-Sink nicht erstellen.')

        total_all = 0
        n = len(layers)
        for i, rl in enumerate(layers, 1):
            if feedback.isCanceled():
                break
            feedback.pushInfo(f"[{i}/{n}] Verarbeite '{rl.name() or os.path.basename(rl.source())}' …")
            total_all += self._process_single_raster(
                rl, fields, sink, dest_crs, v_min, s_max, min_a, max_a, min_r, asp_dev, tex_thr, feedback
            )

        feedback.pushInfo(f"Gesamt: {total_all} Düngerkörner in {n} Raster(n).")
        results = {self.O_POINTS: dest_id}

        # Heatmap über alle Punkte
        if make_heat and total_all > 0:
            out = self.parameterAsOutputLayer(parameters, self.P_HEATMAP, context)
            from qgis import processing
            # Pixelgröße approximieren aus erstem Raster
            prov0 = layers[0].dataProvider()
            extent0 = layers[0].extent()
            px = max(extent0.width() / prov0.xSize(), extent0.height() / prov0.ySize())
            processing.run("qgis:heatmapkerneldensityestimation",
                           {'INPUT': dest_id, 'RADIUS': px*5, 'PIXEL_SIZE': px,
                            'KERNEL': 0, 'DECAY': 0.0, 'OUTPUT_VALUE': 0, 'OUTPUT': out},
                           context=context, feedback=context.feedback())
            results[self.P_HEATMAP] = out

        return results
