#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
EasyCheck-Kornzaehler
=====================
Automatische, vergleichbare Auszaehlung von Duengerkoernern auf Amazone
EasyCheck-Matten aus Smartphone-Fotos.

Gezaehlt wird AUSSCHLIESSLICH im genoppten 54 x 34 cm-Messfeld (begrenzt durch
die 4 glatten violetten Eckquadrate). Griff und Rahmen liegen ausserhalb und
werden ignoriert -> dadurch fallen auch die Glanzlichter am Mattenrand weg.

Ablauf:
  1. Matte erkennen (lila) und perspektivisch entzerren.
  2. Messfeld erkennen: genoppt (hohe lokale Textur) UND violett. Der Boden ist
     zwar texturiert, aber nicht violett -> faellt raus. Griff/Rahmen/Eckquadrate
     sind glatt -> fallen raus. Bounding-Box des Feldes = 54 x 34 cm.
  3. Kalibrierung PRO ACHSE ueber das Feld (540 x 340 mm). Korrigiert Restverzerrung.
  4. Koerner segmentieren ueber NEUTRALITAET: ein weisses Korn hat R ~ G ~ B.
     Lila Matte UND Spiegelglanz haben immer ein Gruen-Defizit (Gruen < Rot/Blau).
     gdef = (R+B)/2 - G  -> Korn ~0, Lila/Glanz hoch. Erkennt Koerner auch im
     Noppenschatten (helligkeitsunabhaengig); eine Helligkeitsuntergrenze haelt
     tiefschwarzes Rauschen heraus.
  5. Groessenfilter mit EINSTELLBARER Mindestgroesse (Schieberegler) -> macht die
     Auszaehlung zwischen Duengerarten vergleichbar (Bruchstuecke < Mindestgroesse
     werden nicht mitgezaehlt). Laengsverhaeltnis-Filter entfernt Glanzstreifen.

Bedienung (interaktiv):
  python easycheck_kornzaehler.py BILD.png
    Regler anpassen -> Kornzahl live.
    's' = Kontrollbild + Einstellungen speichern und Zahl ausgeben
    'm' = Feld manuell ueber 4 Eckklicks festlegen (4 violette Eckquadrate)
    'q'/ESC = beenden
  WICHTIG fuer Vergleichbarkeit: Mindestgroesse EINMAL festlegen und denselben
  Wert fuer ALLE Matten verwenden (wird beim Speichern protokolliert).

Headless:
  python easycheck_kornzaehler.py BILD.png --headless --min-mm 2.0

Batch (alle Bilder eines Ordners, Einstellungen aus easycheck_settings.json):
  python easycheck_kornzaehler.py --batch ORDNER [--out-dir AUSGABE] [--csv ERGEBNIS.csv]

Masterarbeit Koeck, Abschnitt 3 (Auswertungsmatten): computergestuetzte Vorzaehlung der
EasyCheck-Matten; das Ergebnis wurde anschliessend manuell am Kontrollbild geprueft und korrigiert.

Abhaengigkeiten: opencv-python, numpy
"""
import argparse, sys, json, csv
from pathlib import Path
import numpy as np
import cv2

# --- Geometrie / feste Zwischenaufloesung -----------------------------------
FIELD_LONG_MM, FIELD_SHORT_MM = 540.0, 340.0      # 54 x 34 cm Messfeld
PXMM = 3.0                                         # px pro mm im Zwischenbild
RECT_W, RECT_H = int(FIELD_LONG_MM*PXMM), int(FIELD_SHORT_MM*PXMM)

PURPLE_LO, PURPLE_HI = (110, 40, 30), (170, 255, 255)


# --- Mattenerkennung + Entzerrung -------------------------------------------
def _order(p):
    p = p[np.argsort(p[:, 1])]
    t = p[:2][np.argsort(p[:2, 0])]
    b = p[2:][np.argsort(p[2:, 0])]
    return np.array([t[0], t[1], b[1], b[0]], np.float32)   # tl,tr,br,bl


def detect_mat_corners(img):
    h, w = img.shape[:2]; s = 1200.0/w
    sm = cv2.resize(img, (int(w*s), int(h*s)))
    hsv = cv2.cvtColor(sm, cv2.COLOR_BGR2HSV)
    m = cv2.inRange(hsv, PURPLE_LO, PURPLE_HI)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((15, 15), np.uint8))
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    c = max(cnts, key=cv2.contourArea)
    if cv2.contourArea(c)/(sm.shape[0]*sm.shape[1]) < 0.15:
        return None
    return _order(cv2.boxPoints(cv2.minAreaRect(c))/s)


def warp(img, src, W, H):
    dst = np.array([[0, 0], [W, 0], [W, H], [0, H]], np.float32)
    M = cv2.getPerspectiveTransform(src.astype(np.float32), dst)
    return cv2.warpPerspective(img, M, (W, H))


# --- Messfeld-Erkennung (genoppt UND violett) -------------------------------
def detect_field(rect):
    """Liefert (x0, y0, x1, y1) des 54x34-Feldes INKL. der 4 violetten Eckquadrate.

    Schritt 1: genoppter Kern (hohe Textur UND violett) -> Texturkern-Box.
    Schritt 2: die 4 glatten violetten Eckquadrate (markieren die 54x34-Ecken)
    detektieren und die Box bis zu ihnen erweitern. Fehlt ein Quadrat, bleibt der
    Texturkern als Untergrenze -> bricht nicht.
    """
    hsv = cv2.cvtColor(rect, cv2.COLOR_BGR2HSV)
    mat = cv2.inRange(hsv, PURPLE_LO, PURPLE_HI)
    g = cv2.cvtColor(rect, cv2.COLOR_BGR2GRAY).astype(np.float32)
    k = 7
    mn = cv2.boxFilter(g, -1, (k, k)); sq = cv2.boxFilter(g*g, -1, (k, k))
    std = np.sqrt(np.maximum(sq - mn*mn, 0))
    vals = np.clip(std[mat > 0], 0, 255).astype(np.uint8)
    thr, _ = cv2.threshold(vals, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # 1) Texturkern
    fld = ((std > thr) & (mat > 0)).astype(np.uint8)
    fld = cv2.morphologyEx(fld, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    cc, rr = fld.mean(0), fld.mean(1)
    bx = np.where(cc > cc.max()*0.5)[0]; by = np.where(rr > rr.max()*0.5)[0]
    if len(bx) < 10 or len(by) < 10:
        return None
    cx0, cx1, cy0, cy1 = int(bx.min()), int(bx.max()), int(by.min()), int(by.max())

    # 2) glatte violette Eckquadrate -> Box erweitern
    smooth = ((std < thr*0.5) & (mat > 0)).astype(np.uint8)
    smooth = cv2.morphologyEx(smooth, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
    n, _, st, ce = cv2.connectedComponentsWithStats(smooth, 8)
    ext = [cx0, cy0, cx1, cy1]
    for (px, py) in ((cx0, cy0), (cx1, cy0), (cx0, cy1), (cx1, cy1)):
        best, bd = None, 1e9
        for i in range(1, n):
            x, y, w, h, a = st[i]
            if not (40 <= w <= 160 and 60 <= h <= 180 and 3000 <= a <= 20000):
                continue
            d = np.hypot(ce[i][0]-px, ce[i][1]-py)
            if d < 170 and d < bd:
                bd, best = d, i
        if best is not None:
            x, y, w, h, _ = st[best]
            ext[0] = min(ext[0], x); ext[1] = min(ext[1], y)
            ext[2] = max(ext[2], x+w); ext[3] = max(ext[3], y+h)
    x0, y0, x1, y1 = ext

    ratio = (x1-x0)/max(1, (y1-y0)); cover = (x1-x0)*(y1-y0)/(rect.shape[0]*rect.shape[1])
    if not (1.1 < ratio < 2.4 and cover > 0.25):
        return None
    return x0, y0, x1, y1


def build_field(img, manual=False, allow_click=True):
    """Gibt (field_img, mmx, mmy) zurueck. field_img ist exakt das 54x34-Feld."""
    corners = None if manual else detect_mat_corners(img)
    if corners is not None:
        rect = warp(img, corners, RECT_W, RECT_H)
        box = detect_field(rect)
        if box is not None:
            x0, y0, x1, y1 = box
            field = rect[y0:y1, x0:x1]
            return field, FIELD_LONG_MM/(x1-x0), FIELD_SHORT_MM/(y1-y0)
        print("Feld-Automatik unsicher -> bitte die 4 violetten Eckquadrate klicken.")
    if not allow_click:
        raise RuntimeError("Matte/Messfeld konnte automatisch nicht sicher erkannt werden.")
    # manueller Fallback: direkt die 4 Feldecken klicken
    pts = click_corners(img)
    if pts is None:
        sys.exit("Keine Ecken gewaehlt.")
    field = warp(img, _order(pts), RECT_W, RECT_H)
    return field, FIELD_LONG_MM/RECT_W, FIELD_SHORT_MM/RECT_H


def click_corners(img):
    h, w = img.shape[:2]; s = min(1.0, 1400.0/w)
    view = cv2.resize(img, (int(w*s), int(h*s))); pts = []
    title = "4 Feldecken klicken (Eckquadrate): oben-li, oben-re, unten-re, unten-li | ENTER"

    def cb(ev, x, y, fl, _):
        if ev == cv2.EVENT_LBUTTONDOWN and len(pts) < 4:
            pts.append((x/s, y/s)); cv2.circle(view, (x, y), 6, (0, 255, 0), -1)
            cv2.imshow(title, view)
    cv2.namedWindow(title); cv2.setMouseCallback(title, cb); cv2.imshow(title, view)
    while True:
        kk = cv2.waitKey(20) & 0xFF
        if kk in (13, 10) and len(pts) == 4: break
        if kk in (27, ord("q")): cv2.destroyWindow(title); return None
    cv2.destroyWindow(title)
    return np.array(pts, np.float32)


# --- Kornzaehlung ------------------------------------------------------------
def count(field, mmx, mmy, p):
    """Weisse Koerner sind NEUTRAL: R ~ G ~ B. Lila Matte UND Glanzlichter haben
    immer ein Gruen-Defizit (Gruen deutlich unter Rot/Blau). Daher:
        gdef = (R+B)/2 - G   -> Korn ~0, Lila/Glanz hoch.
    Das erkennt Koerner unabhaengig von der Helligkeit, also auch im Noppenschatten.
    Eine Helligkeitsuntergrenze haelt tiefschwarzes Rauschen heraus.
    """
    H, W = field.shape[:2]
    F = field.astype(np.int16)
    B, G, R = F[:, :, 0], F[:, :, 1], F[:, :, 2]
    gdef = (R + B) / 2.0 - G
    bright = (R + G + B) / 3.0
    t = p["trim"] / 100.0
    roi = np.zeros((H, W), np.uint8)
    roi[int(t*H):int((1-t)*H), int(t*W):int((1-t)*W)] = 1
    wm = (((gdef < p["gdef_max"]) & (bright > p["bright_min"])).astype(np.uint8)) * roi
    kk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    wm = cv2.morphologyEx(wm, cv2.MORPH_OPEN, kk)
    wm = cv2.morphologyEx(wm, cv2.MORPH_CLOSE, kk)
    n, _, st, _ = cv2.connectedComponentsWithStats(wm, 8)
    boxes = []
    for i in range(1, n):
        x, y, w, h, a = st[i]
        d = 2*np.sqrt(a*mmx*mmy/np.pi)               # Aequiv.-Ø, achsenkorrigiert
        asp = max(w, h)/max(1, min(w, h))
        if d >= p["min_mm"] and asp <= 3.5:          # asp: lockere Sicherung
            boxes.append((x, y, w, h, d))
    return boxes


def annotate(field, boxes, p):
    vis = field.copy()
    H, W = field.shape[:2]

    for (x, y, w, h, _d) in boxes:
        cv2.rectangle(vis, (x-4, y-4), (x+w+4, y+h+4), (0, 255, 0), 2)

    header = np.full((70, W, 3), (40, 40, 40), dtype=np.uint8)

    cv2.putText(header, f"Koerner: {len(boxes)}", (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 255, 255), 2)
    cv2.putText(header, f"min D={p['min_mm']:.1f}mm  gdef<{p['gdef_max']}  hell>{p['bright_min']}"
                f"  Trim={p['trim']}%", (15, 55),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (220, 220, 220), 1)

    return np.vstack([header, vis])


def save_settings(settings_path, p):
    settings_path = Path(settings_path)
    settings_path.write_text(json.dumps(p, indent=2), encoding="utf-8")


def load_settings(settings_path):
    with open(settings_path, "r", encoding="utf-8") as f:
        p = json.load(f)
    return dict(min_mm=float(p["min_mm"]),
                gdef_max=int(p["gdef_max"]),
                bright_min=int(p["bright_min"]),
                trim=int(p["trim"]))


def image_files(folder):
    exts = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}
    return sorted([p for p in Path(folder).iterdir() if p.suffix.lower() in exts])


def process_image(path, p, out_dir=None, manual=False, allow_click=False):
    path = Path(path)
    img = cv2.imread(str(path))
    if img is None:
        raise RuntimeError(f"Bild nicht lesbar: {path}")
    field, mmx, mmy = build_field(img, manual=manual, allow_click=allow_click)
    boxes = count(field, mmx, mmy, p)
    target_dir = Path(out_dir) if out_dir else path.parent
    target_dir.mkdir(parents=True, exist_ok=True)
    out_img = target_dir / f"{path.stem}_kontrolle.png"
    cv2.imwrite(str(out_img), annotate(field, boxes, p))
    return {
        "datei": str(path),
        "koerner": len(boxes),
        "min_mm": p["min_mm"],
        "gdef_max": p["gdef_max"],
        "bright_min": p["bright_min"],
        "trim": p["trim"],
        "kontrollbild": str(out_img),
        "status": "ok",
        "fehler": ""
    }


def batch_process(folder, p, out_dir=None, csv_path=None):
    files = image_files(folder)
    if not files:
        raise RuntimeError(f"Keine Bilddateien im Ordner gefunden: {folder}")
    if out_dir is None:
        out_dir = Path(folder) / "easycheck_batch_ergebnisse"
    rows = []
    for f in files:
        try:
            row = process_image(f, p, out_dir=out_dir, allow_click=False)
            print(f"OK    {f.name}: {row['koerner']} Koerner")
        except Exception as e:
            row = {"datei": str(f), "koerner": "", "min_mm": p["min_mm"],
                   "gdef_max": p["gdef_max"], "bright_min": p["bright_min"],
                   "trim": p["trim"], "kontrollbild": "", "status": "fehler", "fehler": str(e)}
            print(f"FEHLER {f.name}: {e}")
        rows.append(row)
    if csv_path is None:
        csv_path = Path(out_dir) / "easycheck_ergebnisse.csv"
    else:
        csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["datei", "koerner", "min_mm", "gdef_max", "bright_min", "trim", "kontrollbild", "status", "fehler"], delimiter=";")
        w.writeheader(); w.writerows(rows)
    print(f"\nCSV gespeichert: {csv_path}")
    print(f"Kontrollbilder: {out_dir}")


# --- interaktiv --------------------------------------------------------------
def interactive(field, mmx, mmy, path, settings_path="easycheck_settings.json"):
    win = "EasyCheck Kornzaehler (Messfeld 54x34)"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, min(1500, field.shape[1]), min(1000, field.shape[0]+64))
    cv2.createTrackbar("min D x10 [mm]", win, 20, 80, lambda v: None)
    cv2.createTrackbar("Gruen-Defizit max", win, 18, 60, lambda v: None)
    cv2.createTrackbar("Helligkeit min", win, 70, 200, lambda v: None)
    cv2.createTrackbar("Feld-Trim [%]", win, 4, 10, lambda v: None)
    print("Regler anpassen | 's'=speichern | 'q'=Ende")
    while True:
        p = dict(min_mm=max(1, cv2.getTrackbarPos("min D x10 [mm]", win))/10.0,
                 gdef_max=cv2.getTrackbarPos("Gruen-Defizit max", win),
                 bright_min=cv2.getTrackbarPos("Helligkeit min", win),
                 trim=cv2.getTrackbarPos("Feld-Trim [%]", win))
        b = count(field, mmx, mmy, p)
        cv2.imshow(win, annotate(field, b, p))
        k = cv2.waitKey(60) & 0xFF
        if k in (27, ord("q")): break
        if k == ord("s"):
            out = path.rsplit(".", 1)[0]+"_kontrolle.png"
            cv2.imwrite(out, annotate(field, b, p))
            save_settings(settings_path, p)
            print(f"\n--- Ergebnis ---\n  Datei      : {path}"
                  f"\n  Koernerzahl: {len(b)}"
                  f"\n  Mindest-O  : {p['min_mm']:.1f} mm  (fuer ALLE Matten gleich verwenden!)"
                  f"\n  Filter     : gdef<{p['gdef_max']}  hell>{p['bright_min']}  Trim {p['trim']}%"
                  f"\n  Kontrollbild: {out}"
                  f"\n  Einstellungen: {settings_path}\n")
    cv2.destroyAllWindows()


def main():
    ap = argparse.ArgumentParser(description="EasyCheck-Kornzaehler (Messfeld 54x34 cm)")
    ap.add_argument("image", nargs="?", help="Einzelbild fuer interaktive Kalibrierung oder Headless-Auswertung")
    ap.add_argument("--manual", action="store_true", help="Feldecken manuell klicken")
    ap.add_argument("--headless", action="store_true", help="Einzelbild ohne GUI auswerten")
    ap.add_argument("--batch", help="Ordner mit Bildern im Batch auswerten")
    ap.add_argument("--settings", default="easycheck_settings.json", help="JSON-Datei mit gespeicherten Filtereinstellungen")
    ap.add_argument("--save-settings", default="easycheck_settings.json", help="Ziel-Datei fuer interaktiv gespeicherte Einstellungen")
    ap.add_argument("--out-dir", help="Ausgabeordner fuer Kontrollbilder")
    ap.add_argument("--csv", help="Pfad fuer Ergebnis-CSV")
    ap.add_argument("--min-mm", type=float, default=2.0)
    ap.add_argument("--gdef-max", type=int, default=18)
    ap.add_argument("--bright-min", type=int, default=70)
    ap.add_argument("--trim", type=int, default=4)
    a = ap.parse_args()

    # Batch: vorzugsweise gespeicherte Kalibrierung verwenden
    if a.batch:
        if Path(a.settings).exists():
            p = load_settings(a.settings)
            print(f"Einstellungen geladen: {a.settings}")
        else:
            p = dict(min_mm=a.min_mm, gdef_max=a.gdef_max, bright_min=a.bright_min, trim=a.trim)
            print("Keine Settings-Datei gefunden -> verwende Kommandozeilenwerte.")
        batch_process(a.batch, p, out_dir=a.out_dir, csv_path=a.csv)
        return

    if not a.image:
        ap.error("Bitte ein Bild angeben oder --batch ORDNER verwenden.")

    img = cv2.imread(a.image)
    if img is None:
        sys.exit(f"Bild nicht lesbar: {a.image}")
    field, mmx, mmy = build_field(img, manual=a.manual, allow_click=not a.headless)

    if a.headless:
        if Path(a.settings).exists():
            p = load_settings(a.settings)
        else:
            p = dict(min_mm=a.min_mm, gdef_max=a.gdef_max, bright_min=a.bright_min, trim=a.trim)
        row = process_image(a.image, p, out_dir=a.out_dir, manual=a.manual, allow_click=False)
        print(f"{a.image}: {row['koerner']} Koerner -> {row['kontrollbild']}")
    else:
        interactive(field, mmx, mmy, a.image, settings_path=a.save_settings)


if __name__ == "__main__":
    main()
