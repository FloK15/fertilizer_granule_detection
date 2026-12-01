# 18_Abb_FP_Beispiele.py
# Masterarbeit Koeck: Abb. 63 - zufaellig ausgewaehlte, als False Positive (FP) gewertete OD-Detektionen
# (Versuch 5, 1 und 4; farbkalibrierte 1-m-Aufnahmen; rote Box = Detektion, Zahl = Konfidenz)
# Pfade relativ zum Repository; Rohdaten (Orthofotos, Punkte) ueber Umgebungsvariable MA_DATA oder data/raw/
# Hinweis: Die Abbildung in der Arbeit wurde vor diesem Skript ad hoc erstellt; die Auswahl hier ist ueber
# SEED reproduzierbar, zeigt aber nicht exakt dieselben Beispiele.

import os, sys, glob; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from lib_beispielbilder import *
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

VERSUCHE = [5, 1, 4]      # Zeilen der Abbildung
N_PRO_VERSUCH = 8         # Spalten
WIN = 0.024               # Ausschnittgroesse in m (24 mm)
SEED = 42

rng = np.random.default_rng(SEED)
fig, axs = plt.subplots(len(VERSUCHE), N_PRO_VERSUCH, figsize=(17.6, 2.35 * len(VERSUCHE)))

for r, v in enumerate(VERSUCHE):
    G, _ = shp_points(f"{D}/Versuch{v}/Punkte/GroundTruth")
    boxes = gpkg_boxes(f"{D}/Versuch{v}/Punkte/ODCC.gpkg")          # OD-Detektionen auf den virtuellen Schalen
    B = np.array([b[:4] for b in boxes]); conf = np.array([b[5] if b[5] is not None else np.nan for b in boxes])
    tp, _ = match_od(G, B)                                            # gleiche Zuordnung wie in der Validierung
    fp = np.where(~tp)[0]
    print(f"Versuch {v}: {len(B)} Boxen, {len(fp)} FP")
    files = sorted(f for f in glob.glob(f"{D}/Versuch{v}/CC/*") if f.endswith((".tif", ".jpg")))
    ext = {}
    for f in files:                                                   # Bildausdehnung aus der Georeferenz
        px, py, x0, y0 = georef(f); w, h = Image.open(f).size
        ext[f] = (x0, y0 + py * h, x0 + px * w, y0)
    picks, cache = [], {}
    for i in rng.permutation(fp):
        if len(picks) == N_PRO_VERSUCH: break
        c = np.array([[(B[i, 0] + B[i, 2]) / 2, (B[i, 1] + B[i, 3]) / 2]])
        f = next((f for f in files if inside(c, ext[f])[0]), None)
        if f is None: continue
        picks.append((i, f))
    for c_, (i, f) in enumerate(picks):
        if f not in cache: cache[f] = np.asarray(Image.open(f).convert("RGB"))
        img = cache[f]; px, py, x0, y0 = georef(f)
        cx, cy = (B[i, 0] + B[i, 2]) / 2, (B[i, 1] + B[i, 3]) / 2
        e = (cx - WIN / 2, cy - WIN / 2, cx + WIN / 2, cy + WIN / 2)
        col0, col1 = int((e[0] - x0) / px), int((e[2] - x0) / px); row0, row1 = int((e[3] - y0) / py), int((e[1] - y0) / py)
        crop = np.zeros((row1 - row0, col1 - col0, 3), np.uint8)    # ausserhalb des Bildes schwarz
        rs, cs = max(row0, 0), max(col0, 0); re, ce = min(row1, img.shape[0]), min(col1, img.shape[1])
        crop[rs - row0:re - row0, cs - col0:ce - col0] = img[rs:re, cs:ce]
        ax = axs[r, c_]
        ax.imshow(crop, extent=[0, WIN * 1000, WIN * 1000, 0], interpolation="nearest")
        ax.add_patch(Rectangle(((B[i, 0] - e[0]) * 1000, (e[3] - B[i, 3]) * 1000),
                               (B[i, 2] - B[i, 0]) * 1000, (B[i, 3] - B[i, 1]) * 1000, fill=False, ec="red", lw=1.2))
        ax.set_title(f"V{v} conf {conf[i]:.2f}", fontsize=9)
    for ax in axs[r]: ax.axis("off")

plt.subplots_adjust(wspace=0.08, hspace=0.18, left=0.01, right=0.99, top=0.95, bottom=0.01)
fig.savefig(str(OUT / "Abb_FP_Beispiele.png"), dpi=100, facecolor="white")
print("gespeichert:", OUT / "Abb_FP_Beispiele.png")
