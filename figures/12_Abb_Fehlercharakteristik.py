# 12_Abb_Fehlercharakteristik.py
# Masterarbeit Koeck: Abb. 62
# Original: 0_RScripts/18_Abb_D1_Fehlercharakteristik.py
# Pfade relativ zum Repository; Rohdaten (Orthofotos, Punkte) ueber Umgebungsvariable MA_DATA oder data/raw/

import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from lib_beispielbilder import *
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle
from matplotlib.lines import Line2D

CASES = [  # (Versuch, Bild, CV-Layer kalibriert, Zeilentitel, Fensterkriterium)
    (2, "BR2", "CVCC", "Versuch 2: offener Boden, Harnstoff", "gt"),
    (1, "B0",  "CVNC", "Versuch 1: Mulchauflage, Mischdünger", "cvfn"),   # V1: CVNC.shp = kalibrierter Lauf (Benennung vertauscht)
    (5, "CR2", "CVCC", "Versuch 5: grobe, steinige Oberfläche", "odfp"),
]
WIN = 0.15  # Fenstergröße in m

def window(ext, G, C, ctp, B, otp, gused_cv, how):
    x0, y0, x1, y1 = ext; best = None
    for wx in np.arange(x0 + 0.01, x1 - WIN - 0.01, 0.01):
        for wy in np.arange(y0 + 0.01, y1 - WIN - 0.01, 0.01):
            e = (wx, wy, wx + WIN, wy + WIN)
            g = inside(G, e).sum()
            if how == "gt":   s = g
            elif how == "cvfn": s = (inside(G, e) & ~gused_cv).sum() + 0.3 * g
            else:             s = (inside(np.c_[(B[:, 0]+B[:, 2])/2, (B[:, 1]+B[:, 3])/2], e) & ~otp).sum() * 3 + 0.2 * g
            if best is None or s > best[0]: best = (s, e)
    return best[1]

fig, axs = plt.subplots(3, 3, figsize=(9.6, 10.2))
for r, (v, nm, cvl, title, how) in enumerate(CASES):
    img, (px, py, ix0, iy0) = image(v, "CC", nm)
    h, w = img.shape[:2]; ext = (ix0, iy0 + py * h, ix0 + px * w, iy0)
    G, Gr = shp_points(f"{D}/Versuch{v}/Punkte/GroundTruth"); G = G[inside(G, ext)]
    C, _ = shp_points(f"{D}/Versuch{v}/Punkte/{cvl}"); C = C[inside(C, ext)]
    B = np.array([b[:4] for b in gpkg_boxes(f"{D}/Versuch{v}/Punkte/ODCC.gpkg")])
    B = B[inside(np.c_[(B[:, 0]+B[:, 2])/2, (B[:, 1]+B[:, 3])/2], ext)]
    ctp, cused = match_cv(G, C); otp, oused = match_od(G, B)
    e = window(ext, G, C, ctp, B, otp, cused, how)
    c0, c1 = int((e[0]-ix0)/px), int((e[2]-ix0)/px); r0, r1 = int((e[3]-iy0)/py), int((e[1]-iy0)/py)
    crop = img[r0:r1, c0:c1]
    tox = lambda x: (x - e[0]) * 1000; toy = lambda y: (e[3] - y) * 1000   # mm im Fenster
    for c, ax in enumerate(axs[r]):
        ax.imshow(crop, extent=[0, WIN*1000, WIN*1000, 0])
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values(): sp.set_color("0.3"); sp.set_linewidth(0.6)
    m = inside(G, e)
    # Spalte 2: CV
    ax = axs[r, 1]
    for p, t in zip(C[inside(C, e)], ctp[inside(C, e)]):
        ax.add_patch(Circle((tox(p[0]), toy(p[1])), 3.2, fill=False, ec="#2ca02c" if t else "#d62728", lw=1.3))
    for p in G[m & ~cused]:
        ax.add_patch(Circle((tox(p[0]), toy(p[1])), 3.2, fill=False, ec="#ffbf00", lw=1.3))
    # Spalte 3: OD
    ax = axs[r, 2]
    cen = np.c_[(B[:, 0]+B[:, 2])/2, (B[:, 1]+B[:, 3])/2]; mb = inside(cen, e)
    for b, t in zip(B[mb], otp[mb]):
        ax.add_patch(Circle((tox((b[0]+b[2])/2), toy((b[1]+b[3])/2)), 3.2, fill=False, ec="#2ca02c" if t else "#d62728", lw=1.3))
    for p in G[m & ~oused]:
        ax.add_patch(Circle((tox(p[0]), toy(p[1])), 3.2, fill=False, ec="#ffbf00", lw=1.3))
    nG = m.sum(); nC = (m & cused).sum(); nO = (m & oused).sum()
    axs[r, 0].set_ylabel(title, fontsize=9)
    axs[r, 1].set_title(f"CV: {nC} TP · {(~ctp[inside(C, e)]).sum()} FP · {(m & ~cused).sum()} FN", fontsize=8.5)
    axs[r, 2].set_title(f"OD: {nO} TP · {(~otp[mb]).sum()} FP · {(m & ~oused).sum()} FN", fontsize=8.5)
    axs[r, 0].set_title(f"Ausschnitt {int(WIN*100)} × {int(WIN*100)} cm, {nG} Körner (GT)", fontsize=8.5)
    print(v, nm, "Fenster", [round(x, 3) for x in e], "GT", nG)
for c, t in enumerate(["Aufnahme (1 m, farbkalibriert)", "Klassische CV-Pipeline", "Object Detection (YOLOv8)"]):
    axs[0, c].annotate(t, (0.5, 1.16), xycoords="axes fraction", ha="center", fontsize=10, fontweight="bold")
leg = [Line2D([], [], marker="o", ls="", mfc="none", mec="#2ca02c", mew=1.5, ms=9, label="richtig erkannt (TP)"),
       Line2D([], [], marker="o", ls="", mfc="none", mec="#d62728", mew=1.5, ms=9, label="Fehldetektion (FP)"),
       Line2D([], [], marker="o", ls="", mfc="none", mec="#ffbf00", mew=1.5, ms=9, label="übersehenes Korn (FN)")]
fig.legend(handles=leg, loc="lower center", ncol=3, frameon=False, fontsize=9, bbox_to_anchor=(0.5, 0.01))
plt.subplots_adjust(wspace=0.04, hspace=0.22, bottom=0.06, top=0.92)
fig.savefig(str(OUT / "Abb_D1_Fehlercharakteristik.png"), dpi=220, facecolor="white")
