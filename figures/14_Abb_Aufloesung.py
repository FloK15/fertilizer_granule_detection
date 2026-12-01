# 14_Abb_Aufloesung.py
# Masterarbeit Koeck: Abb. 65
# Original: 0_RScripts/18_Abb_D3_Aufloesung.py
# Pfade relativ zum Repository; Rohdaten (Orthofotos, Punkte) ueber Umgebungsvariable MA_DATA oder data/raw/

import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from lib_beispielbilder import *
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from matplotlib.lines import Line2D
CASES = [(3, "BL1", "Versuch 3: offener Boden"),
         (5, "BL1", "Versuch 5: scholliger Boden")]
WIN = 0.15
GREEN, RED, YEL = "#2ca02c", "#d62728", "#ffbf00"
def ext_of(img, g):
    px, py, x0, y0 = g; h, w = img.shape[:2]; return (x0, y0 + py*h, x0 + px*w, y0)
def crop(img, g, e):
    px, py, x0, y0 = g
    c0, c1 = int((e[0]-x0)/px), int((e[2]-x0)/px); r0, r1 = int((e[3]-y0)/py), int((e[1]-y0)/py)
    return img[r0:r1, c0:c1]
def boxes(p):
    B = np.array([b[:4] for b in gpkg_boxes(p)]); return B, np.c_[(B[:, 0]+B[:, 2])/2, (B[:, 1]+B[:, 3])/2]
fig, axs = plt.subplots(2, 4, figsize=(12.4, 7.0))
for r, (v, nm, title) in enumerate(CASES):
    i1, g1 = image(v, "CC", nm); i2, g2 = image(v, "2m", nm)
    e1, e2 = ext_of(i1, g1), ext_of(i2, g2)
    ext = (max(e1[0], e2[0]), max(e1[1], e2[1]), min(e1[2], e2[2]), min(e1[3], e2[3]))
    G, _ = shp_points(f"{D}/Versuch{v}/Punkte/GroundTruth"); G = G[inside(G, ext)]
    C1, _ = shp_points(f"{D}/Versuch{v}/Punkte/CVCC"); C1 = C1[inside(C1, ext)]
    C2, _ = shp_points(f"{D}/Versuch{v}/Punkte/CV2m"); C2 = C2[inside(C2, ext)]
    B1, b1 = boxes(f"{D}/Versuch{v}/Punkte/ODCC.gpkg"); B1 = B1[inside(b1, ext)]
    B2, b2 = boxes(f"{D}/Versuch{v}/Punkte/OD2m.gpkg"); B2 = B2[inside(b2, ext)]
    R = [match_cv(G, C1), match_cv(G, C2), match_od(G, B1), match_od(G, B2)]
    best = None
    for wx in np.arange(ext[0]+0.01, ext[2]-WIN-0.01, 0.01):
        for wy in np.arange(ext[1]+0.01, ext[3]-WIN-0.01, 0.01):
            e = (wx, wy, wx+WIN, wy+WIN); m = inside(G, e)
            s = m.sum() + (m & ~R[1][1]).sum() + (m & ~R[3][1]).sum()
            if best is None or s > best[0]: best = (s, e)
    e = best[1]; m = inside(G, e)
    tox = lambda x: (x - e[0])*1000; toy = lambda y: (e[3] - y)*1000
    panels = [(i1, g1, "CV, 1 m", C1, R[0], "cv"), (i2, g2, "CV, 2 m", C2, R[1], "cv"),
              (i1, g1, "OD, 1 m", B1, R[2], "od"), (i2, g2, "OD, 2 m", B2, R[3], "od")]
    for c, (img, g, lab, Dt, (tp, used), kind) in enumerate(panels):
        ax = axs[r, c]; ax.imshow(crop(img, g, e), extent=[0, WIN*1000, WIN*1000, 0], interpolation="nearest")
        P = Dt if kind == "cv" else np.c_[(Dt[:, 0]+Dt[:, 2])/2, (Dt[:, 1]+Dt[:, 3])/2]
        mm = inside(P, e)
        for p, t in zip(P[mm], tp[mm]):
            ax.add_patch(Circle((tox(p[0]), toy(p[1])), 3.2, fill=False, ec=GREEN if t else RED, lw=1.2))
        for p in G[m & ~used]:
            ax.add_patch(Circle((tox(p[0]), toy(p[1])), 3.2, fill=False, ec=YEL, lw=1.3))
        ax.set_title(f"{(m & used).sum()} TP · {(~tp[mm]).sum()} FP · {(m & ~used).sum()} FN", fontsize=8.5)
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values(): sp.set_color("0.3"); sp.set_linewidth(0.6)
        if r == 0: ax.annotate(lab, (0.5, 1.13), xycoords="axes fraction", ha="center", fontsize=10, fontweight="bold")
    axs[r, 0].set_ylabel(f"{title}\n({m.sum()} Körner im Ausschnitt)", fontsize=9)
    print(v, nm, [round(x, 3) for x in e], "GT", m.sum(), "px", g1[0], g2[0])
    del i1, i2
leg = [Line2D([], [], marker="o", ls="", mfc="none", mec=GREEN, mew=1.5, ms=9, label="richtig erkannt (TP)"),
       Line2D([], [], marker="o", ls="", mfc="none", mec=RED, mew=1.5, ms=9, label="Fehldetektion (FP)"),
       Line2D([], [], marker="o", ls="", mfc="none", mec=YEL, mew=1.5, ms=9, label="übersehenes Korn (FN)")]
fig.legend(handles=leg, loc="lower center", ncol=3, frameon=False, fontsize=9, bbox_to_anchor=(0.5, 0.0))
plt.subplots_adjust(wspace=0.04, hspace=0.22, bottom=0.07, top=0.89, left=0.06, right=0.99)
out = str(OUT / "Abb_D3_Aufloesung.png")
fig.savefig(out, dpi=220, facecolor="white")
