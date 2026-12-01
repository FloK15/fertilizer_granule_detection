# 17_Abb_Einflussfaktoren.py
# Masterarbeit Koeck: Abb. 68
# Original: 0_RScripts/18_Abb_D6_Einflussfaktoren.py
# Pfade relativ zum Repository; Rohdaten (Orthofotos, Punkte) ueber Umgebungsvariable MA_DATA oder data/raw/

import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from lib_beispielbilder import *
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from matplotlib.lines import Line2D
# Reihenfolge nach Schwierigkeit (Tabelle 3); V1: CVNC.shp = farbkalibriert (Dateien vertauscht)
CASES = [(2, "B0", "CVCC", "Versuch 2\nfeinkrümeliges Saatbett"),
         (3, "B0", "CVCC", "Versuch 3\nfeinkrümeliges Saatbett"),
         (5, "B0", "CVCC", "Versuch 5\nscholliger Boden"),
         (1, "A0", "CVNC", "Versuch 1\norganische Auflage"),
         (4, "B0", "CVCC", "Versuch 4\ngrauer Dünger, feuchter Boden")]
WIN = 0.10
GREEN, RED, YEL = "#2ca02c", "#d62728", "#ffbf00"
fig, axs = plt.subplots(2, 5, figsize=(13.2, 6.4))
for c, (v, nm, cvf, title) in enumerate(CASES):
    img, g = image(v, "CC", nm); h, w = img.shape[:2]
    ext = (g[2], g[3] + g[1]*h, g[2] + g[0]*w, g[3])
    G, _ = shp_points(f"{D}/Versuch{v}/Punkte/GroundTruth"); G = G[inside(G, ext)]
    C, _ = shp_points(f"{D}/Versuch{v}/Punkte/{cvf}"); C = C[inside(C, ext)]
    B = np.array([b[:4] for b in gpkg_boxes(f"{D}/Versuch{v}/Punkte/ODCC.gpkg")]); BC = np.c_[(B[:, 0]+B[:, 2])/2, (B[:, 1]+B[:, 3])/2]
    B = B[inside(BC, ext)]; BC = BC[inside(BC, ext)]
    best = None
    for wx in np.arange(ext[0]+0.03, ext[2]-WIN-0.03, 0.01):
        for wy in np.arange(ext[1]+0.03, ext[3]-WIN-0.03, 0.01):
            e = (wx, wy, wx+WIN, wy+WIN); s = inside(G, e).sum()
            c0, c1 = int((e[0]-g[2])/g[0]), int((e[2]-g[2])/g[0]); r0, r1 = int((e[3]-g[3])/g[1]), int((e[1]-g[3])/g[1])
            if (img[r0:r1:4, c0:c1:4].max(axis=2) == 0).mean() > 0.002: continue   # keine Bildraender
            if best is None or s > best[0]: best = (s, e)
    e = best[1]; m = inside(G, e)
    c0, c1 = int((e[0]-g[2])/g[0]), int((e[2]-g[2])/g[0]); r0, r1 = int((e[3]-g[3])/g[1]), int((e[1]-g[3])/g[1])
    sub = img[r0:r1, c0:c1]; del img
    tx = lambda x: (x - e[0])*1000; ty = lambda y: (e[3] - y)*1000
    for r, kind in enumerate(["cv", "od"]):
        ax = axs[r, c]; ax.imshow(sub, extent=[0, WIN*1000, WIN*1000, 0])
        if kind == "cv": tp, used = match_cv(G, C); P = C
        else: tp, used = match_od(G, B); P = BC
        mm = inside(P, e)
        for p, t in zip(P[mm], tp[mm]): ax.add_patch(Circle((tx(p[0]), ty(p[1])), 2.6, fill=False, ec=GREEN if t else RED, lw=1.2))
        for p in G[m & ~used]: ax.add_patch(Circle((tx(p[0]), ty(p[1])), 2.6, fill=False, ec=YEL, lw=1.3))
        ax.set_title(f"{(m & used).sum()} TP · {(~tp[mm]).sum()} FP · {(m & ~used).sum()} FN", fontsize=8.5)
        ax.set_xticks([]); ax.set_yticks([])
        if r == 0: ax.annotate(title, (0.5, 1.12), xycoords="axes fraction", ha="center", va="bottom", fontsize=9.5, fontweight="bold")
    print(v, nm, "GT", m.sum())
axs[0, 0].set_ylabel("CV-Pipeline", fontsize=10); axs[1, 0].set_ylabel("OD-Modell", fontsize=10)
leg = [Line2D([], [], marker="o", ls="", mfc="none", mec=GREEN, mew=1.5, ms=9, label="richtig erkannt (TP)"),
       Line2D([], [], marker="o", ls="", mfc="none", mec=RED, mew=1.5, ms=9, label="Fehldetektion (FP)"),
       Line2D([], [], marker="o", ls="", mfc="none", mec=YEL, mew=1.5, ms=9, label="übersehenes Korn (FN)")]
fig.legend(handles=leg, loc="lower center", ncol=3, frameon=False, fontsize=9, bbox_to_anchor=(0.5, 0.0))
plt.subplots_adjust(wspace=0.04, hspace=0.2, bottom=0.08, top=0.86, left=0.03, right=0.99)
out = str(OUT / "Abb_D6_Einflussfaktoren.png")
fig.savefig(out, dpi=220, facecolor="white")
