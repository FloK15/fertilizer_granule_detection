# 16_Abb_Randbereich.py
# Masterarbeit Koeck: Abb. 67
# Original: 0_RScripts/18_Abb_D5_Randbereich.py
# Pfade relativ zum Repository; Rohdaten (Orthofotos, Punkte) ueber Umgebungsvariable MA_DATA oder data/raw/

import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from lib_beispielbilder import *
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from matplotlib.lines import Line2D
# Versuch 1: CVNC.shp enthaelt die farbkalibrierten CV-Ergebnisse (Dateien vertauscht)
V, CVF = 1, "CVNC"
CASES = [("AR8", "Wdh. 1, R8"), ("CL8", "Wdh. 3, L8")]
GREEN, RED, YEL = "#2ca02c", "#d62728", "#ffbf00"
G, _ = shp_points(f"{D}/Versuch{V}/Punkte/GroundTruth"); C, _ = shp_points(f"{D}/Versuch{V}/Punkte/{CVF}")
B = np.array([b[:4] for b in gpkg_boxes(f"{D}/Versuch{V}/Punkte/ODCC.gpkg")]); BC = np.c_[(B[:, 0]+B[:, 2])/2, (B[:, 1]+B[:, 3])/2]
fig, axs = plt.subplots(2, 2, figsize=(8.6, 8.4))
for r, (nm, lab) in enumerate(CASES):
    img, g = image(V, "CC", nm); h, w = img.shape[:2]
    e = (g[2], g[3] + g[1]*h, g[2] + g[0]*w, g[3]); W, H = (e[2]-e[0])*1000, (e[3]-e[1])*1000
    gi = G[inside(G, e)]; ci = C[inside(C, e)]; bi = B[inside(BC, e)]
    for c, (lab2, kind) in enumerate([("CV-Pipeline", "cv"), ("OD-Modell", "od")]):
        ax = axs[r, c]; ax.imshow(img, extent=[0, W, H, 0])
        tx = lambda x: (x - e[0])*1000; ty = lambda y: (e[3] - y)*1000
        if kind == "cv": tp, used = match_cv(gi, ci); P = ci
        else: tp, used = match_od(gi, bi); P = np.c_[(bi[:, 0]+bi[:, 2])/2, (bi[:, 1]+bi[:, 3])/2]
        for p, t in zip(P, tp): ax.add_patch(Circle((tx(p[0]), ty(p[1])), 6, fill=False, ec=GREEN if t else RED, lw=1.4))
        for p in gi[~used]: ax.add_patch(Circle((tx(p[0]), ty(p[1])), 6, fill=False, ec=YEL, lw=1.4))
        ax.set_title(f"{used.sum()} TP · {(~tp).sum()} FP · {(~used).sum()} FN", fontsize=9)
        ax.set_xticks([]); ax.set_yticks([])
        if r == 0: ax.annotate(lab2, (0.5, 1.09), xycoords="axes fraction", ha="center", fontsize=10, fontweight="bold")
    axs[r, 0].set_ylabel(f"{lab}\n({len(gi)} Körner in der Ground Truth)", fontsize=9)
    print(nm, len(gi), len(ci), len(bi), round(W), round(H))
    del img
leg = [Line2D([], [], marker="o", ls="", mfc="none", mec=GREEN, mew=1.5, ms=9, label="richtig erkannt (TP)"),
       Line2D([], [], marker="o", ls="", mfc="none", mec=RED, mew=1.5, ms=9, label="Fehldetektion (FP)"),
       Line2D([], [], marker="o", ls="", mfc="none", mec=YEL, mew=1.5, ms=9, label="übersehenes Korn (FN)")]
fig.legend(handles=leg, loc="lower center", ncol=3, frameon=False, fontsize=9, bbox_to_anchor=(0.5, 0.0))
plt.subplots_adjust(wspace=0.04, hspace=0.14, bottom=0.06, top=0.92, left=0.07, right=0.99)
out = str(OUT / "Abb_D5_Randbereich.png")
fig.savefig(out, dpi=220, facecolor="white")
