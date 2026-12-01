# 13_Abb_Farbkalibrierung.py
# Masterarbeit Koeck: Abb. 64
# Original: 0_RScripts/18_Abb_D2_Farbkalibrierung.py
# Pfade relativ zum Repository; Rohdaten (Orthofotos, Punkte) ueber Umgebungsvariable MA_DATA oder data/raw/

import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from lib_beispielbilder import *
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle
from matplotlib.lines import Line2D
CASES = [(5, "CL2", "Versuch 5: wolkenlos, helle Körner", "fp"),
         (4, "A0",  "Versuch 4: grauer Dünger, leicht bewölkt", "gt")]
WIN = 0.15
GREEN, RED, YEL = "#2ca02c", "#d62728", "#ffbf00"
def ext_of(img, g):
    px, py, x0, y0 = g; h, w = img.shape[:2]; return (x0, y0 + py*h, x0 + px*w, y0)
def crop(img, g, e):
    px, py, x0, y0 = g
    c0, c1 = int((e[0]-x0)/px), int((e[2]-x0)/px); r0, r1 = int((e[3]-y0)/py), int((e[1]-y0)/py)
    return img[r0:r1, c0:c1]
fig, axs = plt.subplots(2, 3, figsize=(9.6, 7.0))
for r, (v, nm, title, how) in enumerate(CASES):
    icc, gcc = image(v, "CC", nm); inc, gnc = image(v, "NC", nm)
    ecc, enc = ext_of(icc, gcc), ext_of(inc, gnc)
    ext = (max(ecc[0], enc[0]), max(ecc[1], enc[1]), min(ecc[2], enc[2]), min(ecc[3], enc[3]))
    G, _ = shp_points(f"{D}/Versuch{v}/Punkte/GroundTruth"); G = G[inside(G, ext)]
    Ccc, _ = shp_points(f"{D}/Versuch{v}/Punkte/CVCC"); Ccc = Ccc[inside(Ccc, ext)]
    Cnc, _ = shp_points(f"{D}/Versuch{v}/Punkte/CVNC"); Cnc = Cnc[inside(Cnc, ext)]
    B = np.array([b[:4] for b in gpkg_boxes(f"{D}/Versuch{v}/Punkte/ODNC.gpkg")])
    cen = np.c_[(B[:, 0]+B[:, 2])/2, (B[:, 1]+B[:, 3])/2]; B = B[inside(cen, ext)]
    t1, u1 = match_cv(G, Ccc); t2, u2 = match_cv(G, Cnc); t3, u3 = match_od(G, B)
    best = None
    for wx in np.arange(ext[0]+0.01, ext[2]-WIN-0.01, 0.01):
        for wy in np.arange(ext[1]+0.01, ext[3]-WIN-0.01, 0.01):
            e = (wx, wy, wx+WIN, wy+WIN)
            s = (inside(Cnc, e) & ~t2).sum() + 2*inside(G, e).sum() if how == "fp" else inside(G, e).sum()
            if best is None or s > best[0]: best = (s, e)
    e = best[1]; m = inside(G, e)
    tox = lambda x: (x - e[0])*1000; toy = lambda y: (e[3] - y)*1000
    panels = [(icc, gcc, "CV, farbkalibriert", Ccc, t1, u1, "cv"),
              (inc, gnc, "CV, ohne Farbkalibrierung", Cnc, t2, u2, "cv"),
              (inc, gnc, "OD, ohne Farbkalibrierung", B, t3, u3, "od")]
    for c, (img, g, lab, Dt, tp, used, kind) in enumerate(panels):
        ax = axs[r, c]; ax.imshow(crop(img, g, e), extent=[0, WIN*1000, WIN*1000, 0])
        if kind == "cv":
            mm = inside(Dt, e)
            for p, t in zip(Dt[mm], tp[mm]):
                ax.add_patch(Circle((tox(p[0]), toy(p[1])), 3.2, fill=False, ec=GREEN if t else RED, lw=1.2))
        else:
            cb = np.c_[(Dt[:, 0]+Dt[:, 2])/2, (Dt[:, 1]+Dt[:, 3])/2]; mm = inside(cb, e)
            for b, t in zip(Dt[mm], tp[mm]):
                ax.add_patch(Circle((tox((b[0]+b[2])/2), toy((b[1]+b[3])/2)), 3.2, fill=False, ec=GREEN if t else RED, lw=1.2))
        for p in G[m & ~used]:
            ax.add_patch(Circle((tox(p[0]), toy(p[1])), 3.2, fill=False, ec=YEL, lw=1.3))
        ax.set_title(f"{(m & used).sum()} TP · {(~tp[mm]).sum()} FP · {(m & ~used).sum()} FN", fontsize=8.5)
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values(): sp.set_color("0.3"); sp.set_linewidth(0.6)
        if r == 0: ax.annotate(lab, (0.5, 1.13), xycoords="axes fraction", ha="center", fontsize=10, fontweight="bold")
    axs[r, 0].set_ylabel(f"{title}\n({m.sum()} Körner im Ausschnitt)", fontsize=9)
    print(v, nm, [round(x, 3) for x in e], "GT", m.sum())
leg = [Line2D([], [], marker="o", ls="", mfc="none", mec=GREEN, mew=1.5, ms=9, label="richtig erkannt (TP)"),
       Line2D([], [], marker="o", ls="", mfc="none", mec=RED, mew=1.5, ms=9, label="Fehldetektion (FP)"),
       Line2D([], [], marker="o", ls="", mfc="none", mec=YEL, mew=1.5, ms=9, label="übersehenes Korn (FN)")]
fig.legend(handles=leg, loc="lower center", ncol=3, frameon=False, fontsize=9, bbox_to_anchor=(0.5, 0.0))
plt.subplots_adjust(wspace=0.04, hspace=0.22, bottom=0.07, top=0.89)
out = str(OUT / "Abb_D2_Farbkalibrierung.png")
fig.savefig(out, dpi=220, facecolor="white")
