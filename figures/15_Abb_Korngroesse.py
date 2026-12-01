# 15_Abb_Korngroesse.py
# Masterarbeit Koeck: Abb. 66
# Original: 0_RScripts/18_Abb_D4_Korngroesse.py
# Pfade relativ zum Repository; Rohdaten (Orthofotos, Punkte) ueber Umgebungsvariable MA_DATA oder data/raw/

import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from lib_beispielbilder import *
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle
from matplotlib.lines import Line2D
VERS = [(2, "Versuch 2"), (3, "Versuch 3")]; N = 6; HALF = 0.006   # Ausschnitt 12 x 12 mm
CVC, ODC = "#ff00ff", "#00e5ff"
rng = np.random.default_rng(3)
fig, axs = plt.subplots(len(VERS), N, figsize=(12.4, 4.9))
for r, (v, lab) in enumerate(VERS):
    G, _ = shp_points(f"{D}/Versuch{v}/Punkte/GroundTruth")
    C, CR = shp_points(f"{D}/Versuch{v}/Punkte/CVCC"); dcv = 2*np.sqrt(np.array([float(x["area_m2"]) for x in CR])/np.pi)
    B = np.array([b[:4] for b in gpkg_boxes(f"{D}/Versuch{v}/Punkte/ODCC.gpkg")])
    tc, uc = match_cv(G, C); to, uo = match_od(G, B)
    # GT-Punkte, die von beiden Verfahren getroffen wurden
    gi = np.where(uc & uo)[0]; rng.shuffle(gi)
    files = sorted(glob.glob(f"{D}/Versuch{v}/CC/*.tif")) + sorted(glob.glob(f"{D}/Versuch{v}/CC/*.jpg"))
    ext = {}
    for f in files:
        g = georef(f); w, h = Image.open(f).size; ext[f] = (g[2], g[3] + g[1]*h, g[2] + g[0]*w, g[3])
    picked = []
    for j in gi:
        p = G[j]; f = next((f for f, e in ext.items() if e[0]+HALF < p[0] < e[2]-HALF and e[1]+HALF < p[1] < e[3]-HALF), None)
        if f is None: continue
        ci = np.argmin(np.hypot(*(C - p).T)); bi = np.where((B[:, 0] <= p[0]) & (B[:, 2] >= p[0]) & (B[:, 1] <= p[1]) & (B[:, 3] >= p[1]))[0]
        if len(bi) == 0: continue
        picked.append((p, f, ci, bi[0]))
        if len(picked) == N: break
    for c, (p, f, ci, bi) in enumerate(picked):
        img = np.asarray(Image.open(f).convert("RGB")); g = georef(f)
        e = (p[0]-HALF, p[1]-HALF, p[0]+HALF, p[1]+HALF)
        c0, c1 = int((e[0]-g[2])/g[0]), int((e[2]-g[2])/g[0]); r0, r1 = int((e[3]-g[3])/g[1]), int((e[1]-g[3])/g[1])
        ax = axs[r, c]; ax.imshow(img[r0:r1, c0:c1], extent=[0, 2*HALF*1000, 2*HALF*1000, 0], interpolation="nearest"); del img
        tx = lambda x: (x - e[0])*1000; ty = lambda y: (e[3] - y)*1000
        b = B[bi]; dod = (2*(b[2]-b[0]) + 2*(b[3]-b[1]))/4   # Umfang/4 = Durchmesser
        ax.add_patch(Circle((tx((b[0]+b[2])/2), ty((b[1]+b[3])/2)), dod*500, fill=False, ec=ODC, lw=1.4))
        ax.add_patch(Circle((tx(C[ci][0]), ty(C[ci][1])), dcv[ci]*500, fill=False, ec=CVC, lw=1.4))
        ax.set_title(f"CV {dcv[ci]*1000:.1f} mm · OD {dod*1000:.1f} mm", fontsize=8.5)
        ax.set_xticks([]); ax.set_yticks([])
        print(v, os.path.basename(f), round(dcv[ci]*1000, 2), round(dod*1000, 2))
    axs[r, 0].set_ylabel(lab, fontsize=10)
leg = [Line2D([], [], marker="o", ls="", mfc="none", mec=CVC, mew=1.6, ms=10, label="CV: flächengleicher Kreis der Kontur"),
       Line2D([], [], marker="o", ls="", mfc="none", mec=ODC, mew=1.6, ms=10, label="OD: Kreis mit Durchmesser = Boxumfang / 4")]
fig.legend(handles=leg, loc="lower center", ncol=2, frameon=False, fontsize=9, bbox_to_anchor=(0.5, 0.0))
plt.subplots_adjust(wspace=0.05, hspace=0.18, bottom=0.09, top=0.93, left=0.04, right=0.99)
out = str(OUT / "Abb_D4_Korngroesse.png")
fig.savefig(out, dpi=220, facecolor="white")
