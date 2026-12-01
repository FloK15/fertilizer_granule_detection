# 11_Heatmap_Drohnenzone.py
# Masterarbeit Koeck: Abb. 61
# Original: 0_RScripts/17_Heatmap_Drohnenzone.py
# Pfade relativ zum Repository (data/results -> output/figures)

import json, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.signal import fftconvolve
from scipy.spatial import ConvexHull

from pathlib import Path
REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "output" / "figures"; OUT.mkdir(parents=True, exist_ok=True)

d = pd.read_csv(REPO / "data" / "results" / "Heatmap_Centroide.csv")
order = [f"Versuch{i}" for i in range(1, 6)]
label = {"Versuch1": "Versuch 1", "Versuch2": "Versuch 2", "Versuch3": "Versuch 3", "Versuch4": "Versuch 4*", "Versuch5": "Versuch 5"}
flip = {"Versuch1", "Versuch3", "Versuch4", "Versuch5"}      # 180° gedreht (Fahrtrichtung korrigiert)
R, PX = 1.5, 0.1
g = np.arange(-R, R + PX / 2, PX); xx, yy = np.meshgrid(g, g)
u = (xx**2 + yy**2) / R**2; K = np.where(u < 1, (1 - u) ** 2, 0.0); K /= K.sum() * PX * PX

def min_rect_angle(P):
    h = P[ConvexHull(P).vertices]; best = None
    for i in range(len(h)):
        e = h[(i + 1) % len(h)] - h[i]; a = np.arctan2(e[1], e[0])
        c, s = np.cos(-a), np.sin(-a); Q = h @ np.array([[c, -s], [s, c]]).T
        area = np.ptp(Q[:, 0]) * np.ptp(Q[:, 1])
        if best is None or area < best[0]: best = (area, a, np.ptp(Q[:, 0]), np.ptp(Q[:, 1]))
    a = best[1]
    if best[3] > best[2]: a += np.pi / 2
    return a

L = json.load(open(REPO / "data" / "results" / "Heatmap_Fahrspuren.json"))

def spur_x(line, m, Rm, sg, ys):
    """Querposition der gefahrenen Spur (Polylinie) im gedrehten Rahmen, gemittelt ueber die Zone."""
    Y = sg * ((np.array(line) - m) @ Rm.T); out = []
    for y0 in ys:
        for i in range(len(Y) - 1):
            a, b = Y[i], Y[i + 1]
            if (a[1] - y0) * (b[1] - y0) <= 0 and a[1] != b[1]:
                out.append(a[0] + (y0 - a[1]) / (b[1] - a[1]) * (b[0] - a[0])); break
    return np.mean(out) if out else np.nan

res = {}
for v in order:
    P = d.loc[d.versuch == v, ["x", "y"]].values
    m = P.mean(0); a = min_rect_angle(P); c, s = np.cos(-a), np.sin(-a); Rm = np.array([[c, -s], [s, c]])
    sg = -1 if v in flip else 1
    Q = sg * ((P - m) @ Rm.T)
    ylo, yhi = np.percentile(Q[:, 1], [1, 99])
    xs = [spur_x(l, m, Rm, sg, np.linspace(ylo, yhi, 5)) for l in L[v]]
    x0 = min(xs, key=lambda z: abs(z) if not np.isnan(z) else 1e9)    # gefahrene Spur = Nulllinie
    Q[:, 0] -= x0; Q[:, 1] -= (ylo + yhi) / 2
    lo, hi = np.percentile(Q, 0.2, axis=0), np.percentile(Q, 99.8, axis=0)
    half = np.array([max(abs(lo[0]), abs(hi[0])), max(abs(lo[1]), abs(hi[1]))])
    xe = np.arange(-half[0], half[0] + PX, PX); ye = np.arange(-half[1], half[1] + PX, PX)
    H, _, _ = np.histogram2d(Q[:, 0], Q[:, 1], bins=[xe, ye])
    D = fftconvolve(H, K * PX * PX, mode="same") / (PX * PX)
    res[v] = (100 * D / np.percentile(D, 99.9), xe, ye)

xmax = max(r[1][-1] for r in res.values())
heights = [r[2][-1] - r[2][0] for r in res.values()]
plt.rcParams.update({"font.size": 10, "font.family": "DejaVu Sans"})
fig, axs = plt.subplots(5, 1, figsize=(7.2, 11), sharex=True, gridspec_kw={"height_ratios": heights, "hspace": 0.12})
for ax, v in zip(axs, order):
    D, xe, ye = res[v]
    im = ax.imshow(D.T, origin="lower", extent=[xe[0], xe[-1], ye[0], ye[-1]], cmap="Greens",
                   vmin=0, vmax=100, interpolation="bilinear")
    ax.set_xlim(-xmax, xmax); ax.set_aspect("equal")
    ax.axvline(0, color="0.4", ls=":", lw=0.9)
    ax.text(-xmax + 0.8, ye[-1] - 1.0, label[v], fontsize=9, fontweight="bold", va="top",
            bbox=dict(boxstyle="square,pad=0.25", fc="0.9", ec="0.3", lw=0.6))
    ax.annotate("", xy=(xmax - 2, ye[-1] - 1.5), xytext=(xmax - 2, ye[0] + 1.5),
                arrowprops=dict(arrowstyle="-|>", color="black", lw=1.1))
    ax.set_yticks([-5, 0, 5]); ax.tick_params(labelsize=8, length=2)
    for sp in ax.spines.values(): sp.set_color("0.3"); sp.set_linewidth(0.6)
axs[-1].set_xlabel("Abstand von der Fahrgassenmitte (m)")
axs[2].set_ylabel("in Fahrtrichtung (m)")
axs[0].text(xmax - 2.6, res["Versuch1"][2][-1] - 1.5, "Fahrt-\nrichtung", fontsize=7, ha="right", va="top")
pos = axs[2].get_position(); cax = fig.add_axes([pos.x1 + 0.02, 0.35, 0.02, 0.3])
cb = fig.colorbar(im, cax=cax); cb.set_label("Relative Dichte (%)", fontsize=9); cb.ax.tick_params(labelsize=8)
fig.text(0.125, 0.06, "* Versuch 4: Randstreuen links", fontsize=8, style="italic")
fig.savefig(OUT / "Abb_Heatmap_Drohnenzone.png", dpi=250, bbox_inches="tight", facecolor="white")
