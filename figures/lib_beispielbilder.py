# lib_beispielbilder.py
# Hilfsfunktionen fuer die Beispielbilder (Shapefile-/GeoPackage-Lesen, Matching CV/OD)
# Original: 0_RScripts/18_lib_beispielbilder.py

import struct, sqlite3, glob, os, numpy as np
from PIL import Image
Image.MAX_IMAGE_PIXELS = None
from pathlib import Path
REPO = Path(__file__).resolve().parents[1]                     # Hauptordner des Repositorys
D = os.environ.get("MA_DATA", str(REPO / "data" / "raw"))       # Rohdaten: <D>/Versuch1 ... Versuch5
OUT = REPO / "output" / "figures"; OUT.mkdir(parents=True, exist_ok=True)

def shp_points(path):
    b = open(path + ".shp", "rb").read(); p = 100; P = []
    while p < len(b):
        rl = struct.unpack(">i", b[p+4:p+8])[0] * 2
        P.append(struct.unpack("<2d", b[p+12:p+28])); p += 8 + rl
    d = open(path + ".dbf", "rb").read(); n = struct.unpack("<I", d[4:8])[0]; hl, rl = struct.unpack("<HH", d[8:12])
    fl = []; q = 32
    while d[q] != 0x0D: fl.append((d[q:q+11].split(b"\0")[0].decode(), d[q+16])); q += 32
    R = []
    for i in range(n):
        r = d[hl+i*rl+1:hl+(i+1)*rl]; o = 0; rec = {}
        for nm, ln in fl: rec[nm] = r[o:o+ln].decode("latin1").strip(); o += ln
        R.append(rec)
    return np.array(P), R

def gpkg_boxes(path):
    c = sqlite3.connect(path)
    tab = [t for t, ty in c.execute("select table_name, geometry_type_name from gpkg_geometry_columns") if ty == "POLYGON"][0]
    cols = [x[1] for x in c.execute(f'pragma table_info("{tab}")')]
    gcol = [x for x in cols if x in ("geom", "geometry")][0]
    sel = f'select "{gcol}", ' + ("class" if "class" in cols else "NULL") + ", " + ("conf" if "conf" in cols else "NULL") + f' from "{tab}"'
    out = []
    for g, cls, conf in c.execute(sel):
        flags = g[3]; env = (flags >> 1) & 7; es = {0: 0, 1: 32, 2: 48, 3: 48, 4: 64}[env]
        wkb = g[8+es:]; bo = "<" if wkb[0] == 1 else ">"
        gt = struct.unpack(bo+"I", wkb[1:5])[0] % 1000
        if gt == 6:                       # MultiPolygon -> erstes Polygon
            wkb = wkb[9:]; bo = "<" if wkb[0] == 1 else ">"
        npt = struct.unpack(bo+"I", wkb[9:13])[0]
        xy = np.array(struct.unpack(bo+"%dd" % (2*npt), wkb[13:13+16*npt])).reshape(-1, 2)
        out.append((xy[:, 0].min(), xy[:, 1].min(), xy[:, 0].max(), xy[:, 1].max(), cls, conf))
    return out

def georef(path):
    if path.endswith(".jpg"):
        L = [float(l) for l in open(path[:-4] + ".jgw")]; return (L[0], L[3], L[4], L[5])
    t = Image.open(path).tag_v2; sc = t[33550]; tp = t[33922]; return (sc[0], -sc[1], tp[3], tp[4])

def image(v, folder, name):
    f = [x for x in glob.glob(f"{D}/Versuch{v}/{folder}/{name}.*") if x.endswith((".tif", ".jpg"))][0]
    return np.asarray(Image.open(f).convert("RGB")), georef(f)

def inside(P, ext):
    x0, y0, x1, y1 = ext
    return (P[:, 0] >= x0) & (P[:, 0] <= x1) & (P[:, 1] >= y0) & (P[:, 1] <= y1)

def match_cv(G, C, r=0.010):
    """CV: Treffer, wenn Zentroid <= 10 mm vom naechsten GT-Punkt; jeder GT-Punkt nur einmal."""
    tp = np.zeros(len(C), bool); used = np.zeros(len(G), bool)
    if len(G) == 0: return tp, used
    for i, c in enumerate(C):
        dd = np.hypot(*(G - c).T); dd[used] = 9
        j = np.argmin(dd)
        if dd[j] <= r: tp[i] = True; used[j] = True
    return tp, used

def match_od(G, B):
    """OD: Treffer, wenn Box mindestens einen GT-Punkt umschliesst (Point-in-Polygon)."""
    tp = np.zeros(len(B), bool); used = np.zeros(len(G), bool)
    for i, b in enumerate(B):
        m = (G[:, 0] >= b[0]) & (G[:, 0] <= b[2]) & (G[:, 1] >= b[1]) & (G[:, 1] <= b[3]) & ~used
        if m.any(): tp[i] = True; used[np.where(m)[0][0]] = True
    return tp, used
