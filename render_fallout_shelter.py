#!/usr/bin/env python3
"""
Fallout shelter explainer, 720x1280, 24 fps, 45 s, captions only (no voice-over).

Cutaway diorama: suburban house on top, clay soil cross-section below.
Story (problem -> fix -> problem -> fix):
  B1  0-5   nuclear flash on the horizon, the house is not a shelter
  B2  5-10  fallout dust falls, rays pass through walls
  B3 10-15  FIX: dig a 3 m pit, cast a concrete shell, backfill
  B4 15-20  every 9 cm of packed earth halves radiation, 1 m blocks 99.9%
  B5 20-25  PROBLEM: blast wave pushes down, flat roof sags and cracks
  B6 25-30  FIX: concrete arch with rebar spreads the load
  B7 30-35  PROBLEM: sealed in, CO2 rises, air goes stale
  B8 35-40  FIX: hand-cranked blower + filter, 90 degree entrance stops rays
  B9 40-45  supplies, day counter, fallout fades 1000x, payoff

Usage:
  python render_fallout_shelter.py frame 22.5   -> outputs/frame_22.50.png
  python render_fallout_shelter.py sheet        -> outputs/contact_sheet.png
  python render_fallout_shelter.py video        -> outputs/fallout_shelter_explainer.mp4 (+ joins.png)
  python render_fallout_shelter.py all          -> sheet + video

Edit CAPTIONS for the text, KEYS for the camera, PILLS for the labels.
Everything is drawn in code; all randomness is seeded.
"""
import os
import sys
import math
import subprocess

import numpy as np
import skia
from scipy import ndimage
from PIL import Image as PILImage, ImageDraw

W, H, FPS = 720, 1280, 24
DUR = 45.0
NFR = int(round(DUR * FPS))
SEG_SECONDS = 15.0
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "outputs")
FINAL = os.path.join(OUT, "fallout_shelter_explainer.mp4")
FONT_CANDIDATES = [
    os.path.join(HERE, "fonts", "Poppins-Bold.ttf"),
    "/usr/share/fonts/truetype/google-fonts/Poppins-Bold.ttf",
]

GROUND = 470.0
LAWN_TOP = GROUND - 34.0
LAYER = (-120.0, -80.0, 860.0, 500.0)       # sky + scene layers (world rect), rendered at 2x
SOIL_RECT = (-60.0, 470.0, 860.0, 1720.0)   # soil texture 1840x2500 drawn at half scale

# ----------------------------------------------------------------------------
# Story text: (start, end, sentence). Words are timed automatically.
# ----------------------------------------------------------------------------
CAPTIONS = [
    (0.0, 5.0, "A nuclear flash on the horizon. Your house is not a shelter."),
    (5.0, 10.0, "Fallout dust rains down for days, and its rays pass straight through walls."),
    (10.0, 15.0, "Fix: go underground. Dig a pit beside the house, three metres deep."),
    (15.0, 20.0, "Every 9\u00a0cm of packed earth halves the radiation. One metre blocks 99.9%."),
    (20.0, 25.0, "Problem: the blast wave slams down and can crush a flat roof."),
    (25.0, 30.0, "Fix: a curved concrete arch with steel rebar spreads the load sideways."),
    (30.0, 35.0, "Problem: sealed inside, your breath turns the air stale within hours."),
    (35.0, 40.0, "Fix: a hand-cranked blower pulls clean air through a filter. A bent entrance stops rays."),
    (40.0, 45.0, "In two weeks, fallout fades a thousand times. Dig deep, breathe, wait."),
]

# Camera keyframes: (time, center x, center y, zoom). Wide = (360, 640, 1.0).
KEYS = [
    (0.0, 250, 470, 1.30),
    (2.4, 360, 640, 1.00),
    (5.0, 360, 640, 1.00),
    (6.6, 220, 400, 1.70),
    (8.6, 230, 410, 1.75),
    (10.0, 360, 640, 1.00),
    (10.5, 360, 640, 1.00),
    (11.8, 510, 690, 1.35),
    (14.4, 515, 700, 1.40),
    (15.3, 360, 640, 1.00),
    (16.4, 500, 580, 1.75),
    (18.8, 500, 590, 1.80),
    (20.0, 360, 640, 1.00),
    (20.7, 360, 640, 1.00),
    (21.9, 500, 660, 1.75),
    (24.4, 505, 665, 1.80),
    (25.6, 475, 700, 1.50),
    (28.6, 480, 705, 1.55),
    (30.0, 360, 640, 1.00),
    (30.5, 360, 640, 1.00),
    (31.6, 500, 790, 1.85),
    (34.4, 500, 790, 1.90),
    (35.4, 430, 620, 1.45),
    (37.4, 440, 640, 1.50),
    (38.4, 650, 780, 1.60),
    (39.6, 640, 770, 1.60),
    (41.0, 360, 640, 1.00),
    (43.0, 360, 640, 1.00),
    (45.0, 380, 690, 1.08),
]

# Label pills: (start, end, text, world x, world y, accent colour). Drawn in screen space.
PILLS = [
    (5.8, 9.8, "Fallout dust", 330, 120, (200, 200, 190)),
    (7.0, 9.8, "Walls stop almost nothing", 190, 150, (255, 90, 70)),
    (11.6, 14.8, "3 m deep", 726, 760, (255, 210, 80)),
    (13.4, 15.2, "Concrete shell", 505, 945, (180, 190, 200)),
    (15.9, 19.8, "100%", 330, 458, (255, 80, 60)),
    (16.4, 19.8, "50%", 330, 488, (255, 160, 60)),
    (17.4, 19.8, "0.1%", 330, 648, (90, 200, 255)),
    (16.8, 19.8, "Each 9 cm halves it", 690, 500, (255, 210, 80)),
    (20.4, 22.6, "Blast wave", 600, 330, (255, 255, 255)),
    (22.8, 25.3, "Flat roof cracks", 505, 725, (255, 80, 60)),
    (26.6, 29.7, "Steel rebar", 440, 800, (220, 130, 70)),
    (27.4, 29.8, "Arch spreads the load", 505, 862, (90, 220, 120)),
    (31.6, 35.4, "Stale air", 505, 712, (170, 200, 120)),
    (35.5, 37.7, "Air filter", 412, 680, (120, 200, 255)),
    (35.8, 37.7, "Hand-cranked blower", 430, 782, (120, 200, 255)),
    (38.0, 40.0, "90\u00b0 turn blocks rays", 640, 640, (90, 220, 120)),
]

# Shelter geometry (world px)
RX0, RY0, RX1, RY1 = 370.0, 665.0, 640.0, 905.0   # room interior, front cut plane
CT = 14.0                                          # concrete thickness
VPX, VPY, KB = 505.0, 745.0, 0.84                  # vanishing point + back-wall scale
CAV = (356.0, 470.0, 714.0, 919.0)                 # excavation

# ----------------------------------------------------------------------------
# Math helpers
# ----------------------------------------------------------------------------


def clamp(x, a=0.0, b=1.0):
    return a if x < a else (b if x > b else x)


def prog(t, a, b):
    if b <= a:
        return 1.0 if t >= a else 0.0
    return clamp((t - a) / (b - a))


def eio(x):
    x = clamp(x)
    return 4 * x * x * x if x < 0.5 else 1 - (-2 * x + 2) ** 3 / 2


def eout(x):
    x = clamp(x)
    return 1 - (1 - x) ** 3


def eback(x):
    x = clamp(x)
    c1 = 1.70158
    c3 = c1 + 1
    return 1 + c3 * (x - 1) ** 3 + c1 * (x - 1) ** 2


def lerp(a, b, u):
    return a + (b - a) * u


def env(t, a, b, fi=0.3, fo=0.3):
    if t <= a or t >= b:
        return 0.0
    return min(eout(prog(t, a, a + fi)), 1.0 - eio(prog(t, b - fo, b)))


def mix(c1, c2, u):
    return (c1[0] + (c2[0] - c1[0]) * u, c1[1] + (c2[1] - c1[1]) * u, c1[2] + (c2[2] - c1[2]) * u)


def lighten(c, u=0.3):
    return mix(c, (255, 255, 255), u)


def darken(c, u=0.3):
    return mix(c, (0, 0, 0), u)


# ----------------------------------------------------------------------------
# Skia helpers
# ----------------------------------------------------------------------------


def col(cc, a=1.0):
    if len(cc) == 4:
        a = a * cc[3] / 255.0
    a = clamp(a)
    r = int(clamp(cc[0], 0, 255))
    g = int(clamp(cc[1], 0, 255))
    b = int(clamp(cc[2], 0, 255))
    return (int(a * 255 + 0.5) << 24) | (r << 16) | (g << 8) | b


def _blur_style():
    try:
        return skia.BlurStyle.kNormal_BlurStyle
    except AttributeError:
        return skia.kNormal_BlurStyle


BLUR = _blur_style()


def _pick(*chains):
    for chain in chains:
        obj = skia
        ok = True
        for name in chain:
            if hasattr(obj, name):
                obj = getattr(obj, name)
            else:
                ok = False
                break
        if ok:
            return obj
    raise AttributeError("skia constant not found: %r" % (chains,))


CLIP_INTERSECT = _pick(("ClipOp", "kIntersect"), ("ClipOp", "kIntersect_ClipOp"), ("kIntersect",))
FILL_EO = _pick(("PathFillType", "kEvenOdd"), ("FillType", "kEvenOdd"), ("kEvenOdd",))
_SCREEN = _pick(("BlendMode", "kScreen"), ("kScreen",))
RGBA8888 = _pick(("ColorType", "kRGBA_8888_ColorType"), ("ColorType", "kRGBA_8888"), ("kRGBA_8888_ColorType",))


def P(c=(0, 0, 0), a=1.0, stroke=0.0, shader=None, blend=None, blur=0.0, butt=False):
    p = skia.Paint()
    p.setAntiAlias(True)
    if shader is not None:
        p.setShader(shader)
        p.setColor(col((0, 0, 0), a))
    else:
        p.setColor(col(c, a))
    if stroke:
        p.setStyle(skia.Paint.kStroke_Style)
        p.setStrokeWidth(stroke)
        p.setStrokeJoin(skia.Paint.kRound_Join)
        p.setStrokeCap(skia.Paint.kButt_Cap if butt else skia.Paint.kRound_Cap)
    if blend == "screen":
        p.setBlendMode(_SCREEN)
    if blur > 0:
        p.setMaskFilter(skia.MaskFilter.MakeBlur(BLUR, blur))
    return p


def _filter_quality():
    for name in ("kMedium_FilterQuality", "kLow_FilterQuality"):
        try:
            return getattr(skia.FilterQuality, name)
        except AttributeError:
            pass
        if hasattr(skia, name):
            return getattr(skia, name)
    return None


FQ = _filter_quality()


def imgp(a=1.0):
    p = skia.Paint()
    p.setAntiAlias(True)
    p.setColor(col((0, 0, 0), a))
    if FQ is not None:
        try:
            p.setFilterQuality(FQ)
        except Exception:
            pass
    return p


def R(l, t, r, b):
    return skia.Rect.MakeLTRB(l, t, r, b)


def LG(x0, y0, x1, y1, cols, pos):
    return skia.GradientShader.MakeLinear(
        [skia.Point(x0, y0), skia.Point(x1, y1)], [col(c) for c in cols], pos)


def RG(cx, cy, r, cols, pos):
    return skia.GradientShader.MakeRadial(skia.Point(cx, cy), max(r, 0.01), [col(c) for c in cols], pos)


def poly(pts, close=True):
    p = skia.Path()
    p.moveTo(pts[0][0], pts[0][1])
    for x, y in pts[1:]:
        p.lineTo(x, y)
    if close:
        p.close()
    return p


def clip_path(c, path):
    c.clipPath(path, CLIP_INTERSECT, True)


def wave_v(x, ya, yb, amp, wl, ph):
    p = skia.Path()
    n = max(2, int(abs(yb - ya) / 3))
    for i in range(n + 1):
        y = ya + (yb - ya) * i / n
        xx = x + amp * math.sin(2 * math.pi * y / wl - ph)
        if i == 0:
            p.moveTo(xx, y)
        else:
            p.lineTo(xx, y)
    return p


def wave_line(x0, y0, x1, y1, amp, wl, ph, u1=1.0):
    dx, dy = x1 - x0, y1 - y0
    L = math.hypot(dx, dy)
    nx, ny = -dy / L, dx / L
    p = skia.Path()
    n = max(2, int(L * u1 / 3))
    for i in range(n + 1):
        u = u1 * i / n
        o = amp * math.sin(2 * math.pi * u * L / wl - ph)
        x, y = x0 + dx * u + nx * o, y0 + dy * u + ny * o
        if i == 0:
            p.moveTo(x, y)
        else:
            p.lineTo(x, y)
    return p


def glow_stroke(c, path, colr, a, w=2.0, gw=7.0):
    if a <= 1e-3:
        return
    c.drawPath(path, P(colr, 0.45 * a, stroke=gw, blur=3, blend="screen"))
    c.drawPath(path, P(lighten(colr, 0.4), a, stroke=w))


def arrow(c, x0, y0, x1, y1, colr, a, w=10.0):
    if a <= 1e-3:
        return
    L = math.hypot(x1 - x0, y1 - y0)
    ang = math.degrees(math.atan2(y1 - y0, x1 - x0))
    c.save()
    c.translate(x0, y0)
    c.rotate(ang)
    hl = w * 1.3
    body = poly([(0, -w * 0.38), (L - hl, -w * 0.38), (L - hl, -w), (L, 0),
                 (L - hl, w), (L - hl, w * 0.38), (0, w * 0.38)])
    c.drawPath(body, P((0, 0, 0), 0.3 * a, blur=3))
    c.drawPath(body, P(colr, a))
    c.drawPath(body, P((255, 255, 255), 0.85 * a, stroke=1.5))
    c.restore()


def polylen(pts):
    acc = [0.0]
    for i in range(1, len(pts)):
        acc.append(acc[-1] + math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1]))
    return acc


def point_at(pts, u, acc=None):
    if acc is None:
        acc = polylen(pts)
    L = acc[-1] * clamp(u)
    for i in range(1, len(pts)):
        if acc[i] >= L:
            seg = acc[i] - acc[i - 1]
            v = 0.0 if seg <= 0 else (L - acc[i - 1]) / seg
            return (lerp(pts[i - 1][0], pts[i][0], v), lerp(pts[i - 1][1], pts[i][1], v))
    return pts[-1]


def resample(pts, step):
    acc = polylen(pts)
    n = max(1, int(acc[-1] / step))
    return [point_at(pts, i / n, acc) for i in range(n + 1)]


def star(c, x, y, r, a, colr=(255, 250, 220)):
    if a <= 1e-3:
        return
    q = r * 0.22
    p = poly([(x, y - r), (x + q, y - q), (x + r, y), (x + q, y + q),
              (x, y + r), (x - q, y + q), (x - r, y), (x - q, y - q)])
    c.drawCircle(x, y, r * 0.9, P(colr, 0.35 * a, blur=3, blend="screen"))
    c.drawPath(p, P(colr, a, blend="screen"))


# ----------------------------------------------------------------------------
# Fonts
# ----------------------------------------------------------------------------
TF = None
_FONTS = {}


def font(sz):
    key = round(sz, 1)
    f = _FONTS.get(key)
    if f is None:
        f = skia.Font(TF, key)
        _FONTS[key] = f
    return f


# ----------------------------------------------------------------------------
# Procedural textures (numpy, seeded)
# ----------------------------------------------------------------------------


def value_noise(rng, h, w, cell, stretch=1.0):
    gh = int(h / cell) + 3
    gw = int(w / (cell * stretch)) + 3
    g = rng.random((gh, gw)).astype(np.float32)
    z = ndimage.zoom(g, (cell, cell * stretch), order=3)
    return z[:h, :w]


def fbm(rng, h, w, cells, gain=0.55, stretch=1.0):
    out = np.zeros((h, w), np.float32)
    amp, tot = 1.0, 0.0
    for cell in cells:
        out += amp * value_noise(rng, h, w, cell, stretch)
        tot += amp
        amp *= gain
    out /= tot
    lo, hi = float(out.min()), float(out.max())
    return (out - lo) / max(hi - lo, 1e-6)


def to_skimage(arr):
    if arr.shape[2] == 3:
        arr = np.concatenate([arr, np.full(arr.shape[:2] + (1,), 255, np.uint8)], 2)
    arr = np.ascontiguousarray(arr.astype(np.uint8))
    try:
        return skia.Image.fromarray(arr, colorType=RGBA8888)
    except TypeError:
        return skia.Image.fromarray(np.ascontiguousarray(arr[..., [2, 1, 0, 3]]))


def make_soil():
    rng = np.random.default_rng(7)
    h, w = 2500, 1840
    n = fbm(rng, h, w, [256, 128, 64, 32, 16, 8, 4])
    strata = fbm(rng, h, w, [64, 32, 16], stretch=6.0)
    fine = fbm(rng, h, w, [6, 3], gain=0.7)
    height = 0.65 * fine + 0.35 * n
    yy = np.arange(h, dtype=np.float32)[:, None]
    m = np.clip(0.2 + 0.6 * n + 0.35 * (strata - 0.5), 0, 1)
    dark = np.array([150, 66, 38], np.float32)
    light = np.array([208, 112, 64], np.float32)
    rgb = dark[None, None, :] + (light - dark)[None, None, :] * m[..., None]
    rgb *= (1.0 + 0.05 * np.sin(yy / 90.0 + strata * 3.0))[..., None]
    rgb *= (1.0 - 0.22 * yy / h)[..., None]
    gy, gx = np.gradient(height)
    lit = -gx * 0.5 - gy * 0.85
    lit = lit / (float(lit.std()) * 3.0 + 1e-6)
    rgb *= (1.0 + 0.2 * np.clip(lit, -1, 1))[..., None]
    f = np.clip(1.0 - yy / 130.0, 0, 1) ** 1.3
    top = np.array([92, 60, 38], np.float32)
    rgb = rgb * (1 - f[..., None]) + top[None, None, :] * f[..., None]
    rgb *= (1.0 - 0.4 * np.exp(-yy / 30.0))[..., None]
    img = PILImage.fromarray(np.clip(rgb, 0, 255).astype(np.uint8))
    d = ImageDraw.Draw(img)
    pal = [(196, 150, 110), (170, 120, 90), (120, 96, 80), (210, 180, 140), (140, 72, 46), (160, 150, 140)]
    for _ in range(1300):
        x, y = rng.uniform(0, w), rng.uniform(40, h)
        r = rng.uniform(2, 8) * (1 + rng.random() ** 4 * 1.6)
        ry = r * rng.uniform(0.55, 0.95)
        base = pal[int(rng.integers(0, len(pal)))]
        d.ellipse([x - r + 1.5, y - ry + 2, x + r + 1.5, y + ry + 2], fill=(70, 34, 22))
        d.ellipse([x - r, y - ry, x + r, y + ry], fill=base)
        hl = tuple(min(255, int(v * 1.18)) for v in base)
        d.ellipse([x - r * 0.6, y - ry * 0.7, x, y - ry * 0.1], fill=hl)
    for _ in range(70):
        x, y = rng.uniform(0, w), rng.uniform(0, 110)
        pts = [(x, y)]
        for _ in range(int(rng.integers(12, 40))):
            x += rng.uniform(-3, 3)
            y += rng.uniform(1, 4)
            pts.append((x, y))
        d.line(pts, fill=(66, 42, 26), width=int(rng.integers(1, 3)))
    return to_skimage(np.array(img))


def make_concrete():
    rng = np.random.default_rng(3)
    h = w = 600
    n = fbm(rng, h, w, [64, 16, 6, 3])
    g = 168 + (n - 0.5) * 56
    rgb = np.stack([g, g * 0.985, g * 0.95], -1)
    img = PILImage.fromarray(np.clip(rgb, 0, 255).astype(np.uint8))
    d = ImageDraw.Draw(img)
    for _ in range(2400):
        x, y = rng.uniform(0, w), rng.uniform(0, h)
        r = rng.uniform(0.6, 2.2)
        v = int(rng.choice([104, 120, 196, 212]))
        d.ellipse([x - r, y - r, x + r, y + r], fill=(v, v, v - 4))
    for y in range(0, h, 75):
        d.line([(0, y), (w, y)], fill=(136, 134, 128), width=1)
    return to_skimage(np.array(img))


# ----------------------------------------------------------------------------
# Static layers (drawn once at 2x)
# ----------------------------------------------------------------------------


def make_layer(draw_fn, rect, scale=2.0):
    l, t, r, b = rect
    surf = skia.Surface(int((r - l) * scale), int((b - t) * scale))
    c = surf.getCanvas()
    c.clear(0)
    c.scale(scale, scale)
    c.translate(-l, -t)
    draw_fn(c)
    return surf.makeImageSnapshot()


def draw_sky(c):
    l, t, r, b = LAYER
    c.drawRect(R(l, t, r, b), P(shader=LG(0, t, 0, 470, [(86, 156, 228), (150, 200, 240), (216, 234, 246)], [0, 0.55, 1])))
    c.drawCircle(110, 96, 170, P(shader=RG(110, 96, 170, [(255, 252, 228, 190), (255, 248, 220, 60), (255, 248, 220, 0)], [0, 0.35, 1])))
    c.drawCircle(110, 96, 26, P((255, 252, 236)))
    for (x, y, s) in [(150, 120, 1.0), (520, 78, 1.3), (660, 196, 0.8), (330, 214, 0.7), (-60, 250, 0.9)]:
        for (dx, dy, rx, ry) in [(-38, 6, 34, 18), (0, -6, 44, 26), (40, 4, 36, 20), (8, 12, 60, 16)]:
            cx, cy = x + dx * s, y + dy * s
            c.drawOval(R(cx - rx * s, cy - ry * s, cx + rx * s, cy + ry * s), P((255, 255, 255), 0.85, blur=3))
        c.drawOval(R(x - 64 * s, y + 10 * s, x + 64 * s, y + 26 * s), P((190, 205, 225), 0.35, blur=4))


def draw_tree(c, x, gy, s):
    c.drawOval(R(x - 40 * s, gy - 6 * s, x + 40 * s, gy + 6 * s), P((20, 40, 10), 0.22, blur=4))
    c.drawRect(R(x - 6 * s, gy - 72 * s, x + 6 * s, gy), P(shader=LG(x - 6 * s, 0, x + 6 * s, 0, [(124, 84, 52), (84, 54, 32)], [0, 1])))
    for (dx, dy, r) in [(-30, -86, 34), (30, -84, 36), (0, -108, 46), (-16, -130, 30), (20, -126, 30)]:
        cx, cy, rr = x + dx * s, gy + dy * s, r * s
        c.drawCircle(cx, cy, rr, P(shader=RG(cx - rr * 0.35, cy - rr * 0.45, rr * 1.45,
                                             [(152, 204, 98), (84, 150, 60), (46, 102, 40)], [0, 0.55, 1])))


def draw_window(c, x, y, w, h):
    for sx in (x - 13, x + w + 3):
        c.drawRect(R(sx, y, sx + 10, y + h), P(shader=LG(sx, 0, sx + 10, 0, [(66, 114, 172), (44, 84, 136)], [0, 1])))
        yy = y + 4
        while yy < y + h - 2:
            c.drawLine(sx + 1.5, yy, sx + 8.5, yy, P((30, 60, 100), 0.6, stroke=1))
            yy += 5
    c.drawRect(R(x - 2, y - 2, x + w + 2, y + h + 2), P((248, 246, 240)))
    glass = R(x + 2, y + 2, x + w - 2, y + h - 2)
    c.drawRect(glass, P(shader=LG(0, y, 0, y + h, [(178, 212, 238), (96, 136, 180)], [0, 1])))
    c.save()
    c.clipRect(glass)
    c.drawPath(poly([(x + 4, y + h), (x + w * 0.55, y), (x + w * 0.8, y), (x + w * 0.25 + 4, y + h)]), P((255, 255, 255), 0.28))
    c.restore()
    c.drawLine(x + w / 2, y + 2, x + w / 2, y + h - 2, P((248, 246, 240), 1, stroke=2, butt=True))
    c.drawLine(x + 2, y + h / 2, x + w - 2, y + h / 2, P((248, 246, 240), 1, stroke=2, butt=True))
    c.drawRect(R(x - 4, y + h + 1, x + w + 4, y + h + 5), P((250, 248, 242)))


def draw_house(c):
    c.drawOval(R(50, 440, 374, 468), P((20, 40, 10), 0.30, blur=7))
    side = poly([(300, 262), (338, 250), (338, 444), (300, 452)])
    c.drawPath(side, P(shader=LG(300, 0, 338, 0, [(198, 180, 148), (168, 150, 120)], [0, 1])))
    c.save()
    clip_path(c, side)
    y = 266
    while y < 452:
        c.drawLine(300, y, 338, y - 11, P((140, 122, 96), 0.35, stroke=1))
        y += 9
    c.restore()
    c.drawRect(R(70, 262, 300, 452), P(shader=LG(0, 262, 0, 452, [(238, 224, 192), (222, 206, 172)], [0, 1])))
    y = 270
    while y < 450:
        c.drawLine(70, y, 300, y, P((180, 160, 124), 0.45, stroke=1, butt=True))
        c.drawLine(70, y + 1, 300, y + 1, P((255, 250, 235), 0.25, stroke=1, butt=True))
        y += 9
    c.drawRect(R(70, 262, 75, 452), P((246, 242, 232)))
    c.drawRect(R(295, 262, 300, 452), P((246, 242, 232)))
    c.drawRect(R(70, 350, 300, 356), P((246, 242, 232)))
    c.drawPath(poly([(300, 350), (338, 340), (338, 345), (300, 356)]), P((214, 208, 196)))
    c.drawRect(R(68, 444, 302, 456), P(shader=LG(0, 444, 0, 456, [(160, 156, 150), (120, 116, 110)], [0, 1])))
    c.drawPath(poly([(302, 444), (338, 438), (338, 448), (302, 456)]), P((116, 112, 106)))
    c.drawRect(R(70, 262, 300, 278), P(shader=LG(0, 262, 0, 278, [(0, 0, 0, 70), (0, 0, 0, 0)], [0, 1])))
    for wx in (96, 167, 238):
        draw_window(c, wx, 284, 36, 46)
    draw_window(c, 96, 372, 36, 46)
    # glass sliding door
    c.drawRect(R(158, 364, 290, 450), P((248, 246, 240)))
    for (a, b) in ((163, 224), (224, 285)):
        g = R(a + 1, 369, b - 1, 447)
        c.drawRect(g, P(shader=LG(0, 369, 0, 447, [(242, 208, 152), (170, 130, 96)], [0, 1])))
        c.save()
        c.clipRect(g)
        c.drawRect(R(a + 4, 420, b - 4, 447), P((120, 84, 64), 0.6))
        c.drawCircle(a + 30, 392, 7, P((255, 236, 180), 0.8))
        c.drawPath(poly([(a + 6, 447), (a + 28, 369), (a + 44, 369), (a + 22, 447)]), P((255, 255, 255), 0.22))
        c.restore()
    c.drawLine(224, 366, 224, 448, P((210, 206, 198), 1, stroke=3, butt=True))
    c.drawRect(R(216, 400, 219, 416), P((90, 90, 92)))
    c.drawPath(poly([(150, 450), (300, 450), (308, 458), (142, 458)]), P(shader=LG(0, 450, 0, 458, [(186, 134, 90), (150, 104, 66)], [0, 1])))
    c.drawCircle(150, 380, 3, P((255, 230, 170)))
    c.drawCircle(150, 380, 14, P(shader=RG(150, 380, 14, [(255, 220, 150, 120), (255, 220, 150, 0)], [0, 1]), blend="screen"))
    sw = poly([(312, 296), (326, 292), (326, 326), (312, 330)])
    c.drawPath(sw, P(shader=LG(312, 292, 326, 330, [(150, 190, 220), (80, 120, 165)], [0, 1])))
    c.drawPath(sw, P((240, 236, 228), 1, stroke=2))
    # roof
    hip = poly([(316, 270), (352, 256), (270, 186)])
    c.drawPath(hip, P(shader=LG(270, 186, 352, 262, [(162, 72, 44), (128, 56, 36)], [0, 1])))
    roof = poly([(54, 270), (316, 270), (270, 186), (110, 186)])
    c.drawPath(roof, P(shader=LG(0, 186, 0, 270, [(216, 112, 72), (184, 84, 52)], [0, 1])))
    c.save()
    clip_path(c, roof)
    for i, y in enumerate(range(194, 274, 9)):
        c.drawLine(40, y, 330, y, P((120, 48, 28), 0.55, stroke=1.6))
        c.drawLine(40, y - 7, 330, y - 7, P((255, 190, 150), 0.18, stroke=1.2))
        off = 0 if i % 2 == 0 else 7
        x = 40 + off
        while x < 330:
            c.drawLine(x, y - 9, x, y, P((120, 48, 28), 0.30, stroke=1))
            x += 14
    c.restore()
    c.drawPath(roof, P((110, 44, 26), 0.8, stroke=1.5))
    c.drawLine(110, 186, 270, 186, P((120, 50, 30), 1, stroke=3))
    c.drawRect(R(52, 269, 318, 274), P((244, 240, 230)))
    c.drawRect(R(226, 158, 248, 204), P(shader=LG(226, 0, 248, 0, [(176, 90, 66), (140, 66, 48)], [0, 1])))
    for y in range(162, 204, 6):
        c.drawLine(226, y, 248, y, P((100, 44, 30), 0.4, stroke=1, butt=True))
    c.drawRect(R(222, 153, 252, 160), P((90, 88, 86)))


def draw_props(c):
    # bushes and flowers by the house
    for (x, r) in ((64, 12), (84, 10), (306, 11)):
        c.drawCircle(x, 452 - r * 0.6, r, P(shader=RG(x - r * 0.3, 446 - r, r * 1.6, [(140, 196, 90), (60, 120, 46)], [0, 1])))
    for i, x in enumerate(range(80, 300, 13)):
        cc = [(240, 90, 110), (255, 210, 80), (250, 250, 250), (190, 120, 230)][i % 4]
        c.drawCircle(x, 459 + (i % 3), 2.2, P(cc))
    # gnome
    c.drawOval(R(340, 455, 366, 461), P((20, 40, 10), 0.3, blur=2))
    c.drawPath(poly([(342, 458), (362, 458), (358, 440), (346, 440)]), P(shader=LG(342, 0, 362, 0, [(80, 110, 190), (46, 70, 150)], [0, 1])))
    c.drawCircle(352, 437, 4.5, P((240, 200, 170)))
    c.drawPath(poly([(347, 437), (357, 437), (352, 450)]), P((250, 250, 250)))
    c.drawPath(poly([(345, 435), (359, 435), (352, 417)]), P(shader=LG(345, 0, 359, 0, [(230, 70, 60), (180, 40, 36)], [0, 1])))
    c.drawCircle(352, 438, 1.3, P((220, 130, 120)))
    # picnic table
    c.drawOval(R(426, 456, 536, 466), P((20, 40, 10), 0.25, blur=3))
    for (x0, x1) in ((442, 436), (448, 454), (510, 504), (516, 522)):
        c.drawLine(x0, 446, x1, 462, P((120, 80, 48), 1, stroke=3))
    c.drawPath(poly([(438, 434), (520, 434), (528, 443), (430, 443)]), P(shader=LG(0, 434, 0, 443, [(206, 156, 104), (176, 124, 80)], [0, 1])))
    for x in (458, 479, 500):
        c.drawLine(x, 434, x - 2, 443, P((130, 88, 54), 0.6, stroke=1))
    c.drawRect(R(430, 443, 528, 447), P((140, 96, 60)))
    c.drawRect(R(424, 452, 534, 455), P((170, 120, 78)))
    c.drawRect(R(424, 455, 534, 457), P((120, 80, 50)))
    # deck chair
    c.drawOval(R(546, 456, 588, 462), P((20, 40, 10), 0.25, blur=2))
    c.drawLine(552, 456, 556, 462, P((140, 100, 70), 1, stroke=2))
    c.drawLine(578, 456, 582, 462, P((140, 100, 70), 1, stroke=2))
    c.drawPath(poly([(560, 452), (566, 426), (578, 426), (580, 452)]), P((236, 232, 224)))
    for x in (566, 572):
        c.drawLine(x + 1, 428, x - 2, 451, P((70, 120, 190), 0.9, stroke=2.5))
    c.drawPath(poly([(548, 452), (580, 452), (584, 457), (550, 457)]), P((228, 224, 214)))
    # bench
    c.drawOval(R(596, 452, 648, 458), P((20, 40, 10), 0.25, blur=2))
    for x in (604, 640):
        c.drawLine(x, 448, x, 458, P((90, 90, 92), 1, stroke=2.4))
    c.drawRect(R(600, 445, 645, 449), P((170, 120, 78)))
    for y in (432, 437):
        c.drawRect(R(601, y, 644, y + 3), P((176, 126, 82)))
    c.drawLine(604, 432, 604, 446, P((90, 90, 92), 1, stroke=2))
    c.drawLine(641, 432, 641, 446, P((90, 90, 92), 1, stroke=2))


def make_lip():
    rng = np.random.default_rng(11)
    p = skia.Path()
    p.moveTo(-120, 468)
    x = -120.0
    while x < 860:
        w = rng.uniform(3, 7)
        p.lineTo(x + w * 0.5, GROUND + rng.uniform(5, 15))
        p.lineTo(x + w, GROUND + rng.uniform(0, 3))
        x += w
    p.lineTo(860, 468)
    p.close()
    return p


def draw_scene(c):
    # distant hills (in this layer so the mushroom cloud sits behind them)
    h1 = skia.Path()
    h1.moveTo(-120, 440)
    for i in range(0, 50):
        x = -120 + i * 20
        h1.lineTo(x, 404 + 10 * math.sin(i * 0.45) + 6 * math.sin(i * 1.3))
    h1.lineTo(860, 440)
    h1.close()
    c.drawPath(h1, P(shader=LG(0, 392, 0, 440, [(150, 184, 160), (126, 168, 128)], [0, 1])))
    h2 = skia.Path()
    h2.moveTo(-120, 440)
    for i in range(0, 50):
        x = -120 + i * 20
        h2.lineTo(x, 422 + 6 * math.sin(i * 0.7 + 1.0))
    h2.lineTo(860, 440)
    h2.close()
    c.drawPath(h2, P(shader=LG(0, 414, 0, 440, [(120, 170, 108), (100, 156, 90)], [0, 1])))
    draw_tree(c, 36, 446, 1.15)
    draw_tree(c, 708, 444, 1.0)
    draw_tree(c, 800, 446, 0.85)
    # lawn top face
    c.drawRect(R(-120, LAWN_TOP, 860, GROUND), P(shader=LG(0, LAWN_TOP, 0, GROUND, [(148, 202, 100), (98, 166, 70)], [0, 1])))
    for i in range(-5, 31):
        if i % 2 == 0:
            x = i * 30
            c.drawPath(poly([(x, LAWN_TOP), (x + 30, LAWN_TOP), (x + 24, GROUND), (x - 6, GROUND)]), P((255, 255, 255), 0.05))
    c.drawLine(-120, LAWN_TOP + 0.5, 860, LAWN_TOP + 0.5, P((80, 130, 60), 0.5, stroke=1))
    draw_house(c)
    draw_props(c)
    c.drawRect(R(-120, GROUND - 2, 860, GROUND + 1), P((70, 120, 50)))
    c.drawPath(LIP, P(shader=LG(0, 468, 0, 486, [(70, 128, 48), (40, 86, 32)], [0, 1])))
    rng = np.random.default_rng(12)
    for _ in range(260):
        x = rng.uniform(-120, 860)
        h = rng.uniform(3, 7)
        c.drawLine(x, GROUND - 1, x + rng.uniform(-2, 2), GROUND - 1 - h, P((110, 176, 70), 0.8, stroke=1.2))


# ----------------------------------------------------------------------------
# Precomputed particle data (seeded)
# ----------------------------------------------------------------------------
SKY = SCENE = SOIL = CONC = LIP = None
FALL = {}
CHUNKS = []
FILLCH = []
CRACKS = []
DEBRIS = []
PUFFS = []
SPARKS = []
WORDS = []
CHUNK_SHAPES = []


def init_particles():
    global CHUNKS, FILLCH, CRACKS, DEBRIS, PUFFS, SPARKS, CHUNK_SHAPES
    rng = np.random.default_rng(21)
    N = 320
    ts = rng.uniform(4.6, 9.4, N)
    vs = rng.uniform(80, 140, N)
    wob = rng.uniform(2, 7, N)
    ph = rng.uniform(0, 6.28, N)
    rs = rng.uniform(1.1, 2.3, N)
    ys0 = -80 - rng.uniform(0, 200, N)
    xl = np.zeros(N)
    yl = np.zeros(N)
    for i in range(N):
        if rng.random() < 0.28:
            y = rng.uniform(192, 266)
            left = 110 + (54 - 110) * (y - 186) / 84.0
            right = 270 + (316 - 270) * (y - 186) / 84.0
            xl[i], yl[i] = rng.uniform(left + 4, right - 4), y
        else:
            xl[i], yl[i] = rng.uniform(-110, 850), rng.uniform(LAWN_TOP + 3, GROUND - 2)
    tl = ts + (yl - ys0) / vs
    FALL.update(dict(N=N, ts=ts, vs=vs, wob=wob, ph=ph, rs=rs, ys0=ys0, xl=xl, yl=yl, tl=tl))

    rng = np.random.default_rng(5)
    CHUNK_SHAPES = []
    for _ in range(8):
        CHUNK_SHAPES.append([(k * 2 * math.pi / 6 + rng.uniform(-0.3, 0.3), rng.uniform(0.6, 1.1)) for k in range(6)])
    g = 1100.0
    CHUNKS = []
    for i in range(80):
        b = rng.uniform(10.8, 13.2)
        d0 = 449 * eio(prog(b, 10.7, 13.0))
        x0 = rng.uniform(400, 670)
        y0 = GROUND + d0 - 4
        hgt = rng.uniform(50, 130)
        vy = -math.sqrt(2 * g * (d0 + hgt))
        vx = rng.uniform(-55, 55)
        ly = rng.uniform(440, 466)
        disc = vy * vy - 2 * g * (y0 - ly)
        tau = (-vy + math.sqrt(max(disc, 0))) / g
        colr = mix((150, 70, 40), (210, 120, 70), rng.random())
        CHUNKS.append((b, x0, y0, vx, vy, tau, rng.uniform(2.5, 6), rng.uniform(-8, 8), int(rng.integers(0, 8)), colr))
    FILLCH = []
    for i in range(40):
        FILLCH.append((rng.uniform(13.9, 14.7), rng.uniform(362, 648), rng.uniform(2.5, 5.5),
                       int(rng.integers(0, 8)), mix((110, 66, 40), (180, 104, 62), rng.random())))
    CRACKS = []
    for k in range(6):
        x = 505 + rng.uniform(-50, 50)
        dy = rng.uniform(3, 11)
        dr = -1 if k % 2 == 0 else 1
        pts = [(x, dy)]
        for _ in range(13):
            x += dr * rng.uniform(4, 9)
            dy = clamp(dy + rng.uniform(-3, 3), 1.5, 12.5)
            pts.append((x, dy))
        CRACKS.append(pts)
    DEBRIS = [(rng.uniform(420, 590), rng.uniform(22.5, 24.4), rng.uniform(1.0, 2.2)) for _ in range(26)]
    rng = np.random.default_rng(31)
    PUFFS = [(rng.uniform(395, 615), rng.uniform(30.9, 34.6), rng.uniform(690, 770), rng.uniform(14, 26), rng.uniform(0, 6.28))
             for _ in range(28)]
    rng = np.random.default_rng(41)
    SPARKS = []
    for _ in range(18):
        side = rng.integers(0, 4)
        if side == 0:
            x, y = rng.uniform(356, 714), rng.uniform(640, 660)
        elif side == 1:
            x, y = rng.uniform(346, 360), rng.uniform(660, 920)
        elif side == 2:
            x, y = rng.uniform(700, 724), rng.uniform(470, 920)
        else:
            x, y = rng.uniform(650, 720), rng.uniform(420, 440)
        SPARKS.append((x, y, rng.uniform(4, 8), rng.uniform(0, 6.28), rng.uniform(2.0, 4.0)))


def build_words():
    words = []
    for (a, b, txt) in CAPTIONS:
        toks = [tk for tk in txt.split(" ") if tk]
        wts = []
        for tk in toks:
            wv = len(tk) + 2.0
            if tk[-1] in ".,!?:;":
                wv += 4.0
            wts.append(wv)
        s0, s1 = a + 0.2, b - 0.3
        tot = sum(wts)
        cur = s0
        for tk, wv in zip(toks, wts):
            d = (s1 - s0) * wv / tot
            words.append([cur, cur + d, tk.replace("\u00a0", " ")])
            cur += d
        words[-1][1] = b - 0.02
    return words


def init():
    global SKY, SCENE, SOIL, CONC, LIP, TF, WORDS
    path = next((p for p in FONT_CANDIDATES if os.path.exists(p)), None)
    if path is None:
        raise SystemExit("Poppins-Bold.ttf not found")
    TF = skia.Typeface.MakeFromFile(path)
    LIP = make_lip()
    print("building textures...", flush=True)
    SOIL = make_soil()
    CONC = make_concrete()
    SKY = make_layer(draw_sky, LAYER)
    SCENE = make_layer(draw_scene, LAYER)
    init_particles()
    WORDS = build_words()
    print("init done", flush=True)


# ----------------------------------------------------------------------------
# Camera
# ----------------------------------------------------------------------------


def camera(t):
    if t <= KEYS[0][0]:
        k0 = k1 = KEYS[0]
        u = 0.0
    elif t >= KEYS[-1][0]:
        k0 = k1 = KEYS[-1]
        u = 0.0
    else:
        i = 0
        while KEYS[i + 1][0] <= t:
            i += 1
        k0, k1 = KEYS[i], KEYS[i + 1]
        u = eio((t - k0[0]) / (k1[0] - k0[0]))
    cx = lerp(k0[1], k1[1], u)
    cy = lerp(k0[2], k1[2], u)
    z = math.exp(lerp(math.log(k0[3]), math.log(k1[3]), u))
    cx += 3.0 * math.sin(t * 0.7)
    cy += 2.0 * math.sin(t * 0.53 + 1.0)
    z *= 1.0 + 0.006 * math.sin(t * 0.41)
    hw, hh = W / 2.0 / z, H / 2.0 / z
    cx = clamp(cx, -110 + hw, 850 - hw)
    cy = clamp(cy, -75 + hh, 1715 - hh)
    return cx, cy, z


# ----------------------------------------------------------------------------
# Shelter shapes
# ----------------------------------------------------------------------------


def shape_into(p, x0, y0, x1, y1, a):
    wt = y0 + max(a, 0.0)
    ap = y0 + max(-a, 0.0)
    cyc = 2 * ap - wt
    p.moveTo(x0, y1)
    p.lineTo(x0, wt)
    p.quadTo((x0 + x1) / 2.0, cyc, x1, wt)
    p.lineTo(x1, y1)
    p.close()
    return p


def room_shape(a, pad=0.0):
    return shape_into(skia.Path(), RX0 - pad, RY0 - pad, RX1 + pad, RY1 + pad, a)


def shape_points(x0, y0, x1, y1, a, n=40):
    wt = y0 + max(a, 0.0)
    ap = y0 + max(-a, 0.0)
    cyc = 2 * ap - wt
    mx = (x0 + x1) / 2.0
    pts = [(x0, y1), (x0, wt)]
    for i in range(1, n + 1):
        s = i / float(n)
        x = (1 - s) ** 2 * x0 + 2 * (1 - s) * s * mx + s * s * x1
        y = (1 - s) ** 2 * wt + 2 * (1 - s) * s * cyc + s * s * wt
        pts.append((x, y))
    pts.append((x1, y1))
    return pts


def bp(x, y):
    return (VPX + (x - VPX) * KB, VPY + (y - VPY) * KB)


def arch_param(t):
    sag = -9.0 * eout(prog(t, 21.6, 23.0))
    u = prog(t, 25.4, 26.6)
    if u <= 0:
        return sag
    return lerp(-9.0, 36.0, eback(u))


def slab_off(x, a):
    if a >= 0:
        return 0.0
    s = clamp((x - (RX0 - CT)) / ((RX1 + CT) - (RX0 - CT)))
    return -4.0 * a * s * (1 - s)


def lamp_level(t):
    lv = 0.0
    if t >= 30.2:
        lv = 0.65 * eout(prog(t, 30.2, 30.6)) * (0.96 + 0.04 * math.sin(t * 7.0))
    return lv + 0.35 * eout(prog(t, 40.4, 41.0))


# ----------------------------------------------------------------------------
# World drawing
# ----------------------------------------------------------------------------


def draw_flash_cloud(c, t):
    if t > 0.8:
        f = math.exp(-(t - 0.8) / 0.45) * eout(prog(t, 0.8, 0.88))
        if f > 1e-3:
            r = 120 + 900 * eout(prog(t, 0.8, 1.6))
            c.drawCircle(612, 420, r, P(shader=RG(612, 420, r, [(255, 255, 240, 255), (255, 230, 170, 160), (255, 200, 120, 0)], [0, 0.35, 1]), a=f, blend="screen"))
    g = eout(prog(t, 1.0, 4.8))
    fade = 1.0 - prog(t, 9.5, 12.0)
    if g <= 1e-3 or fade <= 1e-3:
        return
    a = fade * min(1.0, g * 3)
    bx, by = 612 + 10 * prog(t, 1, 12), 430
    top = by - 150 * g
    heat = 1.0 - prog(t, 1.5, 6.5)
    stemc = mix((170, 160, 150), (255, 170, 90), heat * 0.6)
    c.drawPath(poly([(bx - 8 - 4 * g, by), (bx + 8 + 4 * g, by), (bx + 5, top + 10), (bx - 5, top + 10)]),
               P(shader=LG(0, top, 0, by, [stemc, (150, 140, 135)], [0, 1]), a=a, blur=1.5))
    ry = by - 70 * g
    c.drawOval(R(bx - 22 * g, ry - 5 * g, bx + 22 * g, ry + 5 * g), P((190, 178, 168), 0.7 * a, blur=2))
    capc = mix((176, 166, 158), (255, 150, 80), heat)
    R0 = 40 * g
    for (dx, dy, rr) in [(0, 0.35, 0.65), (-0.7, 0.25, 0.7), (0.7, 0.25, 0.7), (-0.35, -0.3, 0.75), (0.4, -0.28, 0.7), (0, 0, 1.0)]:
        cx, cy = bx + dx * R0, top + dy * R0
        r = rr * R0
        c.drawCircle(cx, cy, r, P(shader=RG(cx - r * 0.3, cy - r * 0.4, r * 1.3,
                                            [lighten(capc, 0.25), capc, mix(capc, (90, 80, 80), 0.4)], [0, 0.6, 1]), a=a, blur=1.2))
    if heat > 1e-3:
        c.drawCircle(bx, top + 8 * g, 22 * g + 1, P(shader=RG(bx, top + 8 * g, 22 * g + 1, [(255, 220, 120, 200), (255, 160, 60, 0)], [0, 1]), a=a * heat, blend="screen"))


def fallout_fade(t):
    return 1.0 - 0.9 * eio(prog(t, 41.2, 43.6))


def draw_fallout(c, t):
    F = FALL
    fade = fallout_fade(t)
    tint = 0.2 * prog(t, 6.0, 10.0) * fade
    if tint > 1e-3:
        c.drawRect(R(-120, LAWN_TOP, 860, GROUND), P((110, 110, 100), tint))
        c.drawPath(poly([(54, 270), (316, 270), (270, 186), (110, 186)]), P((110, 110, 105), tint * 0.8))
    if t < 4.6:
        return
    falling = skia.Path()
    landed = skia.Path()
    glow = skia.Path()
    for i in range(F["N"]):
        ts = F["ts"][i]
        if t < ts:
            continue
        tl = F["tl"][i]
        tt = min(t, tl)
        x = F["xl"][i] + F["wob"][i] * (math.sin(F["ph"][i] + 3 * (tt - ts)) - math.sin(F["ph"][i] + 3 * (tl - ts)))
        if t < tl:
            y = F["ys0"][i] + F["vs"][i] * (t - ts)
            falling.addCircle(x, y, F["rs"][i])
            if i % 5 == 0:
                glow.addCircle(x, y, F["rs"][i] * 3)
        else:
            landed.addCircle(x, F["yl"][i], F["rs"][i])
    c.drawPath(glow, P((255, 240, 150), 0.18 * fade, blend="screen"))
    c.drawPath(falling, P((86, 86, 82), 0.9 * fade))
    c.drawPath(landed, P((84, 84, 80), 0.85 * fade))


def draw_shockwave(c, t):
    u = prog(t, 20.2, 21.6)
    if u <= 1e-3 or u >= 1.0:
        return
    xf = lerp(840, -140, eio(u))
    c.drawRect(R(xf - 80, -80, xf + 80, GROUND), P(shader=LG(xf - 80, 0, xf + 80, 0, [(255, 255, 255, 0), (255, 255, 255, 100), (255, 240, 220, 0)], [0, 0.5, 1])))
    for k in range(5):
        c.drawPath(wave_v(xf + (k - 2) * 16, -40, GROUND - 4, 3, 30, t * 12 + k), P((255, 255, 255), 0.28, stroke=1.5))


def draw_house_rays(c, t):
    e = env(t, 6.0, 10.0, 0.5, 0.6)
    if e <= 1e-3:
        return
    for i in range(7):
        x0 = 30 + i * 50
        head = eout(prog(t, 6.0 + i * 0.12, 7.4 + i * 0.12))
        if head <= 1e-3:
            continue
        path = wave_line(x0, 40, x0 + 70, GROUND - 4, 5, 22, t * 9 + i, head)
        glow_stroke(c, path, (255, 220, 60), 0.85 * e, 2.2, 7)


def draw_lawn_hole(c, t):
    a = clamp(prog(t, 10.7, 11.0) * 1.0) * (1.0 - prog(t, 14.3, 14.9))
    if a <= 1e-3:
        return
    c.drawPath(poly([(CAV[0], GROUND), (CAV[2], GROUND), (CAV[2] - 8, LAWN_TOP + 11), (CAV[0] + 8, LAWN_TOP + 11)]),
               P(shader=LG(0, LAWN_TOP + 11, 0, GROUND, [(40, 22, 14), (74, 42, 24)], [0, 1]), a=a))
    c.drawPath(poly([(CAV[0] - 6, LAWN_TOP + 9), (CAV[2] + 6, LAWN_TOP + 9), (CAV[2] - 6, LAWN_TOP + 13), (CAV[0] + 6, LAWN_TOP + 13)]),
               P((120, 72, 40), 0.8 * a))


def draw_chunk(c, x, y, r, rot, shape_i, colr, a):
    sh = CHUNK_SHAPES[shape_i]
    pts = [(x + r * f * math.cos(th + rot), y + r * f * math.sin(th + rot)) for th, f in sh]
    p = poly(pts)
    c.drawPath(p, P(colr, a))
    c.drawPath(p, P(darken(colr, 0.4), 0.7 * a, stroke=0.8))


def draw_cavity(c, t):
    if t < 10.7 or t > 15.2:
        return
    d = 449.0 * eio(prog(t, 10.7, 13.0))
    if d <= 1e-3:
        return
    fy = GROUND + d
    c.save()
    c.clipRect(R(CAV[0], GROUND, CAV[2], fy))
    c.drawImageRect(SOIL, R(*SOIL_RECT), imgp())
    c.drawRect(R(CAV[0], GROUND, CAV[2], CAV[3]), P((35, 18, 10), 0.55))
    c.drawRect(R(CAV[0], GROUND, CAV[0] + 36, CAV[3]), P(shader=LG(CAV[0], 0, CAV[0] + 36, 0, [(0, 0, 0, 110), (0, 0, 0, 0)], [0, 1])))
    c.drawRect(R(CAV[2] - 34, GROUND, CAV[2], CAV[3]), P(shader=LG(CAV[2], 0, CAV[2] - 34, 0, [(0, 0, 0, 90), (0, 0, 0, 0)], [0, 1])))
    c.drawRect(R(CAV[0], fy - 22, CAV[2], fy), P(shader=LG(0, fy - 22, 0, fy, [(200, 135, 90, 0), (200, 135, 90, 150)], [0, 1])))
    c.restore()
    if d < 448:
        c.drawLine(CAV[0], fy, CAV[2], fy, P((60, 30, 16), 0.8, stroke=2))


def draw_backfill(c, t):
    f = eio(prog(t, 13.9, 14.9))
    if f <= 1e-3:
        return
    level = 655 - 185 * f
    c.save()
    c.clipRect(R(CAV[0], level, RX1 + CT, CAV[3]))
    c.drawImageRect(SOIL, R(*SOIL_RECT), imgp())
    c.drawRect(R(CAV[0], 440, RX1 + CT, CAV[3]), P((70, 40, 22), 0.14))
    for k in range(1, 11):
        y = GROUND + 18 * k
        c.drawLine(CAV[0], y, RX1 + CT, y, P((255, 230, 200), 0.04, stroke=1))
    c.restore()
    if f < 0.999:
        c.drawLine(CAV[0], level, RX1 + CT, level, P((60, 34, 20), 0.6, stroke=2))
        c.save()
        c.clipRect(R(CAV[0], GROUND - 30, RX1 + CT, level))
        for (t0, x, r, si, colr) in FILLCH:
            if t < t0:
                continue
            y = 452 + 0.5 * 1100 * (t - t0) ** 2
            if y > level:
                continue
            draw_chunk(c, x, y, r, t * 5 + x, si, colr, 1.0)
        c.restore()
    la = prog(t, 14.5, 14.9)
    if la > 1e-3:
        c.save()
        c.clipRect(R(CAV[0], GROUND - 4, RX1 + CT, GROUND + 20))
        c.drawPath(LIP, P((52, 108, 40), la))
        c.restore()


def draw_room_interior(c, a):
    shape = room_shape(a)
    wt = RY0 + max(a, 0.0)
    c.drawPath(shape, P(shader=LG(0, RY0, 0, RY0 + 60, [(58, 58, 60), (96, 94, 92)], [0, 1])))
    blt, blb, brt, brb = bp(RX0, wt), bp(RX0, RY1), bp(RX1, wt), bp(RX1, RY1)
    c.drawPath(poly([(RX0, wt), (RX0, RY1), blb, blt]), P(shader=LG(RX0, 0, blb[0], 0, [(88, 86, 84), (118, 116, 112)], [0, 1])))
    c.drawPath(poly([(RX1, wt), (RX1, RY1), brb, brt]), P(shader=LG(RX1, 0, brb[0], 0, [(80, 78, 76), (112, 110, 106)], [0, 1])))
    floor = poly([(RX0, RY1), (RX1, RY1), brb, blb])
    c.drawPath(floor, P(shader=LG(0, blb[1], 0, RY1, [(196, 174, 138), (226, 206, 168)], [0, 1])))
    c.save()
    clip_path(c, floor)
    for k in range(1, 9):
        u = k / 9.0
        c.drawLine(lerp(blb[0], brb[0], u), blb[1], lerp(RX0, RX1, u), RY1, P((150, 124, 90), 0.35, stroke=1))
    c.restore()
    c.save()
    c.translate(VPX, VPY)
    c.scale(KB, KB)
    c.translate(-VPX, -VPY)
    c.drawPath(shape, P(shader=LG(0, RY0, 0, RY1, [(150, 148, 142), (180, 178, 170)], [0, 1])))
    c.save()
    clip_path(c, shape)
    c.drawImageRect(CONC, R(RX0, RY0 - 40, RX1, RY1), imgp(0.25))
    c.restore()
    c.restore()
    c.drawLine(blb[0], blb[1], brb[0], brb[1], P((60, 50, 40), 0.5, stroke=1.5))
    c.drawLine(blt[0], blt[1], blb[0], blb[1], P((50, 50, 50), 0.4, stroke=1.2))
    c.drawLine(brt[0], brt[1], brb[0], brb[1], P((50, 50, 50), 0.4, stroke=1.2))


def draw_concrete(c, t, a):
    band = skia.Path()
    shape_into(band, RX0 - CT, RY0 - CT, RX1 + CT, RY1 + CT, a)
    shape_into(band, RX0, RY0, RX1, RY1, a)
    band.setFillType(FILL_EO)
    c.save()
    clip_path(c, band)
    c.drawImageRect(CONC, R(330, 440, 740, 940), imgp())
    c.drawRect(R(330, 630, 740, 700), P(shader=LG(0, 636, 0, 700, [(255, 255, 255, 46), (255, 255, 255, 0)], [0, 1])))
    c.restore()
    c.drawPath(band, P((50, 50, 52), 0.7, stroke=1.3))
    # cracks in the flat slab
    u = prog(t, 22.2, 23.8)
    fade = 1.0 - prog(t, 25.2, 25.7)
    if u > 1e-3 and fade > 1e-3:
        c.save()
        clip_path(c, band)
        for cr in CRACKS:
            n = max(2, int(len(cr) * u))
            pts = [(x, RY0 - CT + dy + slab_off(x, a)) for (x, dy) in cr[:n]]
            p = poly(pts, close=False)
            c.drawPath(p, P((30, 26, 24), 0.9 * fade, stroke=1.8))
            c.drawPath(p, P((230, 230, 225), 0.35 * fade, stroke=0.6))
        c.restore()
    # rebar
    r = prog(t, 26.3, 26.9)
    if r > 1e-3:
        drop = -(1 - eout(r)) * 16
        pts = shape_points(RX0 - CT / 2, RY0 - CT / 2, RX1 + CT / 2, RY1 + CT / 2, a)
        pts = [(x, y + drop) for (x, y) in pts]
        c.save()
        clip_path(c, band)
        c.drawPath(poly(pts, close=False), P((150, 74, 42), 0.9 * r, stroke=1.6))
        for (x, y) in resample(pts, 15):
            c.drawCircle(x, y, 2.2, P((186, 96, 56), r))
        c.restore()


def draw_shaft(c):
    c.drawRect(R(RX1 + CT, GROUND, 700, RY1), P(shader=LG(RX1 + CT, 0, 700, 0, [(52, 52, 56), (86, 84, 82), (60, 60, 62)], [0, 0.6, 1])))
    c.drawRect(R(RX1 + CT, GROUND, 700, 620), P(shader=LG(0, GROUND, 0, 620, [(255, 250, 235, 60), (255, 250, 235, 0)], [0, 1])))
    for x in (663, 691):
        c.drawLine(x, 466, x, 903, P((150, 150, 150), 1, stroke=2.2))
    y = 480
    while y < 900:
        c.drawLine(663, y, 691, y, P((172, 172, 172), 1, stroke=2))
        y += 22
    walls = skia.Path()
    walls.addRect(R(RX1, 464, RX1 + CT, CAV[3]))
    walls.addRect(R(700, 464, CAV[2], CAV[3]))
    walls.addRect(R(RX1, RY1, CAV[2], CAV[3]))
    walls.addRect(R(RX1 - 4, 462, CAV[2] + 4, GROUND))
    c.save()
    clip_path(c, walls)
    c.drawImageRect(CONC, R(330, 440, 740, 940), imgp())
    c.restore()
    c.drawRect(R(RX1 - 4, 462, CAV[2] + 4, GROUND), P((255, 255, 255), 0.18))
    c.drawRect(R(RX1, 845, RX1 + CT, RY1), P(shader=LG(RX1, 0, RX1 + CT, 0, [(70, 66, 62), (92, 88, 82)], [0, 1])))
    c.drawRect(R(RX1, 845, RX1 + CT, 849), P((0, 0, 0), 0.3))


def draw_shelter(c, t, a):
    b = eout(prog(t, 12.9, 14.0))
    if b <= 1e-3:
        return
    c.save()
    c.clipRect(R(340, 462, 730, 925))
    c.translate(0, (1 - b) * 70)
    lay = b < 0.999
    if lay:
        c.saveLayerAlpha(R(330, 440, 740, 940), int(255 * b))
    draw_room_interior(c, a)
    draw_concrete(c, t, a)
    draw_shaft(c)
    if lay:
        c.restore()
    c.restore()


def draw_person(c, x, sy, s, shirt, skin, hair, a):
    c.drawRoundRect(R(x - 7 * s, sy - 2 * s, x + 7 * s, sy + 20 * s), 3 * s, 3 * s, P((50, 55, 75), a))
    c.drawRoundRect(R(x - 9 * s, sy - 30 * s, x + 9 * s, sy + 2 * s), 7 * s, 7 * s,
                    P(shader=LG(x - 9 * s, 0, x + 9 * s, 0, [lighten(shirt, 0.25), shirt, darken(shirt, 0.3)], [0, 0.5, 1]), a=a))
    hx, hy = x, sy - 39 * s
    c.drawCircle(hx, hy, 8.5 * s, P(shader=RG(hx - 3 * s, hy - 3 * s, 12 * s, [lighten(skin, 0.2), skin, darken(skin, 0.2)], [0, 0.6, 1]), a=a))
    c.save()
    c.clipRect(R(hx - 10 * s, hy - 11 * s, hx + 10 * s, hy - 2 * s))
    c.drawCircle(hx, hy, 8.8 * s, P(hair, a))
    c.restore()
    c.drawCircle(hx - 3 * s, hy + 1 * s, 1.1 * s, P((30, 30, 30), a))
    c.drawCircle(hx + 3 * s, hy + 1 * s, 1.1 * s, P((30, 30, 30), a))


SUPPLY = (
    [("jug", x, 800, 10, 17, (90, 160, 230)) for x in (391, 403, 415)]
    + [("can", x, 832, 7, 11, (200, 60, 50)) for x in (390, 399, 408, 417, 426)]
    + [("box", 390, 864, 18, 14, (200, 170, 110)), ("box", 411, 864, 18, 12, (90, 130, 80))]
    + [("barrel", 588, 892, 28, 44, (50, 100, 180))]
)


def draw_supply(c, kind, x, yb, w, h, colr, a):
    if kind == "jug":
        c.drawRoundRect(R(x, yb - h, x + w, yb), 3, 3, P(colr, 0.85 * a))
        c.drawRect(R(x + 3, yb - h - 3, x + w - 3, yb - h), P((240, 240, 240), a))
        c.drawLine(x + 2.5, yb - h + 3, x + 2.5, yb - 3, P((255, 255, 255), 0.6 * a, stroke=1.2))
    elif kind == "can":
        c.drawRect(R(x, yb - h, x + w, yb), P(shader=LG(x, 0, x + w, 0, [lighten(colr, 0.3), colr, darken(colr, 0.3)], [0, 0.5, 1]), a=a))
        c.drawOval(R(x, yb - h - 1.5, x + w, yb - h + 1.5), P((210, 210, 210), a))
        c.drawRect(R(x, yb - h * 0.6, x + w, yb - h * 0.35), P((245, 240, 220), 0.8 * a))
    elif kind == "box":
        c.drawRect(R(x, yb - h, x + w, yb), P(shader=LG(0, yb - h, 0, yb, [lighten(colr, 0.15), darken(colr, 0.2)], [0, 1]), a=a))
        c.drawLine(x + w / 2, yb - h, x + w / 2, yb, P(darken(colr, 0.4), 0.6 * a, stroke=1))
    else:
        c.drawRoundRect(R(x, yb - h, x + w, yb), 4, 4, P(shader=LG(x, 0, x + w, 0, [lighten(colr, 0.3), colr, darken(colr, 0.35)], [0, 0.45, 1]), a=a))
        for yy in (yb - h * 0.3, yb - h * 0.7):
            c.drawLine(x, yy, x + w, yy, P(darken(colr, 0.45), a, stroke=1.6))
        c.drawOval(R(x + 1, yb - h - 3, x + w - 1, yb - h + 3), P(lighten(colr, 0.2), a))


def draw_room_contents(c, t, a):
    if t < 14.0:
        return
    shape = room_shape(a)
    c.save()
    clip_path(c, shape)
    # lamp
    ap = RY0 + max(-a, 0.0)
    lv = lamp_level(t)
    c.drawLine(505, ap, 505, 700, P((40, 40, 40), 1, stroke=1.5))
    c.drawPath(poly([(497, 700), (513, 700), (518, 708), (492, 708)]), P((60, 64, 60)))
    c.drawCircle(505, 711, 4.5, P(mix((120, 110, 90), (255, 240, 190), min(1.0, lv * 1.6))))
    # debris from the cracking slab
    for (x, t0, r) in DEBRIS:
        if t < t0:
            continue
        y = RY0 + 3 + 0.5 * 900 * (t - t0) ** 2
        if y > RY1 - 2:
            continue
        c.drawCircle(x, y, r, P((150, 146, 140), 0.9))
    # stale air tint + puffs
    gone = 1.0 - eio(prog(t, 36.2, 38.4))
    tint = 0.14 * prog(t, 31.0, 34.6) * gone
    if tint > 1e-3:
        c.drawRect(R(RX0, RY0 - 40, RX1, RY1), P((130, 160, 90), tint))
    # bench + family
    p = prog(t, 30.3, 30.8)
    if p > 1e-3:
        dy = -(1 - eback(p)) * 40
        al = clamp(p * 3)
        c.save()
        c.translate(0, dy)
        c.drawRect(R(424, 858, 576, 865), P((176, 126, 82), al))
        c.drawRect(R(424, 865, 576, 868), P((120, 84, 54), al))
        for x in (432, 568):
            c.drawLine(x, 868, x, 884, P((90, 70, 50), al, stroke=3))
        draw_person(c, 455, 860, 1.0, (210, 70, 60), (236, 196, 160), (70, 46, 30), al)
        draw_person(c, 492, 860, 1.05, (60, 110, 190), (200, 150, 112), (30, 26, 24), al)
        draw_person(c, 528, 860, 0.75, (250, 200, 60), (240, 204, 170), (120, 70, 40), al)
        c.restore()
    if t >= 30.9 and gone > 1e-3:
        for i, (px, tb, yt, rmax, ph) in enumerate(PUFFS):
            if t < tb:
                continue
            u = eout(prog(t, tb, tb + 2.2))
            y = lerp(830, yt, u)
            r = lerp(5, rmax, u)
            x = px + 6 * math.sin(t * 0.8 + ph)
            c.drawCircle(x, y, r, P((150, 170, 110), 0.2 * min(1.0, (t - tb) * 2) * gone, blur=4))
    # blower + filter
    p = prog(t, 35.6, 36.1)
    if p > 1e-3:
        al = clamp(p * 2)
        s = lerp(0.6, 1.0, eback(p))
        c.save()
        c.translate(420, 727)
        c.scale(s, s)
        c.translate(-420, -727)
        c.drawRoundRect(R(402, 688, 422, 714), 4, 4, P(shader=LG(402, 0, 422, 0, [(140, 150, 112), (100, 110, 80)], [0, 1]), a=al))
        c.drawRect(R(402, 698, 422, 703), P((230, 230, 210), 0.8 * al))
        c.drawRoundRect(R(398, 714, 442, 744), 5, 5, P(shader=LG(0, 714, 0, 744, [(150, 160, 140), (96, 104, 90)], [0, 1]), a=al))
        c.drawCircle(420, 729, 10, P((60, 64, 60), al))
        ang = 2 * math.pi * 1.5 * max(0.0, t - 35.8)
        for k in range(4):
            th = ang + k * math.pi / 2
            c.drawLine(420, 729, 420 + 9 * math.cos(th), 729 + 9 * math.sin(th), P((180, 186, 180), al, stroke=2.4))
        hx, hy = 452 + 10 * math.cos(ang * 0.5), 729 + 10 * math.sin(ang * 0.5)
        c.drawLine(442, 729, 452, 729, P((70, 70, 70), al, stroke=3))
        c.drawLine(452, 729, hx, hy, P((90, 90, 90), al, stroke=3))
        c.drawCircle(hx, hy, 3.2, P((200, 60, 50), al))
        c.restore()
    # shelves + supplies
    p = prog(t, 40.2, 40.6)
    if p > 1e-3:
        al = clamp(p * 2)
        for x in (386, 434):
            c.drawLine(x, 772, x, 884, P((130, 92, 60), al, stroke=3))
        for y in (800, 832, 864):
            c.drawRect(R(384, y, 436, y + 3), P((170, 124, 82), al))
    for k, (kind, x, yb, w, h, colr) in enumerate(SUPPLY):
        p = prog(t, 40.3 + 0.07 * k, 40.65 + 0.07 * k)
        if p <= 1e-3:
            continue
        dy = -(1 - eback(p)) * 34
        draw_supply(c, kind, x, yb + dy, w, h, colr, clamp(p * 4))
    # darkness / lamp glow
    dark = 0.38 * (1.0 - min(1.0, lv / 0.65))
    if dark > 1e-3:
        c.drawRect(R(RX0, RY0 - 40, RX1, RY1), P((10, 12, 22), dark))
    if lv > 1e-3:
        c.drawCircle(505, 711, 200, P(shader=RG(505, 711, 200, [(255, 200, 120, 150), (255, 170, 90, 60), (255, 160, 80, 0)], [0, 0.4, 1]), a=lv, blend="screen"))
    c.restore()


def draw_pipe(c, x, y0, y1, w=12.0):
    c.drawRect(R(x - w / 2, y0, x + w / 2, y1), P(shader=LG(x - w / 2, 0, x + w / 2, 0,
                                                            [(90, 95, 100), (196, 202, 206), (120, 125, 130), (70, 74, 78)], [0, 0.35, 0.7, 1])))
    c.drawLine(x - w * 0.15, y0, x - w * 0.15, y1, P((255, 255, 255), 0.5, stroke=1.2, butt=True))
    y = y0 + 40
    while y < y1 - 10:
        c.drawRect(R(x - w / 2 - 2, y, x + w / 2 + 2, y + 5), P((110, 114, 118)))
        y += 90


def draw_pipes(c, t):
    for (x, ytop, ybot, t0, t1) in ((412.0, 372.0, 688.0, 35.0, 35.9), (612.0, 388.0, 712.0, 35.3, 36.2)):
        p = prog(t, t0, t1)
        if p <= 1e-3:
            continue
        yb = lerp(ytop, ybot, eout(p))
        c.save()
        c.clipRect(R(x - 30, ytop - 30, x + 30, yb))
        draw_pipe(c, x, ytop, ybot)
        c.restore()
        al = clamp(p * 3)
        c.drawRoundRect(R(x - 13, ytop - 9, x + 13, ytop + 1), 4, 4, P(shader=LG(0, ytop - 9, 0, ytop + 1, [(140, 146, 150), (80, 84, 88)], [0, 1]), a=al))
        c.drawRect(R(x - 9, ytop + 1, x + 9, ytop + 5), P((40, 40, 44), al))


INTAKE = [(412, 368), (412, 690), (412, 714), (420, 729), (446, 744), (490, 770), (540, 800), (580, 830)]
EXHAUST = [(560, 840), (600, 780), (612, 720), (612, 600), (612, 470), (612, 384)]
SHAFT_ROUTE = [(677, 462), (677, 880), (640, 880), (590, 880)]


def draw_dots(c, pts, colr, a, speed, n, t, r=2.3):
    acc = polylen(pts)
    for k in range(n):
        u = ((k / float(n)) + speed * t) % 1.0
        x, y = point_at(pts, u, acc)
        c.drawCircle(x, y, r * 2.2, P(colr, 0.5 * a, blur=2, blend="screen"))
        c.drawCircle(x, y, r, P(lighten(colr, 0.6), a))


def draw_flow(c, t):
    e = env(t, 36.0, 46.0, 0.5, 0.3)
    if e > 1e-3:
        draw_dots(c, INTAKE, (120, 210, 255), e, 0.28, 16, t)
        draw_dots(c, EXHAUST, (170, 200, 120), 0.8 * e, 0.3, 10, t)


def draw_hatch(c, t):
    a = prog(t, 13.6, 14.4)
    if a <= 1e-3:
        return
    c.drawPath(poly([(650, GROUND), (718, GROUND), (712, 452), (656, 452)]), P((150, 148, 142), a))
    c.drawPath(poly([(656, GROUND), (700, GROUND), (696, 457), (660, 457)]), P((26, 26, 30), a))
    lid = poly([(660, 455), (696, 455), (700, 428), (664, 428)])
    c.drawPath(lid, P(shader=LG(660, 428, 700, 455, [(120, 136, 116), (82, 96, 80)], [0, 1]), a=a))
    c.drawPath(lid, P((40, 48, 40), a, stroke=1.2))
    c.drawCircle(681, 441, 2.2, P((200, 200, 190), a))


def draw_soil_rays(c, t):
    e = env(t, 15.6, 19.9, 0.3, 0.5)
    if e <= 1e-3:
        return
    hm = env(t, 16.0, 19.9, 0.6, 0.5)
    if hm > 1e-3:
        c.drawRect(R(CAV[0], GROUND, RX1 + CT, RY0), P(shader=LG(0, GROUND, 0, RY0,
                   [(255, 60, 40, 150), (255, 170, 40, 110), (255, 230, 80, 50), (80, 160, 255, 0)], [0, 0.15, 0.4, 1]), a=hm))
    for k in range(1, 11):
        la = e * eout(prog(t, 15.8 + k * 0.09, 16.1 + k * 0.09))
        if la <= 1e-3:
            continue
        y = GROUND + 18 * k
        x = 360
        while x < 650:
            c.drawLine(x, y, x + 6, y, P((255, 255, 255), 0.55 * la, stroke=1.4))
            x += 12
    for i in range(7):
        x = 382 + i * 40
        head = eio(prog(t, 15.6 + i * 0.07, 16.9 + i * 0.07))
        if head <= 1e-3:
            continue
        yh = lerp(300, GROUND + 180, head)
        segs = [(300.0, GROUND, 1.0)] + [(GROUND + 18 * k, GROUND + 18 * (k + 1), 0.5 ** k) for k in range(10)]
        for (ya, yb, att) in segs:
            if yh <= ya:
                break
            glow_stroke(c, wave_v(x, ya, min(yb, yh), 4, 20, t * 10 + i), (255, 225, 60), 0.95 * e * att, 2.0, 6.0)


def draw_pressure(c, t, a):
    e = env(t, 21.0, 25.0, 0.4, 0.5)
    if e <= 1e-3:
        return
    c.drawRect(R(CAV[0], GROUND, RX1 + CT, RY0 - CT + 12), P(shader=LG(0, GROUND, 0, RY0 - CT + 12, [(255, 60, 50, 130), (255, 60, 50, 0)], [0, 1]), a=e))
    for i, x in enumerate((420, 505, 590)):
        bob = 8 * math.sin(t * 6 + i)
        arrow(c, x, 372 + bob, x, 458 + bob, (235, 70, 55), e, 13)


def draw_load(c, t, a):
    e = env(t, 27.0, 29.7, 0.3, 0.4)
    if e <= 1e-3:
        return
    arrow(c, 505, 585, 505, 640, (90, 220, 120), e, 12)
    pts = shape_points(RX0 - CT / 2, RY0 - CT / 2, RX1 + CT / 2, RY1 + CT / 2, a)
    acc = polylen(pts)
    for k in range(7):
        s = ((k / 7.0) + 0.55 * t) % 1.0
        for side in (-1, 1):
            x, y = point_at(pts, 0.5 + side * 0.5 * s, acc)
            c.drawCircle(x, y, 5, P((90, 230, 120), 0.5 * e, blur=2, blend="screen"))
            c.drawCircle(x, y, 2.2, P((210, 255, 220), e))
    for x in (RX0 - CT / 2, RX1 + CT / 2):
        arrow(c, x, 860, x, 902, (90, 220, 120), e, 7)


def draw_shaft_rays(c, t):
    e = env(t, 37.6, 40.4, 0.2, 0.5)
    if e <= 1e-3:
        return
    for i, x in enumerate((666, 677, 688)):
        head = eio(prog(t, 37.6 + i * 0.1, 38.6 + i * 0.1))
        if head <= 1e-3:
            continue
        yh = lerp(330, 898, head)
        glow_stroke(c, wave_v(x, 330, yh, 3, 18, t * 10 + i), (255, 225, 60), e, 2.0, 6.0)
        if head >= 1.0:
            for k in range(4):
                th = t * 3 + k * 1.6 + i
                star(c, x + 8 * math.cos(th), 898 - 4 * abs(math.sin(th)), 4, e * (0.5 + 0.5 * math.sin(t * 9 + k)))
    re = env(t, 38.2, 40.4, 0.3, 0.5)
    if re > 1e-3:
        draw_dots(c, SHAFT_ROUTE, (90, 230, 120), re, 0.35, 12, t)
        arrow(c, 606, 880, 584, 880, (90, 220, 120), re, 7)


def draw_ruler(c, t):
    e = env(t, 11.3, 15.3, 0.4, 0.5)
    if e <= 1e-3:
        return
    x = 728
    c.drawLine(x, GROUND, x, CAV[3], P((255, 255, 255), 0.9 * e, stroke=2))
    for k in range(0, 31):
        y = GROUND + (CAV[3] - GROUND) * k / 30.0
        L = 12 if k % 10 == 0 else 6
        c.drawLine(x - L, y, x, y, P((255, 255, 255), 0.9 * e, stroke=1.6 if k % 10 == 0 else 1))


def draw_chunks(c, t):
    if t < 10.8 or t > 14.4:
        return
    g = 1100.0
    for (b, x0, y0, vx, vy, tau, r, w, si, colr) in CHUNKS:
        tt = t - b
        if tt < 0 or tt > tau + 0.5:
            continue
        if tt <= tau:
            x = x0 + vx * tt
            y = y0 + vy * tt + 0.5 * g * tt * tt
            a = 1.0
        else:
            x = x0 + vx * tau
            y = y0 + vy * tau + 0.5 * g * tau * tau
            a = 1.0 - (tt - tau) / 0.5
            tt = tau
        draw_chunk(c, x, y, r, w * tt, si, colr, a)


def draw_sparkles(c, t):
    e = env(t, 43.4, 46.0, 0.4, 0.3)
    if e <= 1e-3:
        return
    for (x, y, r, ph, sp) in SPARKS:
        tw = 0.5 + 0.5 * math.sin(t * sp + ph)
        star(c, x, y, r * (0.6 + 0.4 * tw), e * tw)


def draw_world(c, t):
    c.drawImageRect(SKY, R(*LAYER), imgp())
    draw_flash_cloud(c, t)
    c.drawImageRect(SOIL, R(*SOIL_RECT), imgp())
    c.drawImageRect(SCENE, R(*LAYER), imgp())
    draw_fallout(c, t)
    draw_shockwave(c, t)
    draw_house_rays(c, t)
    draw_lawn_hole(c, t)
    draw_cavity(c, t)
    draw_backfill(c, t)
    a = arch_param(t)
    draw_shelter(c, t, a)
    draw_room_contents(c, t, a)
    draw_pipes(c, t)
    draw_hatch(c, t)
    draw_soil_rays(c, t)
    draw_pressure(c, t, a)
    draw_load(c, t, a)
    draw_flow(c, t)
    draw_shaft_rays(c, t)
    draw_ruler(c, t)
    draw_chunks(c, t)
    draw_sparkles(c, t)


# ----------------------------------------------------------------------------
# Screen-space overlays
# ----------------------------------------------------------------------------


def pill(c, text, sx, sy, a, acc=None, size=22.0, pop=1.0, flap=None):
    if a <= 1e-3:
        return
    f = font(size)
    tw = f.measureText(text)
    padx = size * 0.7
    h = size * 1.6
    dot = size * 0.9 if acc is not None else 0.0
    w = tw + 2 * padx + dot
    sx = clamp(sx, 14 + w / 2, W - 14 - w / 2)
    c.save()
    c.translate(sx, sy)
    c.scale(pop, pop)
    c.drawRoundRect(R(-w / 2, -h / 2 + 4, w / 2, h / 2 + 4), h / 2, h / 2, P((0, 0, 0), 0.30 * a, blur=5))
    c.drawRoundRect(R(-w / 2, -h / 2, w / 2, h / 2), h / 2, h / 2, P((22, 24, 30), 0.9 * a))
    c.drawRoundRect(R(-w / 2, -h / 2, w / 2, h / 2), h / 2, h / 2, P((255, 255, 255), 0.14 * a, stroke=1.5))
    x = -w / 2 + padx
    if acc is not None:
        c.drawCircle(x + size * 0.3, 0, size * 0.28, P(acc, a))
        x += dot
    if flap is not None:
        c.save()
        c.scale(1.0, flap)
    c.drawString(text, x, size * 0.36, f, P((255, 255, 255), a))
    if flap is not None:
        c.restore()
        c.drawLine(-w / 2 + 8, 0, w / 2 - 8, 0, P((0, 0, 0), 0.55 * a, stroke=1.2))
    c.restore()


def flap_scale(frac):
    return max(0.12, abs(math.cos(math.pi * min(1.0, frac / 0.4))))


def co2(t):
    if t < 31.2:
        return 0.04
    if t < 34.6:
        return lerp(0.04, 3.0, eio(prog(t, 31.2, 34.6)))
    if t < 36.0:
        return 3.0
    return lerp(3.0, 0.1, eio(prog(t, 36.0, 38.2)))


def draw_caption(c, t):
    cur = None
    for wd in WORDS:
        if wd[0] <= t < wd[1]:
            cur = wd
            break
    if cur is None:
        return
    ws, _, word = cur
    sz = 80.0
    f = font(sz)
    tw = f.measureText(word)
    if tw > 600:
        sz = 80.0 * 600 / tw
        f = font(sz)
        tw = f.measureText(word)
    pop = lerp(1.22, 1.0, eout(prog(t, ws, ws + 0.12)))
    fill = (255, 255, 255)
    if word.startswith("Fix"):
        fill = (140, 240, 140)
    elif word.startswith("Problem"):
        fill = (255, 130, 105)
    sw = 15.0 * sz / 80.0
    c.save()
    c.translate(W / 2, H * 0.44)
    c.scale(pop, pop)
    x, y = -tw / 2, sz * 0.36
    c.drawString(word, x + 3, y + 6, f, P((0, 0, 0), 0.35, stroke=sw, blur=6))
    c.drawString(word, x, y, f, P((0, 0, 0), 1.0, stroke=sw))
    c.drawString(word, x, y, f, P(fill))
    c.restore()


def draw_vignette(c):
    c.save()
    c.translate(W / 2, H / 2)
    c.scale(1.0, 1.75)
    c.drawRect(R(-400, -400, 400, 400), P(shader=RG(0, 0, 420, [(0, 0, 0, 0), (0, 0, 0, 0), (0, 0, 0, 120)], [0, 0.62, 1])))
    c.restore()


def draw_screen(c, t, cam):
    cx, cy, z = cam

    def w2s(x, y):
        return ((x - cx) * z + W / 2, (y - cy) * z + H / 2)

    if t > 0.8:
        f = math.exp(-(t - 0.8) / 0.30) * eout(prog(t, 0.8, 0.86))
        if f > 1e-3:
            c.drawRect(R(0, 0, W, H), P((255, 250, 235), 0.65 * f, blend="screen"))
    draw_vignette(c)
    for (a, b, txt, wx, wy, acc) in PILLS:
        e = env(t, a, b, 0.25, 0.3)
        if e <= 1e-3:
            continue
        sx, sy = w2s(wx, wy)
        pill(c, txt, sx, sy, e, acc, pop=lerp(0.6, 1.0, eback(prog(t, a, a + 0.3))))
    e = env(t, 31.0, 38.8, 0.3, 0.4)
    if e > 1e-3:
        v = co2(t)
        txt = "CO2 level %.1f%%" % v if v >= 0.1 else "CO2 level 0.04%"
        moving = (31.2 < t < 34.6) or (36.0 < t < 38.2)
        fr = ((v * 10) % 1.0) if moving else 0.0
        acc = (255, 80, 60) if v > 1.0 else ((255, 200, 60) if v > 0.5 else (90, 220, 120))
        sx, sy = w2s(505, 940)
        pill(c, txt, sx, sy, e, acc, size=24, pop=lerp(0.6, 1.0, eback(prog(t, 31.0, 31.3))), flap=flap_scale(fr))
    e = env(t, 40.8, 46.0, 0.4, 0.3)
    if e > 1e-3:
        u = eio(prog(t, 41.2, 43.6))
        d = 1 + 13 * u
        day = min(14, int(d))
        fr = (d - int(d)) if u < 1.0 else 0.0
        pop = lerp(0.6, 1.0, eback(prog(t, 40.8, 41.1)))
        pill(c, "Day %d" % day, W / 2, 118, e, (255, 210, 80), size=26, pop=pop, flap=flap_scale(fr))
        r = 100.0 * (1000.0 ** (-u))
        rt = ("%d%%" % int(round(r))) if r >= 10 else ("%.1f%%" % r)
        acc = (255, 80, 60) if r > 10 else ((255, 200, 60) if r > 1 else (90, 220, 120))
        pill(c, "Fallout radiation " + rt, W / 2, 172, e, acc, size=24, pop=pop, flap=flap_scale(fr))
    draw_caption(c, t)


def render(t, c):
    """Draw frame at time t (seconds) onto canvas c. Deterministic."""
    n = c.save()
    c.clear(col((0, 0, 0)))
    cam = camera(t)
    cx, cy, z = cam
    c.save()
    c.translate(W / 2, H / 2)
    c.scale(z, z)
    c.translate(-cx, -cy)
    draw_world(c, t)
    c.restore()
    draw_screen(c, t, cam)
    c.restoreToCount(n)


# ----------------------------------------------------------------------------
# Output
# ----------------------------------------------------------------------------


def surface_rgba(surf):
    try:
        return surf.toarray(colorType=RGBA8888)
    except TypeError:
        a = surf.toarray()
        return np.ascontiguousarray(a[..., [2, 1, 0, 3]])


def render_frame(t):
    surf = skia.Surface(W, H)
    render(t, surf.getCanvas())
    return surface_rgba(surf)


def save_frame(t):
    path = os.path.join(OUT, "frame_%05.2f.png" % t)
    PILImage.fromarray(render_frame(t)[..., :3]).save(path)
    print("wrote", path, flush=True)


SHEET_TIMES = [0.4, 1.2, 2.6, 4.2, 6.8, 8.4, 11.2, 12.6, 14.2, 16.8,
               18.6, 22.0, 23.6, 26.4, 28.4, 32.6, 36.6, 38.8, 41.8, 44.6]


def contact_sheet():
    tw, th, cols = 144, 256, 5
    rows = (len(SHEET_TIMES) + cols - 1) // cols
    sheet = PILImage.new("RGB", (tw * cols, th * rows), (0, 0, 0))
    d = ImageDraw.Draw(sheet)
    for i, t in enumerate(SHEET_TIMES):
        img = PILImage.fromarray(render_frame(t)[..., :3]).resize((tw, th), PILImage.BILINEAR)
        x, y = (i % cols) * tw, (i // cols) * th
        sheet.paste(img, (x, y))
        d.rectangle([x, y, x + 46, y + 14], fill=(0, 0, 0))
        d.text((x + 3, y + 2), "%.1fs" % t, fill=(255, 255, 0))
    path = os.path.join(OUT, "contact_sheet.png")
    sheet.save(path)
    print("wrote", path, flush=True)


def render_segment(f0, f1, path):
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgba",
           "-s", "%dx%d" % (W, H), "-r", str(FPS), "-i", "-",
           "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p", path]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    surf = skia.Surface(W, H)
    c = surf.getCanvas()
    for f in range(f0, f1):
        render(f / float(FPS), c)
        proc.stdin.write(surface_rgba(surf).tobytes())
        if (f - f0) % 48 == 0:
            print("  frame %d / %d" % (f, NFR), flush=True)
    proc.stdin.close()
    if proc.wait() != 0:
        raise SystemExit("ffmpeg failed on " + path)


def render_video():
    seg_frames = int(round(SEG_SECONDS * FPS))
    parts = []
    for i, f0 in enumerate(range(0, NFR, seg_frames)):
        f1 = min(NFR, f0 + seg_frames)
        path = os.path.join(OUT, "seg_%02d.mp4" % i)
        print("segment %d: frames %d-%d" % (i, f0, f1 - 1), flush=True)
        render_segment(f0, f1, path)
        parts.append(path)
    lst = os.path.join(OUT, "concat.txt")
    with open(lst, "w") as fh:
        for p in parts:
            fh.write("file '%s'\n" % os.path.basename(p))
    subprocess.check_call(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0",
                           "-i", lst, "-c", "copy", "-movflags", "+faststart", FINAL])
    for p in parts:
        os.remove(p)
    os.remove(lst)
    joins = [seg_frames * k + d for k in range(1, len(parts)) for d in (-1, 0)] + [NFR - 1]
    sel = "+".join("eq(n\\,%d)" % n for n in joins)
    subprocess.check_call(["ffmpeg", "-y", "-loglevel", "error", "-i", FINAL,
                           "-vf", "select='%s',scale=216:-1,tile=%dx1" % (sel, len(joins)),
                           "-frames:v", "1", "-vsync", "0", os.path.join(OUT, "joins.png")])
    info = subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
                                    "-show_entries", "stream=width,height,r_frame_rate,nb_read_frames,pix_fmt,codec_name:format=duration",
                                    "-of", "default=nw=1", FINAL]).decode()
    with open(os.path.join(OUT, "render_log.txt"), "w") as fh:
        fh.write(info)
        fh.write("joins checked at frames: %s\n" % joins)
        fh.write("\nCaption timing (start-end word):\n")
        for (a, b, txt) in CAPTIONS:
            fh.write("%5.2f-%5.2f  %s\n" % (a, b, txt.replace("\u00a0", " ")))
    print(info, flush=True)


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    os.makedirs(OUT, exist_ok=True)
    init()
    if mode == "frame":
        for arg in sys.argv[2:] or ["22.5"]:
            save_frame(float(arg))
    if mode in ("sheet", "all"):
        contact_sheet()
    if mode in ("video", "all"):
        render_video()
