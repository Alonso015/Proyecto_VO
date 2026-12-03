"""Pixel-art sprites drawn in code.

Each sprite is a list of strings: one character per pixel, '.' is transparent
and every other character is a color of PALETTE. The game is drawn on a small
canvas and enlarged with nearest-neighbour interpolation, so lines and
sprites keep the pixel look.
"""

import cv2
import numpy as np

# BGR colors
PALETTE = {
    "k": (30, 25, 25),      # black
    "w": (240, 240, 240),   # white
    "e": (150, 150, 150),   # grey
    "d": (90, 85, 80),      # dark grey
    "s": (150, 190, 235),   # skin
    "h": (40, 55, 80),      # hair
    "p": (150, 90, 150),    # purple (dark circles under the eyes)
    "b": (170, 110, 50),    # blue
    "j": (120, 70, 40),     # jeans
    "r": (60, 60, 220),     # red
    "o": (40, 140, 250),    # orange
    "y": (60, 220, 240),    # yellow
    "g": (80, 190, 80),     # green
    "c": (220, 190, 60),    # cyan
    "m": (190, 80, 170),    # magenta
    "n": (40, 75, 120),     # brown
}


def make(rows, scale=2):
    """Sprite (list of strings) -> (BGR image, mask), enlarged scale times."""
    h, w = len(rows), max(len(r) for r in rows)
    img = np.zeros((h, w, 3), np.uint8)
    mask = np.zeros((h, w), bool)
    for y, row in enumerate(rows):
        for x, ch in enumerate(row):
            if ch in PALETTE:
                img[y, x] = PALETTE[ch]
                mask[y, x] = True
    img = img.repeat(scale, 0).repeat(scale, 1)
    mask = mask.repeat(scale, 0).repeat(scale, 1)
    return img, mask


def blit(canvas, sprite, x, y):
    """Draw a sprite with its top-left corner at (x, y), clipped to the canvas."""
    img, mask = sprite
    h, w = mask.shape
    x, y = int(x), int(y)
    x0, y0 = max(x, 0), max(y, 0)
    x1, y1 = min(x + w, canvas.shape[1]), min(y + h, canvas.shape[0])
    if x0 >= x1 or y0 >= y1:
        return
    region = canvas[y0:y1, x0:x1]
    m = mask[y0 - y:y1 - y, x0 - x:x1 - x]
    region[m] = img[y0 - y:y1 - y, x0 - x:x1 - x][m]


def size(sprite):
    h, w = sprite[1].shape
    return w, h


def scaled(sprite, k):
    """Sprite enlarged k times (nearest neighbour, keeps the pixel look)."""
    img, mask = sprite
    h, w = mask.shape
    new = (max(int(w * k), 1), max(int(h * k), 1))
    return (cv2.resize(img, new, interpolation=cv2.INTER_NEAREST),
            cv2.resize(mask.astype(np.uint8), new, interpolation=cv2.INTER_NEAREST).astype(bool))


# --- Student (head and torso; arms and legs are drawn as lines to follow the pose)
STUDENT = make([
    "...hhhhh...",
    "..hhhhhhh..",
    "..hssssshh.",
    "..skssskh..",
    "..spsssps..",
    "..sssssss..",
    "...skkks...",
    "....sss....",
    "..bbbbbbb..",
    ".bbbbbbbbb.",
    ".bbbbbbbbb.",
    ".bbbbbbbbb.",
    ".bbbbbbbbb.",
    "..bbbbbbb..",
])

# --- Wave 1: Sistemas de Control
PID = make([
    "....y.....",
    "....e.....",
    ".dddddddd.",
    ".dwkddwkd.",
    ".dddddddd.",
    ".ddrrrrdd.",
    ".dddddddd.",
    "..e....e..",
    "..e....e..",
    ".ee....ee.",
])

POLE = make([
    "rr.....rr",
    "rrr...rrr",
    ".rrr.rrr.",
    "..rrrrr..",
    "..rwrwr..",
    "..rrrrr..",
    ".rrr.rrr.",
    "rrr...rrr",
    "rr.....rr",
])

LAPLACE = make([
    "..pppp..",
    ".pwppwp.",
    "pp....pp",
    "pp......",
    ".ppppp..",
    "..ppppp.",
    "......pp",
    "pp....pp",
    ".pppppp.",
    "..pppp..",
])
LAPLACE_SMALL = make([
    ".pp.",
    "p...",
    ".pp.",
    "...p",
    ".pp.",
], scale=3)

STEP = make([
    "......oooo",
    "......owow",
    "......oooo",
    "...ooooooo",
    "...ooooooo",
    "oooooooooo",
    "oooooooooo",
    "oooooooooo",
])

# --- Power-ups
COFFEE = make([
    ".e.e.e..",
    "..e.e...",
    "wwwwww..",
    "wnnnnwww",
    "wnnnnw.w",
    "wnnnnwww",
    "wnnnnw..",
    ".wwww...",
])

ENERGY = make([
    ".eeee.",
    "cccccc",
    "cccycc",
    "ccyycc",
    "cyyyyc",
    "ccyycc",
    "ccyccc",
    "cccccc",
    ".eeee.",
])

CHEAT_SHEET = make([
    "wwwwwww.",
    "wbbbbbww",
    "wwwwwwww",
    "wbbbbbbw",
    "wwwwwwww",
    "wbbbbbbw",
    "wwwwwwww",
    "wbbbbbbw",
    "wwwwwwww",
])

# --- Wave 2: Series Temporales
DATATHON = make([
    "..wwwwww..",
    ".w...k..w.",
    "w....k...w",
    "w....kkk.w",
    "w........w",
    ".w......w.",
    "..wwwwww..",
    "..r....r..",
])

SARIMA = make([
    "..bb....bb....",
    ".bbbb..bbbb...",
    "bbwkbbbbwkbb..",
    "bbbbbbbbbbbbb.",
    "bbbbbbbbbbbbbb",
    ".bbbbbbbbbbbb.",
    "..b..b..b..b..",
])

OUTLIER = make([
    ".rrr.",
    "rwrwr",
    "rrrrr",
    "rrrrr",
    ".rrr.",
])

OVERFIT = make([
    "m...m...m",
    ".m.m.m.m.",
    "..m...m..",
    "m.wk.wk.m",
    "..m...m..",
    ".m.m.m.m.",
    "m...m...m",
])

RESIDUAL = make([
    "..eeee..",
    ".eeeeee.",
    "eekeekee",
    "eeeeeeee",
    "eeeeeeee",
    "eeeeeeee",
    "e.ee.ee.",
])

# --- Wave 3: Optimizacion y Simulacion
BIG_M = make([
    "rr........rr",
    "rrr......rrr",
    "rrrr....rrrr",
    "rr.rr..rr.rr",
    "rr..rrrr..rr",
    "rr...rr...rr",
    "rr........rr",
    "rr.w....w.rr",
    "rr........rr",
    "rr........rr",
])

LOCAL_MIN = make([
    "n........n",
    "n........n",
    ".n......n.",
    ".n..oo..n.",
    "..n.oo.n..",
    "...nnnn...",
])

UNBOUNDED = make([
    ".yy....yy.",
    "y..y..y..y",
    "y.w.yy.w.y",
    "y..y..y..y",
    ".yy....yy.",
])

SOLVER = make([
    ".ddddddd.",
    "dgggggggd",
    "dgwkgwkgd",
    "dgggggggd",
    "dgkkkkkgd",
    "dgggggggd",
    ".ddddddd.",
])

# --- Wave 4: Geometria Computacional
HULL = make([
    "..ooooo..",
    ".o.....o.",
    "o..w.w..o",
    "o.......o",
    "o.......o",
    ".o.....o.",
    "..ooooo..",
])

ANTIPODAL = make([
    "cc.......cc",
    "cwc.....cwc",
    "cc.eeeee.cc",
])

GRAHAM = make([
    "..gggg..",
    ".g....g.",
    "g..gg..g",
    "g.g..g.g",
    "g.g.wg.g",
    "g..gg..g",
    ".g......",
    "..ggggg.",
])

VORONOI = make([
    "...mmm...",
    "..m...m..",
    ".m.w.w.m.",
    "m.......m",
    ".m.....m.",
    "..m...m..",
    "...mmm...",
])

# --- Wave 5: Paradigmas de Programacion
SOLID = make([
    "dddddddddddd",
    "deeeeeeeeeed",
    "dewkeeeewked",
    "deeeeeeeeeed",
    "deeekkkkeeed",
    "dddddddddddd",
])

LETTER = make([
    "wwwww",
    "w...w",
    "w...w",
    "wwwww",
])

BRANCH = make([
    "r.....r",
    "r.....r",
    ".r...r.",
    "..r.r..",
    "...r...",
    "...r...",
    "...r...",
])

MERGE = make([
    "rr...rr",
    ".rr.rr.",
    "..rrr..",
    "..rwr..",
    "...r...",
    "...r...",
    "..rrr..",
])

SINGLETON = make([
    "..ccc..",
    ".c.k.c.",
    "c.kk..c",
    "c..k..c",
    "c..k..c",
    ".ckkkc.",
    "..ccc..",
])

SCRUM = make([
    "yyyyyyyy",
    "yyyyyyyy",
    "ywkyywky",
    "yyyyyyyy",
    "yykkkkyy",
    "yyyyyyyy",
    "yyyyyyy.",
])

TASK = make([
    "yyyy",
    "ykky",
    "yyyy",
])

# --- Wave 6: Vision por Ordenador
CHESSBOARD = make([
    "kwkwkwkw",
    "wkwkwkwk",
    "kwkwkwkw",
    "wkwrwrwk",
    "kwkwkwkw",
    "wkwkwkwk",
])

CORNER = make([
    "rrrrrrr",
    "rrrrrrr",
    "rrw.w..",
    "rr.....",
    "rr.....",
    "rr.....",
])

NOISE = make([
    "w.k..w.",
    "..w.k..",
    "k..w..w",
    ".wkw.k.",
    "w..k..w",
    "..w..k.",
])
