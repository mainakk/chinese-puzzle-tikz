from pathlib import Path
import cv2 as cv
import numpy as np
from PIL import Image, ImageDraw
from scipy.cluster.hierarchy import linkage, cut_tree
from scipy.spatial.distance import squareform
import pickle
from workdir import d

rows = [
    [10, 1, 1, 2, 4, 2, 4, 4, 2, 4, 8, 1, 4, 8, 4, 2, 10, 1, 5, 1, 2, 11, 9],
    [
        7,
        3,
        3,
        3,
        4,
        10,
        3,
        6,
        8,
        9,
        6,
        6,
        2,
        3,
        3,
        10,
        2,
        3,
        1,
        6,
        3,
        3,
        2,
        2,
        3,
        10,
        6,
        3,
        4,
        3,
    ],
    [
        2,
        2,
        1,
        3,
        12,
        13,
        10,
        12,
        19,
        14,
        8,
        9,
        4,
        5,
        2,
        1,
        2,
        2,
        6,
        2,
        6,
        9,
        2,
        6,
        11,
        12,
        10,
        10,
        15,
        16,
    ],
    [10, 15, 15, 14, 3, 3, 20, 35, 35, 4, 2, 4],
]
counts = dict(zip(range(8, 103), sum(rows, [])))
result = {}


def extract(im, n, split=False):
    mask = np.uint8(im < 125)
    h, w = mask.shape
    if not split:
        mask[: int(h * 0.105)] = 0
        mask[int(h * 0.88) :] = 0
        mask[:, : int(w * 0.055)] = 0
        mask[:, int(w * 0.92) :] = 0
    if split:
        mask = cv.morphologyEx(mask, cv.MORPH_OPEN, np.ones((3, 3), np.uint8))
    cc, labels, s, c = cv.connectedComponentsWithStats(mask)
    keep = [i for i in range(1, cc) if s[i, 4] > max(25, h * w * 0.00040)]
    if len(keep) < n:
        print("short", page, n, len(keep))
    if len(keep) > n:
        dist = np.zeros((len(keep), len(keep)))
        for j, a in enumerate(keep):
            x, y, w, h, _ = s[a]
            for k, b in enumerate(keep[:j]):
                X, Y, W, H, _ = s[b]
                dx = max(x - X - W, X - x - w, 0)
                dy = max(y - Y - H, Y - y - h, 0)
                dist[j, k] = dist[k, j] = np.hypot(dx, dy) + 0.12 * np.linalg.norm(
                    c[a] - c[b]
                )
        cluster = cut_tree(linkage(squareform(dist), "single"), n_clusters=n).ravel()
    else:
        cluster = np.arange(len(keep))
    out = []
    for j in sorted(set(cluster)):
        sel = np.isin(labels, np.array(keep)[cluster == j])
        ys, xs = np.where(sel)
        x, y, X, Y = min(xs), min(ys), max(xs) + 1, max(ys) + 1
        out.append((int(x), int(y), sel[y:Y, x:X].astype("uint8")))
    return sorted(out, key=lambda r: (round((r[1] + r[2].shape[0] * 0.5) / 45), r[0]))


for page, n in counts.items():
    im = cv.imread(str(d / f"gray-{page:03}.png"), 0)
    result[page] = extract(im, n, page in (70, 97, 98, 99, 102))


def crop(page, box, base=235, close=0, minimum=15):
    im = cv.imread(str(d / f"gray-{page:03}.png"), 0)
    scale = im.shape[0] / base
    x, y, X, Y = [round(z * scale) for z in box]
    mask = np.uint8(im[y:Y, x:X] < 125)
    if close:
        mask = cv.morphologyEx(mask, cv.MORPH_CLOSE, np.ones((close, close), np.uint8))
    _, l, s, _ = cv.connectedComponentsWithStats(mask)
    mask = np.uint8(np.isin(l, np.flatnonzero(s[1:, 4] >= minimum) + 1))
    yy, xx = np.where(mask)
    return x + min(xx), y + min(yy), mask[min(yy) : max(yy) + 1, min(xx) : max(xx) + 1]


manual = {
    21: [
        (35, 22, 85, 63),
        (85, 22, 129, 63),
        (20, 63, 94, 110),
        (95, 62, 137, 110),
        (22, 111, 52, 163),
        (70, 121, 126, 155),
        (32, 165, 61, 216),
        (63, 185, 112, 216),
        (113, 158, 136, 216),
    ],
    28: [(18, 80, 81, 185), (67, 83, 137, 185)],
    43: [(20, 25, 128, 128), (46, 115, 100, 198)],
    70: [
        *[
            (20, y, 54, Y)
            for y, Y in [(29, 64), (65, 97), (98, 127), (127, 167), (167, 204)]
        ],
        *[
            (70, y, 105, Y)
            for y, Y in [(23, 65), (66, 100), (100, 146), (146, 170), (170, 206)]
        ],
        *[
            (113, y, 150, Y)
            for y, Y in [(28, 65), (65, 97), (98, 129), (129, 166), (166, 208)]
        ],
    ],
    84: [
        (0, 29, 41, 82),
        (40, 29, 75, 82),
        (70, 24, 126, 82),
        (15, 100, 55, 146),
        (15, 146, 57, 194),
        (67, 84, 102, 190),
    ],
    89: [
        (21, 39, 65, 68),
        (65, 39, 98, 69),
        (100, 38, 140, 71),
        (20, 69, 65, 100),
        (65, 69, 98, 100),
        (101, 69, 140, 103),
        (20, 101, 65, 131),
        (65, 101, 98, 131),
        (101, 102, 140, 132),
        (20, 132, 65, 165),
        (65, 132, 98, 165),
        (101, 132, 140, 165),
        (19, 168, 65, 200),
        (65, 168, 98, 200),
        (101, 168, 140, 200),
    ],
    91: [
        (20, y, 88, Y)
        for y, Y in [(42, 71), (72, 99), (100, 132), (133, 161), (162, 201)]
    ]
    + [
        (89, y, 155, Y)
        for y, Y in [(42, 72), (72, 100), (100, 132), (133, 162), (163, 201)]
    ],
    94: [
        (x, y, X, Y)
        for y, Y, cols in [
            (48, 68, [(20, 55), (55, 89), (89, 128)]),
            (72, 93, [(34, 68), (68, 101), (101, 139)]),
            (96, 117, [(48, 88), (88, 122)]),
            (120, 140, [(29, 64), (64, 97), (97, 137)]),
            (143, 165, [(45, 79), (79, 114)]),
        ]
        for x, X in cols
    ],
}
# Adjust the two touching silhouettes by retaining only their connected ink in hand-selected regions.
for page, boxes in manual.items():
    try:
        result[page] = [crop(page, b) for b in boxes]
    except ValueError:
        print("manual crop needs review", page)
# Grid cells represent paired challenges, each using one seven-piece set across both figures.
page = 97
result[97] = [
    crop(97, (x, y, X, Y), 640)
    for y, Y in [(123, 193), (203, 273), (284, 323), (369, 434), (447, 518)]
    for x, X in [(53, 121), (130, 200), (210, 280), (289, 365)]
]
result[97][8:12] = [
    crop(97, (x, 286, X, 355), 640)
    for x, X in [(53, 121), (130, 200), (210, 280), (289, 365)]
]
# The narrow gaps on plate 122 run diagonally across each column.
page = 98
im = cv.imread(str(d / "gray-098.png"), 0)
sc = im.shape[0] / 640
rr = []
for r in range(6):
    for j in range(5):
        left = 55 + 61.7 * j
        top = 123 + 62.5 * r
        mask = np.uint8(im < 125)
        poly = np.zeros_like(mask)
        pts = (
            np.array(
                [
                    (left - 1, top - 6),
                    (left + 52, top + 46),
                    (left + 52, top + 106),
                    (left - 1, top + 54),
                ]
            )
            * sc
        )
        cv.fillPoly(poly, [np.int32(pts)], 1)
        mask *= poly
        _, lab, st, _ = cv.connectedComponentsWithStats(mask)
        mask = np.uint8(lab == 1 + np.argmax(st[1:, 4]))
        ys, xs = np.where(mask)
        x, y, X, Y = min(xs), min(ys), max(xs) + 1, max(ys) + 1
        rr.append((x, y, mask[y:Y, x:X]))
result[98] = rr
for start in range(8, 103, 24):
    sheet = Image.new("RGB", (1440, 1000), "white")
    for j, page in enumerate(range(start, min(start + 24, 103))):
        im = Image.open(d / f"gray-{page:03}.png").convert("RGB")
        scale = 235 / im.height
        im = im.resize((round(im.width * scale), 235))
        draw = ImageDraw.Draw(im)
        for k, (x, y, m) in enumerate(result[page], 1):
            h, w = m.shape
            draw.rectangle(
                tuple(round(z * scale) for z in (x, y, x + w, y + h)), outline="red"
            )
            draw.text((x * scale, y * scale), str(k), fill="blue")
        x = j % 8 * 180
        y = j // 8 * 330
        sheet.paste(im, (x, y + 20))
        ImageDraw.Draw(sheet).text((x + 4, y + 2), str(page), fill="black")
    sheet.save(d / f"boxes-{start}.jpg")
with (d / "puzzles.pkl").open("wb") as f:
    pickle.dump(result, f)
