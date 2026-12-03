import cv2 as cv
import numpy as np
from pathlib import Path
import re, xml.etree.ElementTree as ET, pickle, math
from workdir import d

cv.setNumThreads(2)
sources = []
polygon_sources = {}


def render(polys):
    p = np.concatenate(polys)
    offset = p.min(0)
    scale = 300 / max(np.ptp(p, axis=0))
    im = np.zeros(
        tuple(np.ceil(np.ptp(p, axis=0) * scale + 5).astype(int)[::-1]), np.uint8
    )
    for poly in polys:
        cv.fillPoly(im, [np.round((poly - offset) * scale + 2).astype(np.int32)], 1)
    return im


for f in sorted((d / "kilogram/dataset/tangrams-svg").glob("*.svg")):
    polys = []
    for e in ET.parse(f).getroot().iter():
        if not e.tag.endswith("polygon"):
            continue
        p = np.array(
            re.findall(
                r"[-+]?(?:\d*\.\d+|\d+)(?:e[-+]?\d+)?", e.attrib["points"], re.I
            ),
            float,
        ).reshape(-1, 2)
        t = e.get("transform")
        if t:
            a, b, c, j, x, y = map(
                float, re.findall(r"[-+]?(?:\d*\.\d+|\d+)(?:e[-+]?\d+)?", t, re.I)
            )
            p = p @ np.array([[a, b], [c, j]]) + [x, y]
        polys.append(p)
    if len(polys) == 7:
        sources.append(("KiloGram", f.stem, render(polys)))
        polygon_sources["KiloGram", f.stem] = polys
    else:
        print("skip", f.name, len(polys))
root = d / "glpeces-5.2"
defs = [
    list(map(float, s.split(";")))
    for s in re.findall(
        r'dades.append\("([\d.;eE+-]+)"\);',
        (root / "scr/peca.cpp").read_text(encoding="utf8", errors="replace"),
    )[:5]
]
lines = (root / "fig/t7.fig").read_text(encoding="utf8", errors="replace").splitlines()
for i in range(0, len(lines) - 2, 3):
    name = lines[i]
    fields = list(map(float, lines[i + 1].split()))
    if len(fields) != 36:
        continue
    polys = []
    for kind, x, y, ang, flip in np.array(fields[1:]).reshape(-1, 5):
        p = defs[int(kind) - 1]
        n = int(p[6])
        t = np.array(p[7 + n : 7 + 2 * n]) + ang
        if flip:
            t = np.pi - t
        r = fields[0] * np.array(p[7 : 7 + n])
        polys.append(np.column_stack([r * np.cos(t) + x, r * np.sin(t) + y]))
    sources.append(("Peces", name, render(polys)))
    polygon_sources["Peces", name] = polys
print("sources", len(sources), flush=True)
N = 48


def norm(im):
    ys, xs = np.nonzero(im)
    im = im[min(ys) : max(ys) + 1, min(xs) : max(xs) + 1]
    h, w = im.shape
    s = (N - 6) / max(h, w)
    u = cv.resize(
        im.astype("float32"),
        (max(1, round(w * s)), max(1, round(h * s))),
        interpolation=cv.INTER_AREA,
    )
    h, w = u.shape
    out = np.zeros((N, N), np.float32)
    y = (N - h) // 2
    x = (N - w) // 2
    out[y : y + h, x : x + w] = u
    return out


def rotate(im, a):
    if abs(a) < 0.001:
        return im
    h, w = im.shape
    s = int(np.hypot(h, w) + 6)
    m = cv.getRotationMatrix2D((w / 2, h / 2), a, 1)
    m[:, 2] += [(s - w) / 2, (s - h) / 2]
    return cv.warpAffine(im, m, (s, s), flags=cv.INTER_NEAREST)


def tilt(im):
    contours, _ = cv.findContours(im, cv.RETR_LIST, cv.CHAIN_APPROX_SIMPLE)
    v = 0j
    for c in contours:
        p = cv.approxPolyDP(c, max(1.3, max(im.shape) * 0.009), True)[:, 0, :]
        q = np.roll(p, -1, axis=0) - p
        z = q[:, 0] + 1j * q[:, 1]
        l = np.abs(z)
        ok = l > max(im.shape) * 0.055
        if ok.any():
            v += np.sum(l[ok] ** 1.5 * (z[ok] / l[ok]) ** 8)
    return np.angle(v) * 180 / (8 * np.pi)


def feature(m):
    return cv.resize(
        cv.GaussianBlur(m, (5, 5), 1), (16, 16), interpolation=cv.INTER_AREA
    ).ravel()


def main():
    raw = []
    for _, _, im in sources:
        a = tilt(im)
        if max(im.shape) > 100:
            im = cv.resize(
                im,
                None,
                fx=100 / max(im.shape),
                fy=100 / max(im.shape),
                interpolation=cv.INTER_NEAREST,
            )
        first = [norm(rotate(im, a + k * 45)) for k in range(4)]
        for m in first:
            raw.extend([m, np.rot90(m, 2), np.fliplr(m), np.flipud(m)])
    raw = np.array(raw, dtype=np.float32)
    features = np.array([feature(m) for m in raw])
    fsize = features.sum(axis=1)
    with (d / "all-puzzles.pkl").open("rb") as f:
        puzzles = pickle.load(f)
    ids = []
    qm = []
    for page, entries in puzzles.items():
        for k, (x, y, m) in enumerate(entries, 1):
            ids.append((page, k, int(x), int(y)))
            qm.append(norm(rotate(m, tilt(m))))
    Q = np.array([feature(m) for m in qm])
    results = []
    for start in range(0, len(Q), 32):
        q = Q[start : start + 32]
        dot = q @ features.T
        score = dot / (q.sum(axis=1)[:, None] + fsize[None, :] - dot)
        for j, row in enumerate(score):
            ix = np.argpartition(row, -80)[-80:]
            target = qm[start + j]
            by = {}
            for n in ix:
                src = n // 16
                b = raw[n]
                best = -1
                bestb = b
                for dx in (-1, 0, 1):
                    for dy in (-1, 0, 1):
                        v = np.roll(b, (dy, dx), (0, 1))
                        common = np.minimum(v, target).sum()
                        overlap = common / np.maximum(v, target).sum()
                        if overlap > best:
                            best = overlap
                            bestb = v
                if src not in by or best > by[src][0]:
                    by[src] = (best, bestb)
            candidates = sorted(
                [(s, *sources[i][:2], m) for i, (s, m) in by.items()],
                key=lambda r: -r[0],
            )
            results.append(candidates[:3])
        print("scored", len(results), flush=True)
    with (d / "matches.pkl").open("wb") as f:
        pickle.dump((sources and [(a, b) for a, b, _ in sources], ids, qm, results), f)


if __name__ == "__main__":
    main()
