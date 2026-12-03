"""Recover editable TangramTikz placements, retaining a vector trace for each entry."""

import json
import pickle
from pathlib import Path

import cv2 as cv
import numpy as np

from match import polygon_sources, render, tilt
from workdir import d

ROOT = Path(__file__).resolve().parents[1]
BASE = {
    "TangBigTri": [[0, 0], [2, 0], [2, 2]],
    "TangMedTri": [[0, 0], [1, 1], [2, 0]],
    "TangSmalTri": [[0, 0], [1, 0], [1, 1]],
    "TangSqua": [[0, 0], [1, 0], [1, 1], [0, 1]],
    "TangPara": [[0, 0], [1, 0], [2, 1], [1, 1]],
}
BASE = {k: np.array(v, dtype=float) for k, v in BASE.items()}
COUNTS = (
    ["TangSmalTri"] * 2 + ["TangBigTri"] * 2 + ["TangMedTri", "TangSqua", "TangPara"]
)


def polygon_area(p):
    return abs(cv.contourArea(np.float32(p)))


def complex_points(p):
    return p[:, 0] + 1j * p[:, 1]


def fit_piece(kind, target):
    base = complex_points(BASE[kind])
    best = None
    for mirror in (1, -1) if kind == "TangPara" else (1,):
        local = base.real * mirror + 1j * base.imag
        centered = local - local.mean()
        for reverse in (target, target[::-1]):
            for shift in range(len(target)):
                p = np.roll(reverse, shift)
                multiplier = np.vdot(centered, p - p.mean()) / np.vdot(
                    centered, centered
                )
                offset = p.mean() - multiplier * local.mean()
                error = np.sqrt(
                    np.mean(abs(local * multiplier + offset - p) ** 2)
                ) / max(1e-12, abs(multiplier))
                if best is None or error < best[0]:
                    best = (error, multiplier, offset, mirror)
    return best


def make_pieces(polygons):
    # Work in TikZ coordinates with a positive upward y axis.
    p = [q * [1, -1] for q in polygons]
    triangles = sorted((q for q in p if len(q) == 3), key=polygon_area)
    quadrilaterals = [q for q in p if len(q) == 4]
    if len(triangles) != 5 or len(quadrilaterals) != 2:
        return None
    square, para = sorted(
        quadrilaterals, key=lambda q: fit_piece("TangSqua", complex_points(q))[0]
    )
    ordered = triangles[:2] + triangles[3:] + [triangles[2], square, para]
    fits = [fit_piece(kind, complex_points(q)) for kind, q in zip(COUNTS, ordered)]
    scale = np.median([abs(f[1]) for f in fits])
    if any(f[0] > 0.10 or abs(abs(f[1]) / scale - 1) > 0.13 for f in fits):
        return None
    return scale, [
        (kind, np.angle(multiplier, deg=True), offset, mirror)
        for kind, (_, multiplier, offset, mirror) in zip(COUNTS, fits)
    ]


def materialize(pieces):
    result = []
    for kind, angle, offset, mirror in pieces:
        p = BASE[kind] * [mirror, 1]
        q = complex_points(p) * np.exp(1j * np.deg2rad(angle)) + offset
        result.append(np.column_stack((q.real, -q.imag)))
    return result


def orient(polygons, angle, reflect):
    rotation = np.exp(1j * np.deg2rad(angle))
    transformed = []
    for p in polygons:
        q = complex_points(p * [reflect, 1]) * rotation
        transformed.append(np.column_stack((q.real, q.imag)))
    return transformed


def place(polygons, target, offset=(0, 0), factor=1):
    p = np.concatenate(polygons)
    minimum, maximum = p.min(0), p.max(0)
    h, w = target.shape
    scale = factor * max(h - 1, w - 1) / max(maximum - minimum)
    translation = (np.array([w - 1, h - 1]) - (minimum + maximum) * scale) / 2
    return [q * scale + translation + offset for q in polygons]


def similarity(polygons, target):
    union = np.zeros_like(target)
    for p in polygons:
        cv.fillPoly(union, [np.round(p * 16).astype(np.int32)], 1, shift=4)
    intersection = np.count_nonzero(union & target)
    return intersection / max(1, np.count_nonzero(union | target))


def registration(polygons, target):
    ranked = []
    for reflection in (1, -1):
        native = tilt(render(orient(polygons, 0, reflection)))
        destination = tilt(target)
        for turn in range(8):
            angle = destination - native + turn * 45
            q = orient(polygons, angle, reflection)
            ranked.append((similarity(place(q, target), target), angle, reflection))
    _, angle, reflection = max(ranked)
    best = (0, None)
    for delta in (-3, -1.5, 0, 1.5, 3):
        p = orient(polygons, angle + delta, reflection)
        for scale in (0.97, 1, 1.03):
            for x, y in ((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)):
                q = place(p, target, (x, y), scale)
                score = similarity(q, target)
                if score > best[0]:
                    best = score, q
    return best


def inferred_components(mask):
    _, labels, stats, _ = cv.connectedComponentsWithStats(mask)
    components = []
    for idx, stat in enumerate(stats[1:], 1):
        if stat[4] < 0.033 * mask.sum():
            continue
        contours, _ = cv.findContours(
            np.uint8(labels == idx), cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE
        )
        contour = max(contours, key=cv.contourArea)
        polygon = cv.approxPolyDP(contour, cv.arcLength(contour, True) * 0.025, True)
        components.append(polygon[:, 0, :].astype(float))
    return components if len(components) == 7 else None


def max_overlap(polygons):
    largest = 0
    for i, p in enumerate(polygons):
        for q in polygons[:i]:
            area, _ = cv.intersectConvexConvex(np.float32(p), np.float32(q))
            largest = max(largest, area / min(polygon_area(p), polygon_area(q)))
    return largest


def solve(mask, candidates):
    h, w = mask.shape
    preview = cv.resize(
        mask,
        (max(1, round(w * 100 / max(h, w))), max(1, round(h * 100 / max(h, w)))),
        interpolation=cv.INTER_NEAREST,
    )
    preview = np.pad(preview, 5)
    # Use the unpadded dimensions for candidate registration, then score the padded canvas.
    target = preview[5:-5, 5:-5].copy()
    proposals = []
    direct = inferred_components(target)
    if direct:
        proposals.append(("Scan components", "", direct))
    for _, source, name, _ in candidates:
        polygons = polygon_sources.get((source, name))
        if polygons is not None:
            overlap, aligned = registration(polygons, target)
            if overlap >= 0.86:
                proposals.append((source, name, aligned))
    valid = []
    for source, name, polygons in proposals:
        fitted = make_pieces(polygons)
        if fitted is None:
            continue
        scale, pieces = fitted
        standardized = materialize(
            [(kind, a, pos / scale, m) for kind, a, pos, m in pieces]
        )
        overlap = similarity([p * scale + 5 for p in standardized], preview)
        interpenetration = max_overlap(standardized)
        if overlap < 0.91 or interpenetration > 0.025:
            continue
        p = np.concatenate(standardized)
        minimum = p[:, 0].min() - 1j * p[:, 1].max()
        placements = []
        for kind, a, pos, mirror in pieces:
            offset = pos / scale - minimum
            placements.append(
                {
                    "piece": kind,
                    "x": round(offset.real, 5),
                    "y": round(offset.imag, 5),
                    "rotation": round(float(a), 5),
                    "mirror": mirror,
                }
            )
        valid.append((overlap, source, name, placements))
    return max(valid, key=lambda v: v[0]) if valid else None


def trace(mask):
    h, w = mask.shape
    scale = 8 / max(h, w)
    contours, _ = cv.findContours(mask, cv.RETR_LIST, cv.CHAIN_APPROX_SIMPLE)
    paths = []
    for contour in contours:
        if cv.contourArea(contour) < 5:
            continue
        polygon = cv.approxPolyDP(contour, max(0.8, max(h, w) * 0.004), True)[:, 0, :]
        if len(polygon) >= 3:
            paths.append(
                [
                    [round(float(x * scale), 4), round(float((h - 1 - y) * scale), 4)]
                    for x, y in polygon
                ]
            )
    return paths


def page_metadata(page):
    if isinstance(page, tuple):
        number, printed = page
        return (
            number,
            printed.replace("–", "-"),
            "example" if number == 7 else "answer key",
        )
    printed = {8: 12, 9: 15, 10: 16, 11: 19}.get(
        page, page + 8 if page <= 86 else page + 24
    )
    return page, str(printed), "paired challenge" if page == 97 else "puzzle plate"


def main():
    with (d / "matches.pkl").open("rb") as f:
        _, ids, _, matches = pickle.load(f)
    with (d / "all-puzzles.pkl").open("rb") as f:
        puzzles = pickle.load(f)
    result = []
    for (page, index, x, y), candidates in zip(ids, matches, strict=True):
        cx, cy, mask = puzzles[page][index - 1]
        assert (cx, cy) == (x, y)
        pdf_page, printed, section = page_metadata(page)
        entry = {
            "pdf_page": pdf_page,
            "printed_page": printed,
            "figure": index,
            "section": section,
            "outline": trace(mask),
        }
        if section != "paired challenge":
            placement = solve(mask, candidates)
            if placement:
                score, source, name, pieces = placement
                entry["layout"] = {
                    "source": source,
                    "id": name,
                    "overlap": round(score, 4),
                    "pieces": pieces,
                }
        result.append(entry)
    result.sort(key=lambda r: (int(r["printed_page"].split("-")[0]), r["figure"]))
    (ROOT / "data" / "puzzles.json").write_text(
        json.dumps(result, indent=1) + "\n", encoding="utf8"
    )
    print(
        f"{len(result)} vector outlines, {sum('layout' in r for r in result)} seven-piece layouts"
    )


if __name__ == "__main__":
    main()
