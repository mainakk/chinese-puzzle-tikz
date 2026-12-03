"""Recover exact contacts and algebraic coordinates from candidate layouts."""

import argparse
import json
import math
import pickle
from pathlib import Path
from fractions import Fraction

import cv2 as cv
import numpy as np

from match import polygon_sources
from reconstruct import BASE, ROOT, make_pieces, page_metadata, registration
from workdir import d

SQRT2 = math.sqrt(2)
NORMALS = ((1, 0), (0, 1), (1, 1), (1, -1))
# Each coordinate is a + b*sqrt(2), represented by an integer pair here.
COS = ((1, 0), (0, 0.5), (0, 0), (0, -0.5), (-1, 0), (0, -0.5), (0, 0), (0, 0.5))
SIN = ((0, 0), (0, 0.5), (1, 0), (0, 0.5), (0, 0), (0, -0.5), (-1, 0), (0, -0.5))


def exact_vertices(piece, turn):
    coords = BASE[piece["piece"]].astype(int) * [piece["mirror"], 1]
    c, s = np.array(COS[turn]), np.array(SIN[turn])
    return np.array([[x * c - y * s, x * s + y * c] for x, y in coords])


def numeric(pairs):
    return pairs[..., 0] + SQRT2 * pairs[..., 1]


def rotation(angle):
    theta = np.deg2rad(angle)
    return np.array([[np.cos(theta), np.sin(theta)], [-np.sin(theta), np.cos(theta)]])


def relation(i, j, normal, point_i, point_j):
    row = np.zeros(14, dtype=int)
    row[2 * i : 2 * i + 2] = normal
    row[2 * j : 2 * j + 2] = -np.array(normal)
    rhs = np.array(normal) @ (point_j - point_i)
    return row, rhs


def constraints(vertices, origins):
    relations = []
    approximate = [numeric(v) + p for v, p in zip(vertices, origins)]
    for i, P in enumerate(approximate):
        for j, Q in enumerate(approximate[:i]):
            for a, p in enumerate(P):
                for b, q in enumerate(Q):
                    gap = np.linalg.norm(p - q)
                    if gap < 0.43:
                        for normal in NORMALS[:2]:
                            relations.append(
                                (
                                    gap - 0.07,
                                    relation(
                                        i, j, normal, vertices[i][a], vertices[j][b]
                                    ),
                                )
                            )
            for a, p in enumerate(P):
                for b, q in enumerate(Q):
                    next_q = Q[(b + 1) % len(Q)]
                    edge = next_q - q
                    foot = np.dot(p - q, edge) / np.dot(edge, edge)
                    if not -0.045 <= foot <= 1.045:
                        continue
                    normal = min(
                        NORMALS, key=lambda n: abs(np.dot(n, edge)) / np.linalg.norm(n)
                    )
                    gap = abs(np.dot(p - q, normal)) / np.linalg.norm(normal)
                    if gap < 0.30:
                        relations.append(
                            (
                                gap + 0.03,
                                relation(i, j, normal, vertices[i][a], vertices[j][b]),
                            )
                        )
            for b, q in enumerate(Q):
                for a, p in enumerate(P):
                    edge = P[(a + 1) % len(P)] - p
                    foot = np.dot(q - p, edge) / np.dot(edge, edge)
                    if not -0.045 <= foot <= 1.045:
                        continue
                    normal = min(
                        NORMALS, key=lambda n: abs(np.dot(n, edge)) / np.linalg.norm(n)
                    )
                    gap = abs(np.dot(q - p, normal)) / np.linalg.norm(normal)
                    if gap < 0.30:
                        relations.append(
                            (
                                gap + 0.03,
                                relation(i, j, normal, vertices[i][a], vertices[j][b]),
                            )
                        )
    return relations


def solve_rational(matrix, rhs):
    columns = len(matrix)
    m = [
        [Fraction(float(v)) for v in list(row) + list(b)] for row, b in zip(matrix, rhs)
    ]
    for c in range(columns):
        pivot = next(i for i in range(c, columns) if m[i][c])
        m[c], m[pivot] = m[pivot], m[c]
        divisor = m[c][c]
        m[c] = [v / divisor for v in m[c]]
        for i in range(columns):
            if i == c or not m[i][c]:
                continue
            factor = m[i][c]
            m[i] = [a - factor * b for a, b in zip(m[i], m[c])]
    return np.array([row[-2:] for row in m], dtype=object).reshape(7, 2, 2)


def sign(pair):
    a, b = pair
    if not a:
        return int(b > 0) - int(b < 0)
    if not b or (a > 0) == (b > 0):
        return int(a > 0) - int(a < 0)
    if a * a > 2 * b * b:
        return int(a > 0) - int(a < 0)
    return int(b > 0) - int(b < 0)


def extrema(points):
    low = high = points[0]
    for candidate in points[1:]:
        if sign(candidate - low) < 0:
            low = candidate
        if sign(candidate - high) > 0:
            high = candidate
    return low, high


def geometry_is_exact(polygons, require_connected=True):
    """Check every separating-axis projection in Q(sqrt(2))."""
    touches = [set() for _ in polygons]
    for i, p in enumerate(polygons):
        for j, q in enumerate(polygons[:i]):
            separated = False
            gap = False
            for normal in NORMALS:
                a = p[:, 0, :] * normal[0] + p[:, 1, :] * normal[1]
                b = q[:, 0, :] * normal[0] + q[:, 1, :] * normal[1]
                w, x = extrema(a)
                y, z = extrema(b)
                left, right = sign(y - x), sign(w - z)
                separated |= max(left, right) >= 0
                gap |= max(left, right) > 0
            if not separated:
                return False
            if not gap:
                touches[i].add(j)
                touches[j].add(i)
    if not require_connected:
        return True
    connected = {0}
    while True:
        expanded = connected.union(*(touches[i] for i in connected))
        if expanded == connected:
            return len(connected) == len(polygons)
        connected = expanded


def exactify(layout, mask):
    pieces = layout["pieces"]
    angles = np.array([p["rotation"] for p in pieces])
    common = np.angle(np.sum(np.exp(1j * np.deg2rad(angles * 8))), deg=True) / 8
    turns = np.round((angles - common) / 45).astype(int)
    if np.max(abs(angles - common - turns * 45)) > 10:
        return None
    turns %= 8
    vertices = [exact_vertices(p, t) for p, t in zip(pieces, turns)]
    rational_vertices = [np.vectorize(Fraction, otypes=[object])(v) for v in vertices]
    measured = np.array([[p["x"], p["y"]] for p in pieces]) @ rotation(-common)
    measured -= measured[0]
    relations = constraints(vertices, measured)
    if not relations:
        return None
    rows = np.array([item[1][0] for item in relations])
    rhs = np.array([item[1][1] for item in relations])
    priority = np.array([item[0] for item in relations])
    anchor = np.eye(14, dtype=int)[:2]
    best = None
    rng = np.random.default_rng(491)
    for trial in range(13):
        basis = anchor.astype(float)
        pivots = [0, 1]
        selected = []
        order = np.argsort(
            priority
            if trial == 0
            else priority + rng.uniform(-0.055, 0.055, len(priority))
        )
        for i in order:
            row = rows[i].astype(float)
            for pivot, other in zip(pivots, basis):
                row -= row[pivot] * other
            nonzero = np.flatnonzero(abs(row) > 1e-8)
            if not len(nonzero):
                continue
            pivot = nonzero[0]
            basis = np.vstack([basis, row / row[pivot]])
            pivots.append(pivot)
            selected.append(i)
            if len(selected) == 12:
                break
        if len(selected) != 12:
            continue
        A = np.vstack([anchor, rows[selected]])
        B = np.vstack([np.zeros((2, 2)), rhs[selected]])
        predicted = np.linalg.solve(A, B)
        if np.max(abs(numeric(predicted).reshape(7, 2) - measured)) > 0.37:
            continue
        exact = solve_rational(A, B)
        polygons = [v + xy for v, xy in zip(rational_vertices, exact)]
        if not geometry_is_exact(polygons):
            continue
        raster_polygons = [
            numeric(np.asarray(p, dtype=float)) * [1, -1] for p in polygons
        ]
        h, w = mask.shape
        target = cv.resize(
            mask,
            (max(1, round(w * 105 / max(h, w))), max(1, round(h * 105 / max(h, w)))),
            interpolation=cv.INTER_NEAREST,
        )
        score, _ = registration(raster_polygons, target)
        if score < 0.90 or best is not None and score <= best["overlap"]:
            continue
        best = {
            "overlap": round(score, 4),
            "display_rotation": round(float(common), 5),
            "pieces": [
                {
                    "piece": p["piece"],
                    "turns": int(t),
                    "mirror": p["mirror"],
                    "x": [str(n) for n in xy[0]],
                    "y": [str(n) for n in xy[1]],
                }
                for p, t, xy in zip(pieces, turns, exact)
            ],
        }
        if score >= 0.96:
            break
    return best


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "puzzles.json")
    args = parser.parse_args()
    entries = json.loads(args.data.read_text(encoding="utf8"))
    with (d / "all-puzzles.pkl").open("rb") as stream:
        inventory = pickle.load(stream)
    with (d / "matches.pkl").open("rb") as stream:
        _, ids, _, matches = pickle.load(stream)
    shortlists = {
        (*page_metadata(key)[:2], i): c
        for (key, i, _, _), c in zip(ids, matches, strict=True)
    }
    masks = {
        (*page_metadata(page)[:2], i): m
        for page, figures in inventory.items()
        for i, (_, _, m) in enumerate(figures, 1)
    }
    count = 0
    added = 0
    for entry in entries:
        if entry["section"] == "paired challenge":
            continue
        key = entry["pdf_page"], entry["printed_page"], entry["figure"]
        mask = masks[key]
        if "layout" in entry:
            entry["layout"].pop("exact", None)
            exact = exactify(entry["layout"], mask)
            if exact is not None:
                entry["layout"]["exact"] = exact
                count += 1
                continue
        for initial, source, name, _ in shortlists[key]:
            polys = polygon_sources.get((source, name))
            if polys is None or initial < 0.84:
                continue
            h, w = mask.shape
            target = cv.resize(
                mask,
                (
                    max(1, round(w * 105 / max(h, w))),
                    max(1, round(h * 105 / max(h, w))),
                ),
                interpolation=cv.INTER_NEAREST,
            )
            score, aligned = registration(polys, target)
            if score < 0.886:
                continue
            fitted = make_pieces(aligned)
            if fitted is None:
                continue
            scale, parts = fitted
            candidate = {
                "source": source,
                "id": name,
                "overlap": round(score, 4),
                "pieces": [
                    {
                        "piece": k,
                        "rotation": float(a),
                        "x": p.real / scale,
                        "y": p.imag / scale,
                        "mirror": m,
                    }
                    for k, a, p, m in parts
                ],
            }
            exact = exactify(candidate, mask)
            if exact is None:
                continue
            added += "layout" not in entry
            candidate["exact"] = exact
            entry["layout"] = candidate
            count += 1
            break
    args.data.write_text(json.dumps(entries, indent=1) + "\n", encoding="utf8")
    print(
        f"{count} layouts verified as exact connected assemblies, {added} newly resolved."
    )


if __name__ == "__main__":
    main()
