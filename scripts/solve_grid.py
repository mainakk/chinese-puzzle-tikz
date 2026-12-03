"""Solve silhouettes that can be reconstructed on a rational tangram grid."""

import argparse
import json
import pickle
from pathlib import Path

import cv2 as cv
import numpy as np

from exactify_layouts import exact_vertices, rotation
from reconstruct import BASE, ROOT, page_metadata, registration
from match import tilt
from workdir import d

KINDS = list(BASE)
INVENTORY = (2, 1, 2, 1, 1)
# Four atomic triangles per grid cell. Their centroids use sixths of a cell.
SAMPLES = np.array([(3, 1), (5, 3), (3, 5), (1, 3)])


def signed_area2(p):
    q = np.roll(p, -1, axis=0)
    return int(np.sum(p[:, 0] * q[:, 1] - p[:, 1] * q[:, 0]))


def grid_outline(mask, angle, subdivisions):
    contours, _ = cv.findContours(mask, cv.RETR_LIST, cv.CHAIN_APPROX_SIMPLE)
    outlines = []
    for contour in contours:
        if cv.contourArea(contour) < mask.sum() * 0.018:
            continue
        polygon = cv.approxPolyDP(contour, max(1, max(mask.shape) * 0.008), True)[
            :, 0, :
        ]
        if len(polygon) < 3:
            continue
        outlines.append(polygon * [1, -1] @ rotation(-angle))
    if not outlines:
        return
    area = abs(sum(cv.contourArea(np.float32(p), oriented=True) for p in outlines))
    if area < 1:
        return
    for factor in (1, 0.985, 1.015, 0.97, 1.03, 0.95, 1.05):
        scale = subdivisions * np.sqrt(8 / area) * factor
        polygons = [p * scale for p in outlines]
        all_points = np.concatenate(polygons)
        # Fit a common grid phase separately in x and y.
        phase = np.angle(np.sum(np.exp(2j * np.pi * all_points), axis=0)) / (2 * np.pi)
        aligned = all_points - phase
        nodes = np.round(aligned).astype(int)
        if np.max(abs(aligned - nodes)) > 0.36 or np.mean(abs(aligned - nodes)) > 0.16:
            continue
        offset = nodes.min(axis=0)
        rounded = [np.round(p - phase).astype(int) - offset for p in polygons]
        legal = True
        for poly in rounded:
            edges = np.roll(poly, -1, axis=0) - poly
            a, b = np.abs(edges).T
            if not np.all((a == 0) | (b == 0) | (a == b)):
                legal = False
                break
        if legal and abs(sum(signed_area2(p) for p in rounded)) == 16 * subdivisions**2:
            yield rounded


def raster_atoms(polys, width, height):
    yy, xx = np.mgrid[:height, :width]
    samples = np.stack((xx, yy), axis=-1)[:, :, None, :] * 6 + SAMPLES
    samples = samples.reshape(-1, 2)
    inside = np.zeros(len(samples), dtype=bool)
    x, y = samples.T
    for p in polys:
        for start, end in zip(p, np.roll(p, -1, axis=0)):
            ax, ay = start * 6
            bx, by = end * 6
            if ay == by:
                continue
            if ay > by:
                ax, ay, bx, by = bx, by, ax, ay
            crossing = (
                (y >= ay) & (y < by) & ((x - ax) * (by - ay) < (bx - ax) * (y - ay))
            )
            inside ^= crossing
    return sum(1 << int(i) for i in np.flatnonzero(inside))


def placements(target, width, height, subdivisions):
    poses = []
    for kind, name in enumerate(KINDS):
        seen = set()
        for turns in (0, 2, 4, 6):
            for mirror in (1, -1) if name == "TangPara" else (1,):
                points = (
                    exact_vertices({"piece": name, "mirror": mirror}, turns)[
                        :, :, 0
                    ].astype(int)
                    * subdivisions
                )
                pivot = points.min(axis=0)
                points -= pivot
                key = tuple(sorted(map(tuple, points)))
                if key in seen:
                    continue
                seen.add(key)
                w, h = points.max(axis=0)
                local = raster_atoms([points], width, h)
                for y in range(height - h + 1):
                    row = local << (4 * width * y)
                    for x in range(width - w + 1):
                        positions = row << (4 * x)
                        if positions & target == positions:
                            poses.append(
                                (
                                    positions,
                                    kind,
                                    turns,
                                    mirror,
                                    x - pivot[0],
                                    y - pivot[1],
                                )
                            )
    return poses


def cover(target, poses):
    by_site = {}
    for pose in poses:
        bits = pose[0]
        while bits:
            bit = bits & -bits
            bits ^= bit
            by_site.setdefault(bit, []).append(pose)
    memo = set()
    count = list(INVENTORY)

    def visit(remaining):
        if not remaining:
            return []
        state = (remaining, tuple(count))
        if state in memo or len(memo) > 30000:
            return None
        memo.add(state)
        domains = None
        scan = remaining
        while scan:
            bit = scan & -scan
            scan ^= bit
            options = [
                pose
                for pose in by_site.get(bit, ())
                if count[pose[1]] and pose[0] & remaining == pose[0]
            ]
            if not options:
                return None
            if domains is None or len(options) < len(domains):
                domains = options
                if len(domains) == 1:
                    break
        for pose in domains:
            count[pose[1]] -= 1
            suffix = visit(remaining ^ pose[0])
            count[pose[1]] += 1
            if suffix is not None:
                return [pose] + suffix
        return None

    return visit(target)


def solve(mask, subdivisions):
    base = -tilt(mask)
    h, w = mask.shape
    preview = cv.resize(
        mask,
        (max(1, round(105 * w / max(h, w))), max(1, round(105 * h / max(h, w)))),
        interpolation=cv.INTER_NEAREST,
    )
    for angle in (base, base + 45):
        visited = set()
        for contours in grid_outline(mask, angle, subdivisions):
            key = tuple(tuple(map(tuple, p)) for p in contours)
            if key in visited:
                continue
            visited.add(key)
            w, h = map(int, np.concatenate(contours).max(0))
            if max(w, h) > 40 or not w or not h:
                continue
            target = raster_atoms(contours, w, h)
            if target.bit_count() != 32 * subdivisions**2:
                continue
            found = cover(target, placements(target, w, h, subdivisions))
            if found is None or len(found) != 7:
                continue
            exact = []
            rough = []
            polys = []
            for _, kind, turns, mirror, x, y in found:
                name = KINDS[kind]
                x, y = int(x), int(y)
                piece = {"piece": name, "mirror": mirror}
                p = exact_vertices(piece, turns)[:, :, 0] + [
                    x / subdivisions,
                    y / subdivisions,
                ]
                polys.append(p * [1, -1])
                exact.append(
                    dict(
                        piece,
                        turns=turns,
                        x=[f"{x}/{subdivisions}", "0"],
                        y=[f"{y}/{subdivisions}", "0"],
                    )
                )
                xy = np.array([x / subdivisions, y / subdivisions]) @ rotation(angle)
                rough.append(
                    dict(
                        piece,
                        x=float(xy[0]),
                        y=float(xy[1]),
                        rotation=float(45 * turns + angle),
                    )
                )
            score, _ = registration(polys, preview)
            if score < 0.91:
                continue
            return {
                "source": "Exact cover of the scanned outline",
                "id": f"1/{subdivisions}-unit grid",
                "overlap": round(score, 4),
                "pieces": rough,
                "exact": {
                    "overlap": round(score, 4),
                    "display_rotation": round(float(angle), 5),
                    "pieces": exact,
                },
            }
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "puzzles.json")
    args = parser.parse_args()
    entries = json.loads(args.data.read_text(encoding="utf8"))
    with (d / "all-puzzles.pkl").open("rb") as stream:
        inventory = pickle.load(stream)
    masks = {
        (*page_metadata(page)[:2], i): m
        for page, figures in inventory.items()
        for i, (_, _, m) in enumerate(figures, 1)
    }
    added = 0
    new = 0
    for entry in entries:
        if "exact" in entry.get("layout", {}):
            continue
        key = entry["pdf_page"], entry["printed_page"], entry["figure"]
        solution = solve(masks[key], 2) or solve(masks[key], 4)
        if solution:
            new += "layout" not in entry
            entry["layout"] = solution
            added += 1
    args.data.write_text(json.dumps(entries, indent=1) + "\n", encoding="utf8")
    print(f"{added} exact covers of silhouettes, {new} with no previous piece layout.")


if __name__ == "__main__":
    main()
