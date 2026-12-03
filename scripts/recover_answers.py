"""Recover piece positions from the white seams in the scanned answer key."""

import json
import pickle
from itertools import combinations

import cv2 as cv
import numpy as np
from scipy.optimize import linear_sum_assignment

from answer_regions import DETAIL_ROWS, KEY_ROWS, boxes_for
from match import norm, rotate, tilt
from reconstruct import (
    BASE,
    COUNTS,
    ROOT,
    complex_points,
    fit_piece,
    materialize,
    max_overlap,
    page_metadata,
    polygon_area,
    similarity,
)
from workdir import d


def shape_feature(mask):
    tile = norm(rotate(mask, tilt(mask)))
    return cv.GaussianBlur(tile, (5, 5), 1)


def feature_overlap(a, b):
    return float(np.minimum(a, b).sum() / np.maximum(a, b).sum())


def read_key_variants(gray, detail=False):
    # Faint or interrupted seams can separate at different dark-ink thresholds.
    for threshold in (75, 100, 125, 150, 175):
        ink = np.uint8(gray < threshold)
        sides = (1, 2, 4, 6) if detail and max(gray.shape) > 120 else (1, 2, 3)
        for side in sides:
            cut = cv.erode(ink, np.ones((side, side), np.uint8)) if side > 1 else ink
            _, labels, stats, _ = cv.connectedComponentsWithStats(cut, connectivity=4)
            keep = np.flatnonzero(stats[1:, 4] > max(6, ink.sum() * 0.027)) + 1
            if len(keep) != 7:
                continue
            components = []
            for index in keep:
                component = np.uint8(labels == index)
                contours, _ = cv.findContours(
                    component, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE
                )
                components.append(
                    (component, cv.convexHull(max(contours, key=cv.contourArea)))
                )
            yield cut, components


def fit_components(components):
    nominal_scale = np.sqrt(sum(polygon_area(c) for _, c in components) / 8)
    if nominal_scale < 3:
        return None
    choices = []
    for component, contour in components:
        vertices = cv.approxPolyDP(
            contour, max(0.6, cv.arcLength(contour, True) * 0.022), True
        )[:, 0, :]
        vertices = complex_points(vertices * [1, -1])
        options = {}
        for kind in dict.fromkeys(COUNTS):
            n = len(BASE[kind])
            best = (1.0, None)
            for subset in combinations(vertices, n):
                error, mult, pos, mirror = fit_piece(kind, np.array(subset))
                if error > 0.19 or not 0.62 < abs(mult) / nominal_scale < 1.45:
                    continue
                angle = np.angle(mult, deg=True)
                polys = materialize([(kind, angle, pos / abs(mult), mirror)])
                overlap = similarity([polys[0] * abs(mult)], component)
                if overlap < 0.65:
                    continue
                cost = 1 - overlap + 0.32 * abs(np.log(abs(mult) / nominal_scale))
                center = pos + mult * complex_points(BASE[kind] * [mirror, 1]).mean()
                if cost < best[0]:
                    best = cost, (kind, angle, center, mirror, abs(mult), overlap)
            options[kind] = best
        choices.append(options)
    cost = np.array([[row[k][0] for k in COUNTS] for row in choices])
    rows, columns = linear_sum_assignment(cost)
    fits = [choices[i][COUNTS[j]][1] for i, j in zip(rows, columns)]
    if any(p is None for p in fits):
        return None
    if np.mean([p[-1] for p in fits]) < 0.79:
        return None
    return fits


def fit_key(gray, detail=False):
    reference = np.uint8(gray < 135)
    best = None
    for _, components in read_key_variants(gray, detail):
        fits = fit_components(components)
        if fits is None:
            continue
        median_scale = np.median([p[-2] for p in fits])
        for relative_scale in (0.89, 0.93, 0.97, 1, 1.03):
            scale = median_scale * relative_scale
            common = []
            for kind, angle, center, mirror, _, _ in fits:
                local_center = complex_points(BASE[kind] * [mirror, 1]).mean()
                pos = center / scale - local_center * np.exp(1j * np.deg2rad(angle))
                common.append((kind, angle, pos, mirror))
            polygons = materialize(common)
            overlap = similarity([p * scale for p in polygons], reference)
            if overlap < 0.77 or max_overlap(polygons) > 0.025:
                continue
            if best is not None and overlap <= best[0]:
                continue
            extent = np.concatenate(polygons)
            origin = extent[:, 0].min() - 1j * extent[:, 1].max()
            data = []
            for kind, angle, offset, mirror in common:
                coord = offset - origin
                data.append(
                    {
                        "piece": kind,
                        "x": round(coord.real, 5),
                        "y": round(coord.imag, 5),
                        "rotation": round(float(angle), 5),
                        "mirror": mirror,
                    }
                )
            best = overlap, data
    return best


def grey(page, detail=False):
    prefix = "detail" if detail else "gray"
    return cv.imread(str(d / f"{prefix}-{page:03}.png"), 0)


def layout(page, region, fit):
    score, pieces = fit
    return {
        "source": "Printed answer key",
        "id": f"PDF p. {page}, {region}",
        "answer_pdf_page": page,
        "overlap": round(score, 4),
        "pieces": pieces,
    }


def main():
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--detail", action="store_true")
    parser.add_argument(
        "--pages",
        nargs="+",
        type=int,
        help="Limit recovery to these answer-key PDF pages",
    )
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "puzzles.json")
    args = parser.parse_args()
    path = args.data
    entries = json.loads(path.read_text(encoding="utf8"))
    index = {(e["pdf_page"], e["printed_page"], e["figure"]): e for e in entries}
    with (d / "all-puzzles.pkl").open("rb") as stream:
        puzzles = pickle.load(stream)
    inventory = {}
    for key, figures in puzzles.items():
        page, printed, section = page_metadata(key)
        inventory[printed] = key
    added = 0
    traced = 0
    for printed, key in inventory.items():
        if (
            not isinstance(key, tuple)
            or key[0] == 7
            or (args.pages and key[0] not in args.pages)
        ):
            continue
        im = grey(key[0], args.detail)
        factor = im.shape[0] / grey(key[0]).shape[0]
        for order, (x, y, mask) in enumerate(puzzles[key], 1):
            h, w = mask.shape
            entry = index[key[0], printed, order]
            if args.detail and "layout" in entry:
                continue
            X, Y = round((x + w + 2) * factor), round((y + h + 2) * factor)
            x, y = round(max(0, x - 2) * factor), round(max(0, y - 2) * factor)
            fit = fit_key(im[y:Y, x:X], args.detail)
            if fit is None:
                continue
            entry = index[key[0], printed, order]
            added += "layout" not in entry
            traced += 1
            entry["layout"] = layout(
                key[0], f"printed plate {printed}, figure {order}", fit
            )

    all_rows = {page: dict(plates) for page, plates in KEY_ROWS.items()}
    if args.detail:
        for page, plates in DETAIL_ROWS.items():
            all_rows.setdefault(page, {}).update(plates)
    for page, plates in all_rows.items():
        if args.pages and page not in args.pages:
            continue
        im = grey(page, args.detail)
        scale = im.shape[0] / 490
        for printed, rows in plates.items():
            key = inventory.get(str(printed))
            if key is None:
                continue
            candidates = []
            for n, box in enumerate(boxes_for(rows), 1):
                x, y, X, Y = [round(q * scale) for q in box]
                crop = im[y:Y, x:X]
                fit = fit_key(crop, args.detail)
                if fit is not None:
                    ink = np.uint8(crop < 135)
                    ink = cv.morphologyEx(
                        ink, cv.MORPH_CLOSE, np.ones((3, 3), np.uint8)
                    )
                    candidates.append((n, shape_feature(ink), fit, box))
            if not candidates:
                continue
            paired = []
            for n, feature, fit, box in candidates:
                for order, (_, _, mask) in enumerate(puzzles[key], 1):
                    target = shape_feature(mask)
                    # No reflection here: the answer must face the book figure's direction.
                    similarity_score = max(
                        feature_overlap(feature, np.rot90(target, k)) for k in range(4)
                    )
                    if similarity_score >= 0.84:
                        paired.append((similarity_score, n, order, fit, box))
            used_answers, used_questions = set(), set()
            for score, n, order, fit, box in sorted(paired, key=lambda r: -r[0]):
                if n in used_answers or order in used_questions:
                    continue
                # Reject plausible but ambiguous cross-pairings unless they have a clear lead.
                others = [
                    item[0] for item in paired if item[1] == n and item[2] != order
                ]
                if others and score - max(others) < 0.018:
                    continue
                used_answers.add(n)
                used_questions.add(order)
                entry = index[key, str(printed), order]
                if args.detail and "layout" in entry:
                    continue
                added += "layout" not in entry
                traced += 1
                entry["layout"] = layout(
                    page, f"printed plate {printed}, answer {n}", fit
                )
                entry["layout"]["puzzle_overlap"] = round(score, 4)
                entry["layout"]["answer_box_at_490px"] = box
    path.write_text(json.dumps(entries, indent=1) + "\n", encoding="utf8")
    print(f"{traced} layouts read from the answer key, {added} newly resolved")


if __name__ == "__main__":
    main()
