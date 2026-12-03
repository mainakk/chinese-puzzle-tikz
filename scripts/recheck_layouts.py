"""Recheck shortlisted database layouts with a scan-edge tolerance."""

import argparse
import json
import pickle
from pathlib import Path

import cv2 as cv
import numpy as np

from match import polygon_sources
from reconstruct import ROOT, make_pieces, materialize, max_overlap, registration
from reuse_layouts import scan_location
from workdir import d


def fit_candidate(polys, target):
    score, aligned = registration(polys, target)
    if score < 0.875:
        return None
    fitted = make_pieces(aligned)
    if fitted is None:
        return None
    scale, raw = fitted
    parts = [(k, a, p / scale, m) for k, a, p, m in raw]
    polygons = materialize(parts)
    if max_overlap(polygons) > 0.025:
        return None
    shape = np.zeros_like(np.pad(target, 4))
    for polygon in polygons:
        cv.fillPoly(
            shape, [np.round((polygon * scale + 4) * 16).astype(np.int32)], 1, shift=4
        )
    reference = np.pad(target, 4)
    score = np.count_nonzero(shape & reference) / np.count_nonzero(shape | reference)
    if score < 0.88:
        return None
    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (3, 3))
    forward = np.count_nonzero(shape & cv.dilate(reference, kernel)) / np.count_nonzero(
        shape
    )
    reverse = np.count_nonzero(reference & cv.dilate(shape, kernel)) / np.count_nonzero(
        reference
    )
    if min(forward, reverse) < 0.975:
        return None
    joined = np.concatenate(polygons)
    origin = joined[:, 0].min() - 1j * joined[:, 1].max()
    return (
        score,
        min(forward, reverse),
        [
            {
                "piece": k,
                "rotation": round(float(a), 5),
                "x": round((off - origin).real, 5),
                "y": round((off - origin).imag, 5),
                "mirror": m,
            }
            for k, a, off, m in parts
        ],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "puzzles.json")
    args = parser.parse_args()
    entries = json.loads(args.data.read_text(encoding="utf8"))
    index = {(e["pdf_page"], e["printed_page"], e["figure"]): e for e in entries}
    with (d / "matches.pkl").open("rb") as stream:
        _, ids, _, matches = pickle.load(stream)
    with (d / "all-puzzles.pkl").open("rb") as stream:
        puzzles = pickle.load(stream)
    added = 0
    for (page, i, _, _), candidates in zip(ids, matches, strict=True):
        entry = index[(*scan_location(page), i)]
        if "layout" in entry or entry["section"] == "paired challenge":
            continue
        target = puzzles[page][i - 1][2]
        h, w = target.shape
        target = cv.resize(
            target,
            (max(1, round(110 * w / max(h, w))), max(1, round(110 * h / max(h, w)))),
            interpolation=cv.INTER_NEAREST,
        )
        valid = []
        for previous, db, name, _ in candidates:
            polys = polygon_sources.get((db, name))
            if previous < 0.83 or polys is None:
                continue
            fit = fit_candidate(polys, target)
            if fit:
                valid.append((fit, db, name))
        if valid:
            (score, edge, pieces), db, name = max(valid, key=lambda v: v[0][0])
            entry["layout"] = {
                "source": db,
                "id": name,
                "overlap": round(score, 4),
                "scan_edge_agreement": round(edge, 4),
                "pieces": pieces,
            }
            added += 1
    args.data.write_text(json.dumps(entries, indent=1) + "\n", encoding="utf8")
    print(f"{added} additional layouts passed the scan-edge check.")


if __name__ == "__main__":
    main()
