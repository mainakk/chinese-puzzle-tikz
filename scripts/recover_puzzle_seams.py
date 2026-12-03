"""Fit the physical piece seams visible on some puzzle plates."""

import argparse
import json
import pickle
from pathlib import Path

import cv2 as cv
import numpy as np
import pymupdf as pdf

from recover_answers import fit_key
from reconstruct import ROOT, page_metadata
from workdir import d


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scan", type=Path)
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "puzzles.json")
    args = parser.parse_args()
    entries = json.loads(args.data.read_text(encoding="utf8"))
    index = {(e["pdf_page"], e["printed_page"], e["figure"]): e for e in entries}
    with (d / "all-puzzles.pkl").open("rb") as f:
        inventory = pickle.load(f)
    added = 0
    with pdf.open(args.scan) as scan:
        for key, rows in inventory.items():
            if isinstance(key, tuple):
                continue
            pdf_page, printed, section = page_metadata(key)
            page = scan[pdf_page - 1]
            low_image = cv.imread(str(d / f"gray-{pdf_page:03}.png"), 0)
            rendered = page.get_pixmap(
                matrix=pdf.Matrix(3.5, 3.5), colorspace=pdf.csGRAY
            )
            high_image = np.frombuffer(rendered.samples, np.uint8).reshape(
                rendered.height, rendered.width
            )
            sx = rendered.width / low_image.shape[1]
            sy = rendered.height / low_image.shape[0]
            for n, (x, y, mask) in enumerate(rows, 1):
                entry = index[pdf_page, printed, n]
                if "layout" in entry:
                    continue
                H, W = mask.shape
                left, top, right, bottom = (
                    round(x * sx),
                    round(y * sy),
                    round((x + W) * sx),
                    round((y + H) * sy),
                )
                crop = high_image[top:bottom, left:right].copy()
                region = cv.resize(
                    mask, (crop.shape[1], crop.shape[0]), interpolation=cv.INTER_NEAREST
                )
                region = cv.dilate(region, np.ones((7, 7), np.uint8))
                crop[region == 0] = 255
                k = min(1, 420 / max(crop.shape))
                if k < 1:
                    crop = cv.resize(
                        crop, None, fx=k, fy=k, interpolation=cv.INTER_AREA
                    )
                fit = fit_key(crop, detail=True)
                if fit is None:
                    continue
                score, pieces = fit
                if score < 0.82:
                    continue
                entry["layout"] = {
                    "source": "Printed puzzle seams",
                    "id": f"PDF p. {pdf_page}, figure {n}",
                    "overlap": round(score, 4),
                    "pieces": pieces,
                }
                added += 1
    args.data.write_text(json.dumps(entries, indent=1) + "\n", encoding="utf8")
    print(f"{added} layouts recovered from visible puzzle seams.")


if __name__ == "__main__":
    main()
