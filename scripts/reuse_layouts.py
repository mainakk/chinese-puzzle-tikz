"""Transfer previously validated tangram geometry to repeated book silhouettes."""

import json
import pickle

import cv2 as cv
import numpy as np

from match import norm, rotate, tilt
from reconstruct import ROOT, make_pieces, materialize, registration, render, similarity
from workdir import d


def scan_location(key):
    if isinstance(key, tuple):
        return key[0], key[1].replace("–", "-")
    printed = {8: 12, 9: 15, 10: 16, 11: 19}.get(
        key, key + 8 if key <= 86 else key + 24
    )
    return key, str(printed)


def build_feature(mask):
    return cv.GaussianBlur(norm(rotate(mask, tilt(mask))), (5, 5), 1)


def polys_of(entry):
    return materialize(
        [
            (p["piece"], p["rotation"], complex(p["x"], p["y"]), p["mirror"])
            for p in entry["layout"]["pieces"]
        ]
    )


def make_layout(polys, original, reference):
    aligned_score, aligned = registration(polys, reference)
    if aligned_score < 0.92:
        return None
    padded = np.pad(reference, 4)
    overlap = similarity([p + 4 for p in aligned], padded)
    if overlap < 0.91:
        return None
    fitted = make_pieces(aligned)
    if fitted is None:
        return None
    scale, parts = fitted
    normalized = [
        (kind, angle, offset / scale, mirror) for kind, angle, offset, mirror in parts
    ]
    raw = np.concatenate(materialize(normalized))
    origin = raw[:, 0].min() - 1j * raw[:, 1].max()
    return {
        "source": "Repeated book silhouette",
        "id": f"Printed plate {original['printed_page']}, figure {original['figure']}",
        "reference_pdf_page": original["pdf_page"],
        "overlap": round(overlap, 4),
        "pieces": [
            {
                "piece": k,
                "rotation": round(float(a), 5),
                "x": round((off - origin).real, 5),
                "y": round((off - origin).imag, 5),
                "mirror": m,
            }
            for k, a, off, m in normalized
        ],
    }


def main():
    path = ROOT / "data" / "puzzles.json"
    data = json.loads(path.read_text(encoding="utf8"))
    with (d / "all-puzzles.pkl").open("rb") as stream:
        inventory = pickle.load(stream)
    masks = {
        (*scan_location(page), i): mask
        for page, rows in inventory.items()
        for i, (_, _, mask) in enumerate(rows, 1)
    }
    sources = []
    features = []
    for e in data:
        if "layout" not in e:
            continue
        polys = polys_of(e)
        shape = build_feature(render(polys))
        for k in range(4):
            candidate = np.rot90(shape, k)
            sources.extend([(e, polys)] * 2)
            features.extend([candidate, np.fliplr(candidate)])
    features = np.float32(features).reshape(len(features), -1)
    sizes = features.sum(axis=1)
    added = 0
    for e in data:
        if "layout" in e or e["section"] == "paired challenge":
            continue
        mask = masks[e["pdf_page"], e["printed_page"], e["figure"]]
        blur = build_feature(mask).ravel()
        shared = features @ blur
        scores = shared / (sizes + blur.sum() - shared)
        closest = np.argsort(scores)[-16:][::-1]
        h, w = mask.shape
        ref = cv.resize(
            mask,
            (max(1, round(w * 100 / max(h, w))), max(1, round(h * 100 / max(h, w)))),
            interpolation=cv.INTER_NEAREST,
        )
        seen = set()
        for i in closest:
            original, polys = sources[i]
            key = (original["printed_page"], original["figure"])
            if key in seen:
                continue
            seen.add(key)
            if scores[i] < 0.61:
                break
            result = make_layout(polys, original, ref)
            if result:
                e["layout"] = result
                added += 1
                break
    path.write_text(json.dumps(data, indent=1) + "\n", encoding="utf8")
    print(f"{added} additional layouts from repeated silhouettes.")


if __name__ == "__main__":
    main()
