import pymupdf as f
from PIL import Image, ImageDraw
from pathlib import Path
from workdir import d
import sys

doc = f.open(sys.argv[1])
for i in range(104, min(len(doc), 123)):
    pix = doc[i].get_pixmap(matrix=f.Matrix(4, 4), colorspace=f.csGRAY)
    Image.frombytes("L", (pix.width, pix.height), pix.samples).save(
        d / f"detail-{i+1:03}.png"
    )

if "--detail-only" in sys.argv[2:]:
    sys.exit()

for start in range(0, len(doc), 30):
    sheet = Image.new("RGB", (1000, 1300), "white")
    draw = ImageDraw.Draw(sheet)
    for i in range(start, min(start + 30, len(doc))):
        p = doc[i]
        pix = p.get_pixmap(matrix=f.Matrix(1.25, 1.25), colorspace=f.csGRAY)
        im = Image.frombytes("L", (pix.width, pix.height), pix.samples)
        im.save(d / f"gray-{i+1:03}.png")
        im.thumbnail((160, 230))
        x = (i - start) % 6 * 166
        y = (i - start) // 6 * 260
        sheet.paste(im, (x, y + 20))
        draw.text((x + 5, y + 3), str(i + 1), fill="black")
    sheet.save(d / f"contact-{start}.jpg")
