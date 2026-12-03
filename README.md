# Chinese Puzzle Tangram Catalogue

An editable LaTeX catalogue of the tangrams in the supplied *Chinese Puzzle* scan. The puzzle section shows up to four large vector silhouettes per page. For an exact assembly, the puzzle and solution use the same TangramTikz piece placements. The puzzle uses solid fills and links to the solution, which shows the piece borders. Other silhouettes use editable TikZ outlines traced from the scan. The solutions section labels provisional layouts separately from exact geometry.

- `catalogue.pdf` is the compiled catalogue.
- `catalogue.tex` sets the page layout and display mode.
- `plates.tex` contains the generated diagrams.
- `data/puzzles.json` records each figure's printed and PDF page, polygon paths, and any seven-piece layout, including its provenance and score.
- `scripts/` contains the scan extraction, silhouette search, placement fitting, and LaTeX generation workflow.

The catalogue includes the worked example, visible puzzle plates, and answer-key figures for missing printed pages 13–14, 17–18 and 95–110. The contents of printed pages 127–130 could not be established from the scan. The 20 paired challenges on printed page 121 are represented as paired vector traces.

## Build from the checked-in sources

Install a TeX distribution with TangramTikz, TikZ, `adjustbox`, `fancyhdr`, `geometry`, `hyperref`, `bookmark`, and Latin Modern. From the repository root:

```sh
pdflatex -interaction=nonstopmode -halt-on-error catalogue.tex
```

After editing the JSON, run `python scripts/build_latex.py` to regenerate `plates.tex`.

## Regenerate from the scan

Use Python 3.13, Git, and internet access. The optional PDF build uses `pdflatex` from PATH.

```sh
python -m pip install -r requirements.txt
python scripts/regenerate.py "/path/to/Chinese Puzzle.pdf" --compile
```

The input scan is supplied locally. The command checks its SHA-256 because figure boundaries and page assignments are specific to that scan. Intermediate images, diagnostic contact sheets, and downloaded data go in `.work/` by default. Use `--work-dir` to override it. The checked-in JSON and LaTeX build independently of the original scan and databases.

The generator thresholds page images, groups ink components, and applies hand-selected crops to difficult plates and figures recovered from the answer key. It matches silhouettes against pinned KiloGram SVGs and the classic seven-piece Peces catalogue. A layout requires all seven canonical pieces at a common scale, at least 91% silhouette intersection over union at preview resolution, and pairwise piece overlap within 2.5% of the smaller piece. Reconstructed seams can differ from the book's solution. Scan damage and tightly spaced figures can affect the vector contours.

The answer-key pass uses the printed seams as independent piece evidence. It runs on the inventory render, then on a 4× PDF render to preserve faint boundaries. It assigns the seven ink components to the piece inventory, fits a common scale, and records the solution page. For entries with a separate puzzle silhouette, it checks the match against that plate. The answer-key overlap measures the fit to the separated pieces and is distinct from the database silhouette overlap.

Additional passes check repeated book silhouettes against previously recovered layouts and look for piece seams on the original puzzle plates. The scan-edge pass checks shortlisted database layouts at 110 pixels. It requires at least 88% direct silhouette overlap, at least 97.5% agreement in both directions after allowing a one-pixel boundary tolerance, and no more than 2.5% overlap between any two pieces. All recovered layouts retain their source in the coordinate data.

The exact-contact pass solves neighboring vertex and edge constraints in the form `a + b*sqrt(2)`, using rational coefficients. It checks for overlapping interiors and requires a connected contact graph before comparing the assembled silhouette with the scan. The exact-cover pass works directly from silhouettes that can be represented on a half- or quarter-unit grid. It divides the reconstructed outline into elementary triangles and requires each triangle to be covered exactly once by the seven standard pieces. The recovered polygon explains the scan within its matching tolerance. The precise original outline, including the spacing of independent components, may be ambiguous in the scan.

## Sources

- [TangramTikz](https://ctan.org/pkg/tangramtikz) describes the piece origins, local transforms, and placement syntax.
- [KiloGram](https://github.com/lil-lab/kilogram) supplies polygons at commit `f2cd80201eedc5f4882bd88ba32de39195d9e9f3`.
- [Peces 5.2](https://packages.debian.org/bookworm/glpeces-data) supplies classic seven-piece records in `fig/t7.fig`. The regeneration script pins the source archive checksum.
