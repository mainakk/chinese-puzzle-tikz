"""Run the scan-to-catalogue workflow with pinned input datasets."""

import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
BOOK_HASH = "e8e2e2d689747e373d93f2d3e89d04c9dc4c1596afd1df52467c7bb2eda5519c"
KILOGRAM_URL = "https://github.com/lil-lab/kilogram.git"
KILOGRAM_COMMIT = "f2cd80201eedc5f4882bd88ba32de39195d9e9f3"
PECES_URL = "https://deb.debian.org/debian/pool/main/g/glpeces/glpeces_5.2.orig.tar.gz"
PECES_HASH = "5a36e343eee30437f4b99533a22a2d29a99b995c8952ec4fc0da8d36e4515ebe"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def run(*args, cwd=None, env=None):
    subprocess.run(args, cwd=cwd, env=env, check=True)


def datasets(work):
    kilo = work / "kilogram"
    if not (kilo / ".git").exists():
        kilo.mkdir(exist_ok=True)
        run("git", "init", cwd=kilo)
    if subprocess.run(
        ["git", "cat-file", "-e", KILOGRAM_COMMIT + "^{commit}"],
        cwd=kilo,
        capture_output=True,
    ).returncode:
        run("git", "fetch", "--depth=1", KILOGRAM_URL, KILOGRAM_COMMIT, cwd=kilo)
    run("git", "checkout", "--detach", KILOGRAM_COMMIT, cwd=kilo)

    archive = work / "peces.tar.gz"
    if not archive.exists() or digest(archive) != PECES_HASH:
        urllib.request.urlretrieve(PECES_URL, archive)
    if digest(archive) != PECES_HASH:
        raise RuntimeError("The Peces source archive checksum does not match.")
    with tarfile.open(archive) as tar:
        tar.extractall(work, filter="data")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "scan", type=Path, help="Path to the original Chinese Puzzle.pdf scan"
    )
    parser.add_argument("--work-dir", type=Path, default=ROOT / ".work")
    parser.add_argument(
        "--compile", action="store_true", help="Build catalogue.pdf with pdfLaTeX"
    )
    args = parser.parse_args()
    scan = args.scan.resolve()
    if digest(scan) != BOOK_HASH:
        parser.error(
            "This scan has a different checksum. Adapt the crop coordinates before regenerating."
        )
    work = args.work_dir.resolve()
    work.mkdir(parents=True, exist_ok=True)
    datasets(work)
    env = os.environ.copy()
    env["TANGRAM_WORKDIR"] = str(work)
    env["OPENBLAS_NUM_THREADS"] = env.get("TANGRAM_BLAS_THREADS", "4")
    for script, extra in (
        ("render.py", [str(scan)]),
        ("supplement.py", []),
        ("match.py", []),
        ("reconstruct.py", []),
        ("recover_answers.py", []),
        ("reuse_layouts.py", []),
        ("recover_answers.py", ["--detail"]),
        ("recover_puzzle_seams.py", [str(scan)]),
        ("recheck_layouts.py", []),
        ("exactify_layouts.py", []),
        ("solve_grid.py", []),
        ("build_latex.py", []),
    ):
        run(sys.executable, str(ROOT / "scripts" / script), *extra, cwd=ROOT, env=env)
    if args.compile:
        run(
            "pdflatex",
            "-interaction=nonstopmode",
            "-halt-on-error",
            "catalogue.tex",
            cwd=ROOT,
        )


if __name__ == "__main__":
    main()
