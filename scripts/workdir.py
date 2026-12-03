import os
from pathlib import Path

d = Path(
    os.environ.get("TANGRAM_WORKDIR", Path(__file__).resolve().parents[1] / ".work")
).resolve()
d.mkdir(parents=True, exist_ok=True)
