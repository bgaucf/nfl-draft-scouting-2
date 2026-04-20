"""
Download NFL Combine data from nflverse (via nflreadpy) and save under data/.

Run from repo root:
  .venv\\Scripts\\python.exe scripts\\fetch_combine.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import nflreadpy as nfl


def main() -> None:
    out_dir = ROOT / "data"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_parquet = out_dir / "nflverse_combine.parquet"
    out_csv = out_dir / "nflverse_combine.csv"

    combine = nfl.load_combine()
    combine.write_parquet(out_parquet)
    combine.write_csv(out_csv)
    print(f"Rows: {combine.height}, columns: {len(combine.columns)}")
    print(f"Wrote {out_parquet}")
    print(f"Wrote {out_csv}")


if __name__ == "__main__":
    main()
