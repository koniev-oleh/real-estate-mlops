"""Просте версіонування даних: копія у data/processed + metadata з хешем.

Запуск:
    python src/version_data.py --src data/raw/apartments.csv --version v1
"""
import argparse
import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--src", default="data/raw/apartments.csv")
    p.add_argument("--version", default="v1")
    a = p.parse_args()

    out = Path("data/processed") / f"apartments_{a.version}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(a.src, out)
    df = pd.read_csv(out)
    meta = {
        "version": a.version,
        "file": str(out).replace("\\", "/"),
        "source": a.src,
        "rows": len(df),
        "columns": list(df.columns),
        "sha256": hashlib.sha256(out.read_bytes()).hexdigest(),
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    meta_path = out.with_suffix(".meta.json")
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Версію даних {a.version} збережено: {out}")
    print(f"Метадані: {meta_path} (sha256={meta['sha256'][:12]}...)")


if __name__ == "__main__":
    main()
