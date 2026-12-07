"""把 ChokePoint 下載檔（data/chokepoint_raw/<序列>.tar.xz，內含 3 台相機各一個 tar.xz）解出
README 列為「最正面」的那台相機，放到 data/chokepoint/frames/<序列_相機>/。

用法：python -I scripts/prepare_chokepoint.py   （在專案根目錄執行）
"""
from __future__ import annotations

import io
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "chokepoint_raw"
OUT = ROOT / "data" / "chokepoint" / "frames"
FRONTAL = ["P1E_S1_C1", "P1E_S2_C2", "P1E_S3_C3", "P1E_S4_C1", "P1L_S1_C1", "P1L_S2_C2", "P1L_S3_C3", "P1L_S4_C1",
           "P2E_S1_C3", "P2E_S2_C2", "P2E_S3_C1", "P2E_S4_C2", "P2L_S1_C1", "P2L_S2_C2", "P2L_S3_C3", "P2L_S4_C2"]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for cam in FRONTAL:
        seq = cam.rsplit("_", 1)[0]
        src = RAW / f"{seq}.tar.xz"
        if not src.exists():
            print("missing", src)
            continue
        done = sorted(OUT.glob(cam + "*"))
        if done:
            print("exists", [d.name for d in done])
            continue
        with tarfile.open(src) as outer:
            inner_names = [n for n in outer.getnames() if Path(n).name.startswith(cam) and n.endswith(".tar.xz")]
            if not inner_names:
                print("no inner tar for", cam, outer.getnames())
                continue
            for n in inner_names:
                data = outer.extractfile(n).read()
                with tarfile.open(fileobj=io.BytesIO(data)) as inner:
                    inner.extractall(OUT, filter="data")
                print("extracted", n, flush=True)
    for d in sorted(OUT.iterdir()):
        print(d.name, len(list(d.glob("*.jpg"))))


if __name__ == "__main__":
    sys.exit(main())
