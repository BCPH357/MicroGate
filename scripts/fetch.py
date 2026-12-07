"""下載公開檔案（伺服器不穩時自動重試、斷點續傳）。

用法：python scripts/fetch.py URL OUT_PATH [URL OUT_PATH ...] [--tries 40] [--wait 15]
檔案先寫到 OUT_PATH.part，完整後才改名；伺服器回 HTML 錯誤頁（例如 503）時不會被當成檔案。
"""
from __future__ import annotations

import argparse
import os
import sys
import time
import urllib.error
import urllib.request

UA = "Mozilla/5.0 (research dataset fetch)"


def fetch(url: str, out: str, tries: int, wait: float) -> bool:
    if os.path.exists(out):
        print("exists", out, flush=True)
        return True
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    part = out + ".part"
    for t in range(tries):
        have = os.path.getsize(part) if os.path.exists(part) else 0
        req = urllib.request.Request(url, headers={"User-Agent": UA, **({"Range": f"bytes={have}-"} if have else {})})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                ctype = r.headers.get("Content-Type", "")
                if "text/html" in ctype and not url.endswith((".html", ".htm")):
                    raise urllib.error.HTTPError(url, 599, "html instead of file", r.headers, None)
                total = r.headers.get("Content-Range", "").split("/")[-1] or r.headers.get("Content-Length")
                mode = "ab" if (have and r.status == 206) else "wb"
                with open(part, mode) as f:
                    while True:
                        b = r.read(1 << 20)
                        if not b:
                            break
                        f.write(b)
            size = os.path.getsize(part)
            if total and total.isdigit() and size < int(total):
                raise IOError(f"short read {size}/{total}")
            os.replace(part, out)
            print(f"ok {out} ({size / 1e6:.1f} MB)", flush=True)
            return True
        except Exception as e:  # noqa: BLE001
            print(f"  try {t + 1}/{tries} {os.path.basename(out)}: {type(e).__name__} {str(e)[:100]}", flush=True)
            time.sleep(wait)
    print("FAILED", url, flush=True)
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pairs", nargs="+")
    ap.add_argument("--tries", type=int, default=40)
    ap.add_argument("--wait", type=float, default=15)
    args = ap.parse_args()
    if len(args.pairs) % 2:
        sys.exit("need URL OUT pairs")
    ok = True
    for i in range(0, len(args.pairs), 2):
        ok &= fetch(args.pairs[i], args.pairs[i + 1], args.tries, args.wait)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
