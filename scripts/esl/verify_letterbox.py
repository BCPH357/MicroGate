"""驗證 gate_sim.detectors.yolov8_face 的 letterbox 和 INT8 量化校正時 ultralytics 的前處理逐位元相同。

每種解析度取一支影片的第 3 幀，比較 ultralytics val 資料集（load_image + LetterBox，exporter 校正用的同一條路徑）
與本專案實作的輸出。需要 ultralytics（.venv_export）：
  .venv_export/Scripts/python.exe scripts/esl/verify_letterbox.py > results/esl/logs/verify_letterbox.log
"""
import shutil
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from gate_sim.config import load_config  # noqa: E402
from gate_sim.detectors.yolov8_face import letterbox, letterbox_geometry  # noqa: E402
from gate_sim.video_io import list_videos  # noqa: E402

# 每種解析度一支（解析度清單見 results/esl/ESL_RESULTS.md）
WANT = {"ami": ["ES2002a.Closeup1"], "chokepoint": ["P1E_S1_C1"],
        "vw300": ["025", "520", "519", "529", "518", "037", "049", "401", "112", "405", "001"]}


def main():
    out = Path(tempfile.mkdtemp())
    (out / "images").mkdir()
    cfg = load_config(ROOT / "configs" / "base.yaml")
    frames = {}
    for ds, vids in WANT.items():
        srcs = {s.name: s for s in list_videos(cfg["datasets"][ds], ROOT)}
        for v in vids:
            it = srcs[v].iter_frames()
            for _ in range(3):
                rgb = next(it)
            frames[f"{ds}_{v}"] = rgb
            cv2.imwrite(str(out / "images" / f"{ds}_{v}.png"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    (out / "d.yaml").write_text(f"path: {out.as_posix()}\ntrain: images\nval: images\nnames:\n  0: face\n")
    from ultralytics.cfg import get_cfg
    from ultralytics.data.build import build_yolo_dataset
    from ultralytics.data.utils import check_det_dataset

    args = get_cfg(overrides=dict(imgsz=320, batch=1, rect=False, task="detect", mode="export", data=str(out / "d.yaml")))
    data = check_det_dataset(args.data)
    ds = build_yolo_dataset(args, data["val"], 1, data, mode="val")
    n_ok = 0
    for i in range(len(ds)):
        item = ds[i]
        name = Path(item["im_file"]).stem
        ref = item["img"].numpy().transpose(1, 2, 0)
        rgb = frames[name]
        geo = letterbox_geometry(rgb.shape[1], rgb.shape[0])
        mine = letterbox(rgb, geo)
        same = ref.shape == mine.shape and np.array_equal(ref, mine)
        n_ok += same
        print(f"{name} {rgb.shape[1]}x{rgb.shape[0]} -> {'identical' if same else 'DIFFERENT'}  "
              f"(resize {geo['w1']}x{geo['h1']}, pad top/bottom/left/right {geo['top']}/{geo['bottom']}/{geo['left']}/{geo['right']})")
    print(f"{n_ok}/{len(ds)} identical; pad value 114")
    shutil.rmtree(out, ignore_errors=True)
    return 0 if n_ok == len(ds) else 1


if __name__ == "__main__":
    sys.exit(main())
