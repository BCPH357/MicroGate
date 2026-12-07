import numpy as np

from gate_sim.gt import apply_calib, load_gt_landmark_boxes, read_pts
from gate_sim.methods.common import make_seq
from gate_sim.methods.simple import run_every_frame, run_fixed_skip
from gate_sim.metrics import gt_metrics

PTS = """version: 1
n_points:  68
{
%s
}
"""


def _write_pts(path, pts):
    path.write_text(PTS % "\n".join(f"{x:.3f} {y:.3f}" for x, y in pts), encoding="utf-8")


def test_read_pts_and_boxes(tmp_path):
    vid = tmp_path / "001"
    (vid / "annot").mkdir(parents=True)
    (vid / "vid.avi").write_bytes(b"")
    rng = np.random.default_rng(0)
    for t in (1, 2):
        pts = np.c_[rng.uniform(100, 200, 68), rng.uniform(50, 150, 68)]
        pts[0] = (100, 50)
        pts[1] = (200, 150)
        _write_pts(vid / "annot" / f"{t:06d}.pts", pts)
    assert read_pts(vid / "annot" / "000001.pts").shape == (68, 2)
    boxes, valid = load_gt_landmark_boxes({"gt": {"format": "pts68"}}, vid / "vid.avi", 3, (400, 200))
    assert valid.tolist() == [True, True, False]          # 第 3 幀沒有標註檔
    assert np.allclose(boxes[0], [0.25, 0.25, 0.5, 0.75])


def test_apply_calib():
    b = np.array([[0.2, 0.2, 0.4, 0.6]], np.float32)       # w=0.2, h=0.4
    c = apply_calib(b, {"a1": -0.1, "a2": -0.25, "a3": 0.1, "a4": 0.0})
    assert np.allclose(c, [[0.18, 0.1, 0.42, 0.6]])


def test_gt_metrics_every_frame_vs_gt():
    T = 20
    ref = [np.array([[0.1, 0.1, 0.3, 0.3]], np.float32)] * T
    gt_boxes = np.tile(np.array([0.1, 0.1, 0.3, 0.3], np.float32), (T, 1))
    gt_valid = np.ones(T, bool)
    gt_valid[5] = False
    seq = make_seq({"preprocess": {"diff_downscale": 8}}, "d", "v", "orig", 30, np.arange(T),
                   np.zeros((T, 16, 16), np.uint8), ref, 49152, (), (gt_boxes, gt_valid))
    mc = {"match_iou": 0.3, "hit_iou": 0.5}
    m = gt_metrics(seq, run_every_frame(seq), mc)
    assert m["n_gt_frames"] == 19 and np.isclose(m["mean_iou_gt"], 1.0) and m["miss_rate_gt"] == 0
    assert gt_metrics(seq, run_fixed_skip(seq, 5), mc)["mean_iou_gt"] == 1.0
