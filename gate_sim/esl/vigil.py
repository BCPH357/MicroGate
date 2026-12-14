"""VIGIL 閘門重現（Khan et al., “VIGIL: A Gated Lightweight Object Detection Framework for Compute-Efficient IoT
Surveillance at the Edge,” IEEE IoT-J 13(23), 2026, DOI 10.1109/JIOT.2026.3741842），當對照方法。

閘門（照原文 IV-A）：輸入 = 目前幀 80×80 RGB、和前一幀的絕對差 80×80 RGB（6 通道）＋ 舊框年齡 a = min((t − t0)/K, 1)；
3 個 stride-2 3×3 卷積（16/32/64 通道，BN、ReLU）→ 全域平均池化 → 接上 a → 線性層 → sigmoid。24.3K 參數、每幀 5.07M 次乘加。
決策：分數 ≥ θ 或 t − t0 ≥ A_max 就跑偵測器，否則沿用舊框。

和原文不同、而且全部方法共用的地方（2026-12-14 使用者確認）：
  - 沿用舊框不衰減信心值（λ = 1）：所有方法都用同一個「框不動」的傳遞器（原文也要求對照組共用傳遞器）；
    原文把刪框門檻綁在偵測門檻，我們的偵測門檻是 0.5，照搬會讓框幾幀內就被刪掉。
  - 標籤用我們的指標：沿用 k 幀的舊框和新偵測結果比的逐幀 F1 損失 > τ（0.015）= 要跑偵測器（16 px、IoU 0.5，
    和評估相同）。AMI 沒有人工標註，原文的 mAP 對標註沒辦法照搬。
  - 閘門輸入 = 偵測器的 letterbox 320×320 RGB 每 4×4 整數平均（(和 + 8) >> 4）→ 80×80；板上可逐位元重現。

兩個版本：
  orig   照原文：K = 10、訓練 k ∈ {1,2,4,8,16,32}、A_max = 4（最多連跳 3 幀）、θ = 訓練樣本分數的 q 分位數，
         q = k = 1 樣本中「可以跳」的比例。
  adapt  最長不呼叫 ≤ 29（和其他方法相同）：K = 30、k ∈ {1,2,4,8,16,29}、A_max = 30；θ 和其他方法一樣
         在訓練折掃描、挑「達到 F1 目標、呼叫率最低」的。
         θ 有兩種校正（rule）：grid = 在閘門自己的訓練影片上挑（原文也是用訓練樣本校正）；
         val  = 訓練折再分兩半（AMI 依會議、300-VW 依類別交替），閘門只用一半訓練（模型 adaptv_*），θ 在另一半挑
                （學習式閘門在自己訓練過的影片上分數偏樂觀，grid 的留出 F1 會低於目標；val 是一般的驗證集做法）。
訓練照原文：AdamW（lr 1e-3、weight decay 1e-4）、12 epoch、batch 64、類別反頻率加權 BCE、seed 42/43/44。
樣本：每個訓練集約 20,000 幀（每支影片平均分配）× 6 個 k，和原文的 83,664 個樣本同一量級。

子命令（-c configs/base.yaml -c configs/esl.yaml -c configs/esl_w16.yaml）：
  frames   建閘門輸入快取 cache/<det>/<ds>/<video>/rgb80.npy [T,80,80,3] uint8
  train    產生標籤、訓練全部閘門、匯出 ONNX（卷積段＋池化）與 int8 QDQ、線性層參數 → <results>/vigil/models/
  scores   每個閘門在每支影片每一幀的分數（int8 與 float）→ <results>/vigil/scores/
  sweep    每個閘門 × θ 的呼叫序列與計數 → <results>/vigil/sweep/
  analyze  挑 θ、留出折、跨資料集、成本 → <results>/vigil/VIGIL.md
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

from ..config import PROJECT_ROOT, load_config
from ..video_io import list_videos
from .cache import cache_dir

DATASETS = ("ami", "vw300")
VERSIONS = {"orig": dict(K=10, H=(1, 2, 4, 8, 16, 32), Amax=4),
            "adapt": dict(K=30, H=(1, 2, 4, 8, 16, 29), Amax=30)}
TAU = 0.015
SEEDS = (42, 43, 44)
FRAMES_PER_SET = 20000
EPOCHS, BATCH, LR, WD = 12, 64, 1e-3, 1e-4
G = 80                       # 閘門輸入邊長
F = 4                        # 320 / 80


def vdir(cfg) -> Path:
    from .analyze import esl_out

    return esl_out(cfg) / "vigil"


def rgb80_path(cfg, ds, video) -> Path:
    return cache_dir(cfg, ds, video) / "rgb80.npy"


def block4(lb: np.ndarray) -> np.ndarray:
    """letterbox 320×320×3 uint8 → 80×80×3 uint8：每 4×4 整數平均，(和 + 8) >> 4。"""
    s = lb.reshape(G, F, G, F, 3).astype(np.uint32).sum((1, 3))
    return ((s + 8) >> 4).astype(np.uint8)


# ---------------------------------------------------------------- frames
def job_frames(args):
    import cv2

    from ..detectors.yolov8_face import letterbox, letterbox_geometry

    cfg, ds, src = args
    t0 = time.time()
    d = cache_dir(cfg, ds, src.name)
    meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    T = int(meta["n_frames"])
    geo = meta["letterbox"]
    pad = int(cfg["detector"].get("letterbox_pad", 114))
    y = np.load(d / "y320.npy", mmap_mode="r")
    out = rgb80_path(cfg, ds, src.name)
    tmp = out.with_name("rgb80.tmp.npy")
    mm = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.uint8, shape=(T, G, G, 3))
    n, checked = 0, 0
    for i, rgb in enumerate(src.iter_frames()):
        if i >= T:
            break
        lb = letterbox(rgb, geo, pad)
        mm[i] = block4(lb)
        if i % 97 == 0:                       # 抽查：和偵測快取是同一張 letterbox（亮度逐位元相同）
            if not np.array_equal(cv2.cvtColor(lb, cv2.COLOR_RGB2GRAY), y[i]):
                raise RuntimeError(f"{ds}/{src.name} frame {i}: letterbox differs from y320 cache")
            checked += 1
        n = i + 1
    if n != T:
        raise RuntimeError(f"{ds}/{src.name}: decoded {n} frames, cache has {T}")
    mm.flush()
    del mm
    os.replace(tmp, out)
    return src.name, time.time() - t0, checked


def cmd_frames(cfg, workers):
    from ..run import run_isolated

    jobs, names, sizes = [], [], []
    for ds in DATASETS:
        for src in list_videos(cfg["datasets"][ds], PROJECT_ROOT):
            if rgb80_path(cfg, ds, src.name).exists():
                continue
            meta = json.loads((cache_dir(cfg, ds, src.name) / "meta.json").read_text(encoding="utf-8"))
            jobs.append((cfg, ds, src))
            names.append(f"{ds}/{src.name}")
            sizes.append(int(meta["n_frames"]) * int(np.prod(meta["orig_size"])))
    order = list(np.argsort(sizes)[::-1])
    jobs, names = [jobs[i] for i in order], [names[i] for i in order]
    print(f"frames: {len(jobs)} videos to build", flush=True)
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[k] = "1"
    t0, cnt = time.time(), [0]

    def done(i, res):
        cnt[0] += 1
        print(f"  frames {cnt[0]}/{len(jobs)} {names[i]}: {res[1]:.0f}s, {res[2]} frames checked vs y320 "
              f"(elapsed {time.time() - t0:.0f}s)", flush=True)

    if jobs:
        run_isolated(job_frames, jobs, workers, done, vdir(cfg) / "_tmp_frames", names=names)
    print("done", flush=True)


# ---------------------------------------------------------------- 訓練集、標籤
H_ALL = tuple(sorted(set(VERSIONS["orig"]["H"]) | set(VERSIONS["adapt"]["H"])))


def train_sets(cfg) -> dict:
    """{名稱: [(ds, video)]}：每個資料集的兩折與全部（全部只給跨資料集用）。"""
    from .folds import assign_folds

    out = {}
    for ds in DATASETS:
        folds = assign_folds(cfg, ds)
        for f in (0, 1):
            out[f"{ds}_f{f}"] = [(ds, v) for v in sorted(folds) if folds[v] == f]
        out[f"{ds}_all"] = [(ds, v) for v in sorted(folds)]
        for f in (0, 1):
            sp = inner_split(cfg, ds, f)
            out[f"{ds}_f{f}t"] = [(ds, v) for v in sorted(sp) if sp[v] == 0]
    return out


def inner_split(cfg, ds, f) -> dict:
    """訓練折 f 再分兩半（0 = 訓練閘門、1 = 校正 θ）：和分折同一套規則（AMI 依會議、300-VW 依官方類別），交替分配。"""
    import re

    from ..config import resolve_path
    from .folds import assign_folds

    folds = assign_folds(cfg, ds)
    vids = sorted(v for v in folds if folds[v] == f)
    spec = cfg["esl"]["folds"][ds]
    if spec["by"] == "subject_regex":
        rx = re.compile(cfg["datasets"][ds]["subject_regex"])
        groups = sorted({rx.match(v).group(1) for v in vids})
        gi = {g: i % 2 for i, g in enumerate(groups)}
        return {v: gi[rx.match(v).group(1)] for v in vids}
    strata = json.loads(resolve_path(spec["strata"]).read_text(encoding="utf-8"))
    out = {}
    for cat in sorted(set(strata[v] for v in vids)):
        for i, v in enumerate(sorted(v for v in vids if strata[v] == cat)):
            out[v] = i % 2
    return out


def model_list(cfg) -> list:
    """[(model_id, version, train_set, seed)]：orig 只訓練兩折（原文設定），adapt 另外訓練「全部」給跨資料集。"""
    out = []
    for name in train_sets(cfg):
        if name.endswith("t"):
            continue
        for ver in VERSIONS:
            if ver == "orig" and name.endswith("_all"):
                continue
            for s in SEEDS:
                out.append((f"{ver}_{name}_s{s}", ver, name, s))
    for ds in DATASETS:                                      # 驗證集校正 θ 用的閘門（只用訓練折的一半訓練），接在最後
        for f in (0, 1):
            for s in SEEDS:
                out.append((f"adaptv_{ds}_f{f}_s{s}", "adapt", f"{ds}_f{f}t", s))
    return out


def ref_det(cfg, ds, video, T):
    from ..boxes import pad_boxes
    from .data import load_dets
    from .evaluate import RefSpec

    pad, n = pad_boxes(load_dets(cfg, ds, video, T))
    return pad, n, RefSpec(pad, n, np.ones(T, bool))


def frame_loss(cfg, pad, n, ref, t: np.ndarray, k: int) -> np.ndarray:
    """沿用 t−k 那一幀的框到 t 的逐幀 F1 損失（以偵測器為參考，16 px、IoU 0.5，和評估相同）。"""
    from .data import load_threshold
    from .evaluate import frame_counts

    e = cfg["esl"]
    c = frame_counts(pad[t - k], n[t - k], ref, t, wmin=float(load_threshold(cfg)["wmin_norm"]),
                     hit=float(e["hit_iou"]), keep=float(e["match_iou"]), ign_iou=float(e["ignore_overlap_iou"]))
    tp, fp, fn = c[:, 0], c[:, 1], c[:, 2]
    den = 2 * tp + fp + fn
    return np.where(den > 0, 1 - 2 * tp / np.maximum(den, 1e-12), 0.0)


def examples_path(cfg, name) -> Path:
    return vdir(cfg) / "examples" / f"{name}.npz"


def make_examples(cfg, name, vids):
    """每支影片平均抽樣 ≈ FRAMES_PER_SET / V 幀（t ≥ 33，所有 k 都有效），每幀算全部 k 的標籤。抽樣和 seed 無關（各 seed 共用）。"""
    p = examples_path(cfg, name)
    if p.exists():
        return dict(np.load(p))
    rng = np.random.default_rng(20261214)
    per = int(np.ceil(FRAMES_PER_SET / len(vids)))
    V, Ts, L = [], [], {k: [] for k in H_ALL}
    for i, (ds, v) in enumerate(vids):
        T = int(json.loads((cache_dir(cfg, ds, v) / "meta.json").read_text(encoding="utf-8"))["n_frames"])
        lo = max(H_ALL) + 1
        ts = np.sort(rng.choice(np.arange(lo, T), size=min(per, T - lo), replace=False))
        pad, n, ref = ref_det(cfg, ds, v, T)
        for k in H_ALL:
            L[k].append(frame_loss(cfg, pad, n, ref, ts, k))
        V.append(np.full(len(ts), i))
        Ts.append(ts)
    out = dict(vid=np.concatenate(V).astype(np.int32), t=np.concatenate(Ts).astype(np.int32),
               videos=np.array([f"{d}/{v}" for d, v in vids]), H=np.array(H_ALL))
    for k in H_ALL:
        out[f"loss_k{k}"] = np.concatenate(L[k]).astype(np.float32)
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(p, **out)
    return out


def load_inputs(cfg, ex) -> np.ndarray:
    """樣本幀的 6 通道輸入 [n,6,80,80] uint8：目前幀 RGB、|目前 − 前一幀|。"""
    X = np.zeros((len(ex["t"]), 6, G, G), np.uint8)
    for i, name in enumerate(ex["videos"]):
        ds, v = str(name).split("/", 1)
        a = np.load(rgb80_path(cfg, ds, v), mmap_mode="r")
        sel = np.flatnonzero(ex["vid"] == i)
        t = ex["t"][sel]
        cur = np.asarray(a[t]).astype(np.int16)
        prv = np.asarray(a[t - 1]).astype(np.int16)
        X[sel, :3] = cur.transpose(0, 3, 1, 2)
        X[sel, 3:] = np.abs(cur - prv).astype(np.uint8).transpose(0, 3, 1, 2)
    return X


def gate_inputs(rgb80: np.ndarray, a: int, b: int) -> np.ndarray:
    """影片第 a..b-1 幀的 6 通道輸入 [L,6,80,80] float32（0–255）；第 0 幀的差 = 0（原文：第一幀沒有前一幀）。"""
    cur = np.asarray(rgb80[a:b]).astype(np.int16)
    prv = np.asarray(rgb80[max(a - 1, 0):b - 1]).astype(np.int16)
    if a == 0:
        prv = np.concatenate([cur[:1], prv])
    x = np.concatenate([cur, np.abs(cur - prv)], axis=3).transpose(0, 3, 1, 2)
    return np.ascontiguousarray(x, dtype=np.float32)


# ---------------------------------------------------------------- 模型
def make_gate():
    import torch
    import torch.nn as nn

    class Gate(nn.Module):
        def __init__(self):
            super().__init__()
            self.c = nn.ModuleList([nn.Conv2d(i, o, 3, 2, 1) for i, o in ((6, 16), (16, 32), (32, 64))])
            self.b = nn.ModuleList([nn.BatchNorm2d(o) for o in (16, 32, 64)])
            self.fc = nn.Linear(65, 1)

        def feat(self, x):
            for c, b in zip(self.c, self.b):
                x = torch.relu(b(c(x)))
            return x.mean((2, 3))

        def forward(self, x, a):
            return self.fc(torch.cat([self.feat(x), a[:, None]], 1)).squeeze(1)
    return Gate()


def train_one(cfg, model_id, ver, name, seed, log):
    import torch
    import torch.nn.functional as Fn

    out = vdir(cfg) / "models" / model_id
    if (out / "head.npz").exists():
        return
    out.mkdir(parents=True, exist_ok=True)
    V = VERSIONS[ver]
    ex = make_examples(cfg, name, train_sets(cfg)[name])
    X = load_inputs(cfg, ex)
    n = len(X)
    fi = np.tile(np.arange(n), len(V["H"]))
    age = np.concatenate([np.full(n, min(k / V["K"], 1.0)) for k in V["H"]]).astype(np.float32)
    lab = np.concatenate([(ex[f"loss_k{k}"] > TAU) for k in V["H"]]).astype(np.float32)
    k1 = 1 - (ex["loss_k1"] > TAU).mean()                          # k = 1 樣本中「可以跳」的比例（原文的 q）
    pos = lab.mean()
    w = np.array([0.5 / (1 - pos), 0.5 / pos], np.float32)          # 類別反頻率權重（平均權重 = 1）
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    m = make_gate().to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=WD)
    Xg = torch.from_numpy(X).to(dev)
    fi_g, age_g, lab_g = (torch.from_numpy(v).to(dev) for v in (fi, age, lab))
    wg = torch.from_numpy(w).to(dev)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    hist = []
    t0 = time.time()
    m.train()
    for ep in range(EPOCHS):
        perm = torch.randperm(len(lab), generator=gen).to(dev)
        tot, cnt = 0.0, 0
        for s in range(0, len(perm), BATCH):
            b = perm[s:s + BATCH]
            x = Xg[fi_g[b]].float() / 255.0
            y = lab_g[b]
            logit = m(x, age_g[b])
            loss = (Fn.binary_cross_entropy_with_logits(logit, y, reduction="none") * wg[y.long()]).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot += float(loss) * len(b)
            cnt += len(b)
        hist.append(tot / cnt)
        log(f"    {model_id} epoch {ep + 1}/{EPOCHS} loss {tot / cnt:.4f} ({time.time() - t0:.0f}s)")
    m.eval().cpu()
    torch.save(m.state_dict(), out / "gate.pt")
    export_onnx(m, out)
    fc = m.fc.weight.detach().numpy()[0].astype(np.float64)
    np.savez(out / "head.npz", w=fc[:64], w_age=fc[64], b=float(m.fc.bias.detach().numpy()[0]), K=V["K"], Amax=V["Amax"],
             H=np.array(V["H"]), q_k1_skip=k1, pos_frac=pos, class_w=w)
    quantize(cfg, out, X)
    (out / "train_log.json").write_text(json.dumps(dict(model_id=model_id, version=ver, train_set=name, seed=seed, examples=int(len(lab)),
                                                       frames=int(n), infer_frac=float(pos), q_k1_skip=float(k1), loss=hist,
                                                       params=int(sum(p.numel() for p in m.parameters())), device=dev,
                                                       seconds=time.time() - t0), indent=1), encoding="utf-8")


def export_onnx(m, out: Path):
    """卷積段＋全域平均池化 → ONNX（BN 摺進卷積；第一層權重 ÷255，所以輸入是 0–255 的原始像素）。輸出 [N,64]。
    批次維度是符號 N（PC 批次推論）；給 stedgeai 時另存批次 = 1 的版本（board_onnx）。"""
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    nodes, inits = [], []
    cur = "x"
    for i, (c, b) in enumerate(zip(m.c, m.b)):
        W = c.weight.detach().numpy().astype(np.float64)
        bias = c.bias.detach().numpy().astype(np.float64)
        g = b.weight.detach().numpy() / np.sqrt(b.running_var.detach().numpy() + b.eps)
        W = W * g[:, None, None, None]
        bias = (bias - b.running_mean.detach().numpy()) * g + b.bias.detach().numpy()
        if i == 0:
            W = W / 255.0
        inits += [numpy_helper.from_array(W.astype(np.float32), f"W{i}"), numpy_helper.from_array(bias.astype(np.float32), f"B{i}")]
        nodes += [helper.make_node("Conv", [cur, f"W{i}", f"B{i}"], [f"c{i}"], kernel_shape=[3, 3], strides=[2, 2], pads=[1, 1, 1, 1]),
                  helper.make_node("Relu", [f"c{i}"], [f"r{i}"])]
        cur = f"r{i}"
    nodes += [helper.make_node("GlobalAveragePool", [cur], ["gap"]), helper.make_node("Flatten", ["gap"], ["feat"], axis=1)]
    g = helper.make_graph(nodes, "vigil_gate", [helper.make_tensor_value_info("x", TensorProto.FLOAT, ["N", 6, G, G])],
                          [helper.make_tensor_value_info("feat", TensorProto.FLOAT, ["N", 64])], inits)
    model = helper.make_model(g, opset_imports=[helper.make_opsetid("", 13)], producer_name="n6_face.vigil")
    model.ir_version = 8
    onnx.checker.check_model(model)
    onnx.save(model, out / "backbone_fp32.onnx")


def quantize(cfg, out: Path, X: np.ndarray):
    """int8 QDQ（權重逐通道對稱、activation 非對稱 int8，MinMax 校正 512 張訓練幀）：板上 NPU 跑的版本。"""
    from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static

    rng = np.random.default_rng(0)
    pick = rng.choice(len(X), size=min(512, len(X)), replace=False)

    class R(CalibrationDataReader):
        def __init__(self):
            self.it = iter([{"x": X[i:i + 1].astype(np.float32)} for i in pick])

        def get_next(self):
            return next(self.it, None)
    quantize_static(str(out / "backbone_fp32.onnx"), str(out / "backbone_int8.onnx"), R(), quant_format=QuantFormat.QDQ,
                    per_channel=True, activation_type=QuantType.QInt8, weight_type=QuantType.QInt8)


def cmd_train(cfg, only=None):
    import torch

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    logp = vdir(cfg) / "train.log"
    logp.parent.mkdir(parents=True, exist_ok=True)

    def log(s):
        print(s, flush=True)
        with open(logp, "a", encoding="utf-8") as f:
            f.write(s + "\n")
    log(f"train start {time.strftime('%Y-%m-%d %H:%M:%S')} torch {torch.__version__} cuda {torch.cuda.is_available()}")
    for name, vids in train_sets(cfg).items():
        t = time.time()
        ex = make_examples(cfg, name, vids)
        log(f"  examples {name}: {len(vids)} videos, {len(ex['t'])} frames, infer frac k=1 {np.mean(ex['loss_k1'] > TAU):.3f}, "
            f"k=29 {np.mean(ex['loss_k29'] > TAU):.3f} ({time.time() - t:.0f}s)")
    for mid, ver, name, seed in model_list(cfg):
        if only and only not in mid:
            continue
        train_one(cfg, mid, ver, name, seed, log)
        log(f"  done {mid}")
    log("train done")


# ---------------------------------------------------------------- scores
def models_for(cfg, ds) -> list:
    """在資料集 ds 上要算分數的閘門：ds 自己的兩折與全部、另一個資料集的全部（跨資料集）。"""
    return [m for m in model_list(cfg) if m[2].startswith(ds + "_") or m[2].endswith("_all")]


def scores_path(cfg, ds, video) -> Path:
    return vdir(cfg) / "scores" / ds / f"{video}.npz"


def head(cfg, mid) -> dict:
    z = np.load(vdir(cfg) / "models" / mid / "head.npz")
    return {k: z[k] for k in z.files}


def job_scores(args):
    """一支影片：每個閘門每一幀的 z = w·feat + b（不含年齡項），int8（板上版本）與 float 各一份。"""
    import onnxruntime as ort

    cfg, ds, video, mids = args
    t0 = time.time()
    a = np.load(rgb80_path(cfg, ds, video), mmap_mode="r")
    T = len(a)
    so = ort.SessionOptions()
    so.intra_op_num_threads = 2
    so.inter_op_num_threads = 1
    so.enable_cpu_mem_arena = False          # 每個 session 各自的記憶體池不釋放；36 個 session 會吃掉 10 GB 以上
    so.enable_mem_pattern = False
    zi = np.zeros((len(mids), T), np.float32)
    zf = np.zeros((len(mids), T), np.float32)
    old = scores_path(cfg, ds, video)
    have = {}
    if old.exists():                                         # 已經算過的閘門沿用（只算新加的）；要關檔，否則 Windows 不能覆寫
        with np.load(old) as z:
            have = {str(m): (z["z_int8"][i].copy(), z["z_fp32"][i].copy()) for i, m in enumerate(z["models"])}
    for i, mid in enumerate(mids):
        if mid in have:
            zi[i], zf[i] = have[mid]
    todo = [i for i, mid in enumerate(mids) if mid not in have]
    sess = []
    for mid in [mids[i] for i in todo]:
        d = vdir(cfg) / "models" / mid
        hd = head(cfg, mid)
        sess.append((ort.InferenceSession(str(d / "backbone_int8.onnx"), so, providers=["CPUExecutionProvider"]),
                     ort.InferenceSession(str(d / "backbone_fp32.onnx"), so, providers=["CPUExecutionProvider"]),
                     hd["w"].astype(np.float64), float(hd["b"])))
    B = 512
    for s in (range(0, T, B) if todo else []):
        x = gate_inputs(a, s, min(T, s + B))
        for i, (si, sf, w, b) in zip(todo, sess):
            zi[i, s:s + len(x)] = si.run(None, {"x": x})[0].astype(np.float64) @ w + b
            zf[i, s:s + len(x)] = sf.run(None, {"x": x})[0].astype(np.float64) @ w + b
    out = scores_path(cfg, ds, video)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp.npz")
    np.savez_compressed(tmp, models=np.array(mids), z_int8=zi, z_fp32=zf)
    os.replace(tmp, out)
    return video, time.time() - t0


def cmd_scores(cfg, workers):
    from ..run import run_isolated

    jobs, names, sizes = [], [], []
    for ds in DATASETS:
        mids = [m[0] for m in models_for(cfg, ds)]
        miss = [m for m in mids if not (vdir(cfg) / "models" / m / "backbone_int8.onnx").exists()]
        if miss:
            raise SystemExit(f"models not trained: {miss[:3]} …")
        for src in list_videos(cfg["datasets"][ds], PROJECT_ROOT):
            p = scores_path(cfg, ds, src.name)
            if p.exists() and list(np.load(p)["models"]) == mids:
                continue
            jobs.append((cfg, ds, src.name, mids))
            names.append(f"{ds}/{src.name}")
            sizes.append(len(np.load(rgb80_path(cfg, ds, src.name), mmap_mode="r")))
    order = list(np.argsort(sizes)[::-1])
    jobs, names = [jobs[i] for i in order], [names[i] for i in order]
    print(f"scores: {len(jobs)} videos", flush=True)
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[k] = "1"
    t0, cnt = time.time(), [0]

    def done(i, res):
        cnt[0] += 1
        print(f"  scores {cnt[0]}/{len(jobs)} {names[i]}: {res[1]:.0f}s (elapsed {time.time() - t0:.0f}s)", flush=True)

    if jobs:
        run_isolated(job_scores, jobs, workers, done, vdir(cfg) / "_tmp_scores", names=names)
    print("done", flush=True)


# ---------------------------------------------------------------- θ 格點與呼叫序列
def age_of(gap, K):
    return np.minimum(np.asarray(gap, np.float64) / K, 1.0)


_ZC: dict = {}


def load_z(cfg, ds, video, mid, prec="int8") -> np.ndarray:
    key = (ds, video, prec)
    if key not in _ZC:
        z = np.load(scores_path(cfg, ds, video))
        _ZC[key] = (list(z["models"]), z[f"z_{prec}"])
    models, arr = _ZC[key]
    return arr[models.index(mid)].astype(np.float64)


def config_grid(cfg, prec="int8") -> "pd.DataFrame":
    """每個閘門的 θ（logit 門檻 L）：
      grid   訓練集影片上 z + w_age·a（a 取 1..A_max−1 的所有年齡）的 0, 0.5%, …, 100% 分位數，外加 +∞（只剩 A_max 上限 = 固定間隔）
      paper  原文規則：訓練樣本（幀 × k）的閘門機率取 q 分位數，q = k = 1 樣本中可以跳的比例
    cfg_id 0 = 每幀都跑。"""
    import pandas as pd

    rows = [dict(cfg_id=0, model="", version="every_frame", train_set="", seed=-1, kind="every_frame", q=np.nan, L=-np.inf,
                 K=1, Amax=1, N=1)]
    sets = train_sets(cfg)
    for mid, ver, name, seed in model_list(cfg):
        hd = head(cfg, mid)
        V = VERSIONS[ver]
        zs = np.concatenate([load_z(cfg, ds, v, mid, prec)[1:] for ds, v in sets[name]])
        ages = age_of(np.arange(1, V["Amax"]), V["K"]) * float(hd["w_age"])
        allv = (zs[:, None] + ages[None, :]).ravel()
        qs = np.round(np.arange(0, 1.0001, 0.005), 4)
        Ls = np.quantile(allv, qs)
        for q, L in zip(qs, Ls):
            rows.append(dict(model=mid, version=ver, train_set=name, seed=seed, kind="grid", q=float(q), L=float(L),
                             K=V["K"], Amax=V["Amax"], N=V["Amax"]))
        rows.append(dict(model=mid, version=ver, train_set=name, seed=seed, kind="grid", q=np.inf, L=np.inf,
                         K=V["K"], Amax=V["Amax"], N=V["Amax"]))
        # 原文規則
        ex = make_examples(cfg, name, sets[name])
        zt = np.zeros(len(ex["t"]))
        for i, nm in enumerate(ex["videos"]):
            ds, v = str(nm).split("/", 1)
            sel = ex["vid"] == i
            zt[sel] = load_z(cfg, ds, v, mid, prec)[ex["t"][sel]]
        p = np.concatenate([1 / (1 + np.exp(-(zt + float(hd["w_age"]) * min(k / V["K"], 1.0)))) for k in V["H"]])
        qk1 = float(hd["q_k1_skip"])
        th = float(np.quantile(p, qk1))
        rows.append(dict(model=mid, version=ver, train_set=name, seed=seed, kind="paper", q=qk1,
                         L=float(np.log(th / (1 - th))), K=V["K"], Amax=V["Amax"], N=V["Amax"]))
    df = pd.DataFrame(rows)
    df["cfg_id"] = np.arange(len(df))
    return df


def sim_calls(z: np.ndarray, w_age: float, Ls: np.ndarray, K: int, Amax: int) -> np.ndarray:
    """VIGIL 推論（原文 Algorithm 2，λ = 1）：第 0 幀呼叫；之後 t − t0 ≥ A_max 強制呼叫，否則 z_t + w_age·a ≥ L 就呼叫。
    回傳 [C,T] bool。"""
    T = len(z)
    C = len(Ls)
    called = np.zeros((C, T), bool)
    called[:, 0] = True
    r = np.arange(1, Amax)                                    # 距上次呼叫 1..A_max−1 幀（閘門要判斷的幀）
    add = w_age * age_of(r, K)
    k = np.zeros(C, np.int64)
    act = np.arange(C)
    L = np.asarray(Ls, np.float64)
    while act.size:
        kk = k[act]
        idx = kk[:, None] + r[None, :]
        ok = idx < T
        S = np.where(ok, z[np.minimum(idx, T - 1)] + add[None, :], -np.inf)
        hit = ok & (S >= L[act, None])
        j = np.where(hit.any(1), kk + 1 + hit.argmax(1), kk + Amax)
        go = j < T
        called[act[go], j[go]] = True
        k[act] = j
        act = act[go]
    return called


def sweep_path(cfg, ds, video) -> Path:
    return vdir(cfg) / "sweep" / ds / f"{video}.npz"


def job_sweep(args):
    from .data import load_video
    from .engine import Engine
    from .sweep import EXTRA, metric_names, make_refs

    cfg, ds, video, grid_path = args
    import pandas as pd

    t0 = time.time()
    tab = pd.read_csv(grid_path)
    v = load_video(cfg, ds, video)
    refs = make_refs(v)
    e = cfg["esl"]
    ev = dict(wmin=v.wmin, hit=float(e["hit_iou"]), keep=float(e["match_iou"]), ign_iou=float(e["ignore_overlap_iou"]))
    eng = Engine(v, cfg, refs, **ev, gate_tables=False)
    names = list(refs)
    from .evaluate import NF

    nf = NF * len(names)
    M = np.full((len(tab), nf + len(EXTRA)), np.nan)
    sc = np.load(scores_path(cfg, ds, video))
    models = list(sc["models"])
    calls_store = {}
    for i in np.flatnonzero(tab.version.to_numpy() == "every_frame"):
        acc, n, mg, nc = eng.eval_calls(np.arange(v.T))
        M[i, :nf], M[i, nf:] = acc, (n, mg, 0, v.T)
    for mid, g in tab[tab.version != "every_frame"].groupby("model", sort=False):
        if mid not in models:
            continue
        hd = head(cfg, mid)
        z = sc["z_int8"][models.index(mid)].astype(np.float64)
        r0 = g.iloc[0]
        C = sim_calls(z, float(hd["w_age"]), g.L.to_numpy(), int(r0.K), int(r0.Amax))
        for c, i in zip(C, g.index.to_numpy()):
            ks = np.flatnonzero(c)
            acc, n, mg, _ = eng.eval_calls(ks)
            M[i, :nf], M[i, nf:] = acc, (n, mg, 0, v.T)
        calls_store[mid] = np.packbits(C, axis=1)
    out = sweep_path(cfg, ds, video)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp.npz")
    done = ~np.isnan(M[:, 0])
    np.savez_compressed(tmp, cfg_id=tab.cfg_id.to_numpy()[done], M=M[done], cols=np.array(metric_names(names)), T=v.T,
                        **{f"calls__{k}": x for k, x in calls_store.items()})
    os.replace(tmp, out)
    return video, time.time() - t0


def cmd_sweep(cfg, workers):
    from ..run import run_isolated

    grid = config_grid(cfg)
    gp = vdir(cfg) / "configs.csv"
    grid.to_csv(gp, index=False)
    print(f"configs: {len(grid)}（{grid.model.nunique() - 1} 個閘門）", flush=True)
    jobs, names, sizes = [], [], []
    for ds in DATASETS:
        for src in list_videos(cfg["datasets"][ds], PROJECT_ROOT):
            p = sweep_path(cfg, ds, src.name)
            if p.exists():
                continue
            jobs.append((cfg, ds, src.name, gp))
            names.append(f"{ds}/{src.name}")
            sizes.append(len(np.load(rgb80_path(cfg, ds, src.name), mmap_mode="r")))
    order = list(np.argsort(sizes)[::-1])
    jobs, names = [jobs[i] for i in order], [names[i] for i in order]
    print(f"sweep: {len(jobs)} videos", flush=True)
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[k] = "1"
    t0, cnt = time.time(), [0]

    def done(i, res):
        cnt[0] += 1
        print(f"  vigil sweep {cnt[0]}/{len(jobs)} {names[i]}: {res[1]:.0f}s (elapsed {time.time() - t0:.0f}s)", flush=True)

    if jobs:
        run_isolated(job_sweep, jobs, workers, done, vdir(cfg) / "_tmp_sweep", names=names)
    print("done", flush=True)


# ---------------------------------------------------------------- analyze
LBV = {"adapt": "VIGIL-Adapted", "orig": "VIGIL-Original"}


def vname(ver, rule) -> str:
    if ver == "orig":
        return "VIGIL-Original（原文設定）" if rule == "paper" else "VIGIL-Original（θ 照我們的挑法）"
    return "VIGIL-Adapted（θ 在驗證集挑）" if rule == "val" else "VIGIL-Adapted（θ 在閘門的訓練影片上挑，同原文）"


class VData:
    """一個資料集上所有 VIGIL 設定的逐影片計數（[V, C, cols]）、呼叫序列與 N6 成本。"""

    def __init__(self, cfg, ds, tab):
        from . import n6cost
        from .folds import assign_folds

        self.cfg, self.ds, self.tab = cfg, ds, tab
        folds = assign_folds(cfg, ds)
        self.videos = sorted(folds)
        self.fold = np.array([folds[v] for v in self.videos])
        Ms = []
        for v in self.videos:
            z = np.load(sweep_path(cfg, ds, v))
            self.cols = [str(c) for c in z["cols"]]
            M = np.full((len(tab), len(self.cols)), np.nan)
            M[z["cfg_id"]] = z["M"]
            Ms.append(M)
        self.M = np.stack(Ms)
        self.ig = self.cols.index("max_gap")
        self.T = self.M[:, 0, self.cols.index("T")].astype(int)
        self.refs = [r for r in ("det", "gt") if f"{r}_tp" in self.cols]
        self.dn = [n6cost.dets_count(cfg, ds, v, int(t)) for v, t in zip(self.videos, self.T)]
        self.pos = {}
        for mid, g in tab.groupby("model", sort=False):
            for j, cid in enumerate(g.cfg_id):
                self.pos[int(cid)] = j
        self._z, self._cost = {}, {}
        self.U = {False: n6cost.unit_costs(ds), True: n6cost.unit_costs(ds, True)}

    def sum(self, vmask, ids) -> np.ndarray:
        X = np.nansum(self.M[vmask][:, ids], 0)
        X[..., self.ig] = np.nanmax(self.M[vmask][:, ids, self.ig], 0)
        return X

    def calls(self, i, cid) -> np.ndarray:
        r = self.tab.loc[cid]
        T = int(self.T[i])
        if r.version == "every_frame":
            return np.ones(T, bool)
        if i not in self._z:
            self._z = {i: np.load(sweep_path(self.cfg, self.ds, self.videos[i]))}
        return np.unpackbits(self._z[i][f"calls__{r.model}"][self.pos[int(cid)]], count=T).astype(bool)

    def cost(self, i, cid, free=False) -> dict:
        from . import n6cost

        key = (i, int(cid), free)
        if key not in self._cost:
            r = self.tab.loc[cid]
            meth = "every_frame" if r.version == "every_frame" else "vigil"
            tr = n6cost.trace(meth, self.calls(i, cid), self.dn[i], {"N": int(r.Amax)}, self.U[free])
            self._cost[key] = n6cost.summarize(tr)
        return self._cost[key]

    def ms(self, ids_by_video, key="total", free=False) -> float:
        tot = sum(self.cost(i, c, free)[key] for i, c in enumerate(ids_by_video) if c is not None)
        fr = sum(int(self.T[i]) for i, c in enumerate(ids_by_video) if c is not None)
        return tot / fr / 1e3


def _select(vd, cand, vmask, ref, tval):
    from .analyze import metrics

    cand = np.asarray(cand)
    m = metrics(vd.sum(vmask, cand), vd.cols, ref)
    ok = np.nan_to_num(m["f1"], nan=-1) >= tval - 1e-12
    if not ok.any():
        return None
    return int(cand[ok][np.lexsort((cand[ok], -m["f1"][ok], m["call_rate"][ok]))[0]])


def _tval(vd, ref, kind, val, vmask):
    from .analyze import metrics

    return float(val) if kind == "det" else float(metrics(vd.sum(vmask, [0])[0], vd.cols, ref)["f1"] - val)


def _targets(cfg, ref, pareto=False):
    t = cfg["esl"]["pareto" if pareto else "targets"]
    return [("det", float(x)) for x in t["det"]] if ref == "det" else [("gt_drop", float(x)) for x in t["gt_drop"]]


def indomain(cfg, vd: VData) -> list:
    """兩折交叉：測試折 f 用另一折訓練的閘門、在另一折挑 θ；兩折留出加總。每個 seed 各自算。"""
    from .analyze import metrics

    rows = []
    tab = vd.tab
    for ref in vd.refs:
        for pareto in (False, True):
            for kind, val in _targets(cfg, ref, pareto):
                for ver in VERSIONS:
                    for seed in SEEDS:
                        for rule in (("grid", "paper") if ver == "orig" else ("grid", "val")):
                            if pareto and rule == "paper":
                                continue
                            sel = {}
                            for f in (0, 1):
                                trn = vd.fold == 1 - f
                                if rule == "val":                      # 閘門只用訓練折的一半訓練，θ 在另一半挑
                                    sp = inner_split(vd.cfg, vd.ds, 1 - f)
                                    trn = np.array([sp.get(v, -1) == 1 for v in vd.videos])
                                    mid = f"adaptv_{vd.ds}_f{1 - f}_s{seed}"
                                    g = tab[(tab.model == mid) & (tab.kind == "grid")]
                                else:
                                    mid = f"{ver}_{vd.ds}_f{1 - f}_s{seed}"
                                    g = tab[(tab.model == mid) & (tab.kind == rule)]
                                if rule == "paper":
                                    sel[f] = int(g.cfg_id.iloc[0])
                                else:
                                    sel[f] = _select(vd, g.cfg_id.to_numpy(), trn, ref, _tval(vd, ref, kind, val, trn))
                            row = dict(dataset=vd.ds, ref=ref, set="pareto" if pareto else "main", target_kind=kind, target=val,
                                       version=ver, rule=rule, seed=seed, reached=all(sel[f] is not None for f in (0, 1)),
                                       cfg_f0=sel[0], cfg_f1=sel[1])
                            if row["reached"]:
                                X = vd.sum(vd.fold == 0, [sel[0]])[0] + vd.sum(vd.fold == 1, [sel[1]])[0]
                                X[vd.ig] = max(vd.sum(vd.fold == 0, [sel[0]])[0, vd.ig], vd.sum(vd.fold == 1, [sel[1]])[0, vd.ig])
                                m = metrics(X, vd.cols, ref)
                                ids = [sel[f] for f in vd.fold]
                                row.update(call_rate=float(m["call_rate"]), f1=float(m["f1"]), max_gap=int(m["max_gap"]),
                                           ms=vd.ms(ids), det_ms=vd.ms(ids, "det"), ms_free=vd.ms(ids, free=True),
                                           face_cost=sum(vd.cost(i, c)["face_cost"] for i, c in enumerate(ids)),
                                           face_frames=sum(vd.cost(i, c)["face_frames"] for i, c in enumerate(ids)),
                                           empty_cost=sum(vd.cost(i, c)["empty_cost"] for i, c in enumerate(ids)),
                                           empty_frames=sum(vd.cost(i, c)["empty_frames"] for i, c in enumerate(ids)),
                                           q0=float(tab.loc[sel[0]].q), q1=float(tab.loc[sel[1]].q))
                            rows.append(row)
    return rows


def crossdomain(cfg, vds: dict) -> list:
    """跨資料集：在來源資料集全部影片訓練（adapt）、在來源全部影片挑 θ，套到目標資料集全部影片。以偵測器為參考。"""
    from .analyze import metrics

    rows = []
    for src, tgt in (("ami", "vw300"), ("vw300", "ami")):
        vs, vt = vds[src], vds[tgt]
        for kind, val in _targets(cfg, "det"):
            for seed in SEEDS:
                mid = f"adapt_{src}_all_s{seed}"
                g = vs.tab[(vs.tab.model == mid) & (vs.tab.kind == "grid")]
                allv = np.ones(len(vs.videos), bool)
                c = _select(vs, g.cfg_id.to_numpy(), allv, "det", val)
                row = dict(source=src, target_ds=tgt, target_kind=kind, target=val, method="vigil_adapt", seed=seed, reached=c is not None, cfg=c)
                if c is not None:
                    ms_ = metrics(vs.sum(allv, [c])[0], vs.cols, "det")
                    mt = metrics(vt.sum(np.ones(len(vt.videos), bool), [c])[0], vt.cols, "det")
                    ids = [c] * len(vt.videos)
                    row.update(src_call_rate=float(ms_["call_rate"]), src_f1=float(ms_["f1"]), call_rate=float(mt["call_rate"]),
                               f1=float(mt["f1"]), ms=vt.ms(ids))
                rows.append(row)
    return rows


def crossdomain_baselines(cfg) -> list:
    """跨資料集的對照（不需訓練的方法）：在來源資料集全部影片挑參數，套到目標資料集全部影片。"""
    from . import n6cost
    from .analyze import Data, metrics, struct_max_gap

    D = {ds: Data(cfg, ds) for ds in DATASETS}
    rows, need = [], {}
    for src, tgt in (("ami", "vw300"), ("vw300", "ami")):
        ds_, dt = D[src], D[tgt]
        for kind, val in _targets(cfg, "det"):
            for meth in ("census_A", "fixed_best", "frame_diff_T"):
                ids = ds_.candidates(meth)
                ids = ids[struct_max_gap(ds_.rows().set_index("cfg_id").loc[ids].reset_index()) <= 29]
                Xs = ds_.S[0, ds_.idx(ids)] + ds_.S[1, ds_.idx(ids)]
                m = metrics(Xs, ds_.cols, "det")
                ok = np.nan_to_num(m["f1"], nan=-1) >= val - 1e-12
                row = dict(source=src, target_ds=tgt, target_kind=kind, target=val, method=meth, seed=-1, reached=bool(ok.any()))
                if ok.any():
                    c = int(ids[ok][np.lexsort((ids[ok], -m["f1"][ok], m["call_rate"][ok]))[0]])
                    mt = metrics(dt.S[0, dt.idx([c])[0]] + dt.S[1, dt.idx([c])[0]], dt.cols, "det")
                    row.update(cfg=c, src_call_rate=float(m["call_rate"][list(ids).index(c)]), src_f1=float(m["f1"][list(ids).index(c)]),
                               call_rate=float(mt["call_rate"]), f1=float(mt["f1"]))
                    need.setdefault(tgt, set()).add(c)
                rows.append(row)
    # 成本：在目標資料集重新模擬這些設定的呼叫序列
    for tgt, ids in need.items():
        ms = xcalls_ms(cfg, tgt, sorted(ids))
        for r in rows:
            if r["target_ds"] == tgt and r.get("cfg") in ms:
                r["ms"] = ms[r["cfg"]]
    return rows


def _xcalls_job(args):
    from types import SimpleNamespace

    from . import n6cost
    from .data import load_video
    from .events import all_rows
    from .stage_c import _engine, outputs_for
    from .sweep import make_refs

    cfg, ds, video, ids = args
    v = load_video(cfg, ds, video)
    eng = _engine(cfg, v, make_refs(v))
    rows = all_rows(cfg, ds)
    U = n6cost.unit_costs(ds)
    dn = n6cost.dets_count(cfg, ds, video, v.T)
    out = {}
    for cid in ids:
        r = rows.loc[cid]
        c = np.zeros(v.T, bool)
        c[outputs_for(eng, v, SimpleNamespace(**r.to_dict()))[2]] = True
        out[cid] = (n6cost.summarize(n6cost.trace(r.method, c, dn, r, U))["total"], v.T)
    return out


def xcalls_ms(cfg, ds, ids) -> dict:
    """跨資料集對照方法的每幀時間（重新模擬呼叫序列；結果快取在 <results>/vigil/xcalls_ms.json）。"""
    from ..run import run_isolated

    cp = vdir(cfg) / "xcalls_ms.json"
    cache = json.loads(cp.read_text(encoding="utf-8")) if cp.exists() else {}
    have = {c: cache[f"{ds}:{c}"] for c in ids if f"{ds}:{c}" in cache}
    ids = [c for c in ids if c not in have]
    if not ids:
        return have
    vids = [s.name for s in list_videos(cfg["datasets"][ds], PROJECT_ROOT)]
    acc = {c: [0.0, 0] for c in ids}

    def done(i, res):
        for c, (t, n) in res.items():
            acc[c][0] += t
            acc[c][1] += n
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[k] = "1"
    run_isolated(_xcalls_job, [(cfg, ds, v, ids) for v in vids], 10, done, vdir(cfg) / "_tmp_xcalls", names=vids)
    new = {c: a[0] / a[1] / 1e3 for c, a in acc.items()}
    cache.update({f"{ds}:{c}": x for c, x in new.items()})
    cp.write_text(json.dumps(cache, indent=1), encoding="utf-8")
    return {**have, **new}


def free_downscale_table(cfg) -> list:
    """主表各方法（在訓練折挑出的設定）在「硬體免費縮圖」情境下的每幀時間。"""
    from . import n6cost
    from .paper import DS, PAPER, heldout

    h = heldout(cfg)
    rows = []
    for ds in DATASETS:
        d = DS(cfg, ds)
        x = h[(h.dataset == ds) & (h.set == "main")]
        for (ref, kind, tgt), g in x.groupby(["ref", "target_kind", "target"], sort=False):
            for m in PAPER:
                r = g[g.method == m].iloc[0]
                if not r.reached:
                    continue
                ids = {0: int(r.cfg_f0), 1: int(r.cfg_f1)}
                base = d.ms(ids)
                d.U = n6cost.unit_costs(ds, True)
                d._cost = {}
                free = d.ms(ids)
                d.U = n6cost.unit_costs(ds)
                d._cost = {}
                rows.append(dict(dataset=ds, ref=ref, target_kind=kind, target=tgt, method=m, ms=base, ms_free=free,
                                 call_rate=float(r.ho_call_rate), f1=float(r.ho_f1)))
    return rows


def board_agreement(cfg, sel_rows) -> list:
    """板上（E2_vigil）和 PC int8 的閘門分數 → 在挑出的 θ、每個年齡下決策不同的比例。用板上量測的那個閘門。"""
    import pandas as pd

    from ..config import resolve_path

    N6 = PROJECT_ROOT / "results" / "n6"
    mj = N6 / "E2_vigil" / "model.json"
    if not mj.exists():
        return []
    model = json.loads(mj.read_text(encoding="utf-8"))["model"]
    hd = head(cfg, model)
    ver = model.split("_")[0]
    V = VERSIONS[ver]
    out = []
    zb, zp = [], []
    import onnxruntime as ort

    sys.path.insert(0, str(PROJECT_ROOT / "scripts" / "n6"))
    from n6_common import clip_frames, flash_meta  # noqa: E402

    sess = ort.InferenceSession(str(vdir(cfg) / "models" / model / "backbone_int8.onnx"), providers=["CPUExecutionProvider"])
    for f in sorted((N6 / "E2_vigil").glob("*_c*.csv")):
        ds, c = f.stem.split("_c")
        d = pd.read_csv(f)
        lb = clip_frames(ds, int(c), range(len(d)))
        small = np.stack([block4(x) for x in lb])
        feat = sess.run(None, {"x": gate_inputs(small, 0, len(small))})[0].astype(np.float64)
        zp.append(feat @ hd["w"].astype(np.float64) + float(hd["b"]))
        zb.append(d.z.to_numpy(np.float64))
    zb, zp = np.concatenate(zb)[1:], np.concatenate(zp)[1:]          # 第 0 幀沒有前一幀，閘門不判斷
    for r in sel_rows:
        for f in (0, 1):
            cid = r[f"cfg_f{f}"]
            if cid is None:
                continue
            tr = r["_tab"].loc[cid]
            if tr.model != model:
                continue
            L = float(tr.L)
            ages = float(hd["w_age"]) * age_of(np.arange(1, V["Amax"]), V["K"])
            db = (zb[:, None] + ages[None, :]) >= L
            dp = (zp[:, None] + ages[None, :]) >= L
            out.append(dict(model=model, dataset=r["dataset"], ref=r["ref"], target_kind=r["target_kind"], target=r["target"], fold=f,
                            L=L, frames=len(zb), ages=len(ages), decisions=int(db.size), differ=int((db != dp).sum()),
                            z_maxdiff=float(np.abs(zb - zp).max()), z_meandiff=float(np.abs(zb - zp).mean())))
    return out


def quant_agreement(cfg, vd: VData, rows) -> list:
    """int8（主結果）vs float 閘門：在留出折、挑出的 θ 下，int8 的呼叫序列裡閘門有判斷的幀，float 會不會做出不同決策。"""
    out = []
    for r in rows:
        if not r["reached"] or r["set"] != "main" or r["version"] != "adapt":
            continue
        n = dif = 0
        for i, f in enumerate(vd.fold):
            cid = r[f"cfg_f{f}"]
            tr = vd.tab.loc[cid]
            hd = head(vd.cfg, tr.model)
            z = np.load(scores_path(vd.cfg, vd.ds, vd.videos[i]))
            k = list(z["models"]).index(tr.model)
            zi, zf = z["z_int8"][k].astype(np.float64), z["z_fp32"][k].astype(np.float64)
            c = vd.calls(i, cid)
            idx = np.flatnonzero(c)
            pos = np.searchsorted(idx, np.arange(len(c)), side="left") - 1
            gap = np.arange(len(c)) - idx[np.maximum(pos, 0)]
            ev = (np.arange(len(c)) > 0) & (gap < int(tr.Amax))
            a = float(hd["w_age"]) * age_of(gap[ev], int(tr.K))
            dif += int(((zi[ev] + a) >= tr.L).astype(int).__ne__(((zf[ev] + a) >= tr.L).astype(int)).sum())
            n += int(ev.sum())
        out.append(dict(dataset=vd.ds, ref=r["ref"], target_kind=r["target_kind"], target=r["target"], rule=r["rule"], seed=r["seed"],
                        decisions=n, differ=dif))
    return out


def cmd_analyze(cfg):
    import pandas as pd

    out = vdir(cfg)
    tab = pd.read_csv(out / "configs.csv")
    vds = {ds: VData(cfg, ds, tab) for ds in DATASETS}
    # 檢查：每幀都跑（cfg 0）和主掃描的 every_frame 逐支影片相同
    chk = []
    from .sweep import part_path

    for ds, vd in vds.items():
        bad = 0
        for i, v in enumerate(vd.videos):
            z = np.load(part_path(cfg, ds, v, "main"))
            j = list(z["cfg_id"]).index(0)
            a, b = z["M"][j], vd.M[i, 0]
            bad += int(not np.allclose(a, b, rtol=0, atol=1e-6))
        chk.append(dict(dataset=ds, videos=len(vd.videos), every_frame_mismatch_videos=bad))
    rows = []
    for ds, vd in vds.items():
        rows += indomain(cfg, vd)
    R = pd.DataFrame(rows)
    R.to_csv(out / "vigil_heldout.csv", index=False)
    X = pd.DataFrame(crossdomain(cfg, vds) + crossdomain_baselines(cfg))
    X.to_csv(out / "vigil_crossdomain.csv", index=False)
    Fz = pd.DataFrame(free_downscale_table(cfg))
    Fz.to_csv(out / "free_downscale.csv", index=False)
    sel = [dict(r, _tab=tab) for r in rows if r["reached"] and r["set"] == "main"]
    BA = pd.DataFrame(board_agreement(cfg, sel))
    BA.to_csv(out / "board_agreement.csv", index=False)
    QA = pd.DataFrame(sum((quant_agreement(cfg, vd, [r for r in rows if r["dataset"] == ds]) for ds, vd in vds.items()), []))
    QA.to_csv(out / "quant_agreement.csv", index=False)
    write_md(cfg, R, X, Fz, BA, QA, pd.DataFrame(chk))


def agg_seeds(R):
    import pandas as pd

    g = R[R.set == "main"].groupby(["dataset", "ref", "target_kind", "target", "version", "rule"], sort=False)
    rows = []
    for k, x in g:
        ok = x[x.reached]
        d = dict(zip(["dataset", "ref", "target_kind", "target", "version", "rule"], k), seeds=len(x), reached=len(ok))
        for c in ("call_rate", "f1", "ms", "ms_free", "det_ms"):
            d[c] = float(ok[c].mean()) if len(ok) else np.nan
            d[c + "_sd"] = float(ok[c].std(ddof=1)) if len(ok) > 1 else np.nan
        d["max_gap"] = int(ok.max_gap.max()) if len(ok) else -1
        if len(ok):
            d["c_face_ms"] = float((ok.face_cost / ok.face_frames).mean() / 1e3)
            d["c_empty_ms"] = float((ok.empty_cost / ok.empty_frames).mean() / 1e3)
            d["p_empty"] = float((ok.empty_frames / (ok.face_frames + ok.empty_frames)).mean())
        rows.append(d)
    return pd.DataFrame(rows)


def write_md(cfg, R, X, Fz, BA, QA, chk):
    import pandas as pd

    from .paper import DSN, LB, fmt, md_table, pct, tgt_name

    A = agg_seeds(R)
    A.to_csv(vdir(cfg) / "vigil_summary.csv", index=False)
    main = pd.read_csv(vdir(cfg).parent / "paper" / "paper_main.csv")
    L = ["# VIGIL 對照方法（Khan et al., IEEE IoT-J 13(23), 2026）", "",
         "由 `python -m gate_sim.esl.vigil -c configs/base.yaml -c configs/esl.yaml -c configs/esl_w16.yaml analyze` 產生。"
         "設定與實作見 `gate_sim/esl/vigil.py` 開頭；板上成本見 `results/n6/E2_vigil.md`。", "",
         "- 每個閘門：3 個 seed（42/43/44），每折各自訓練（只用訓練折影片）、各自在訓練折挑 θ；表中是 3 個 seed 的平均 ± 標準差。",
         "- VIGIL-Adapted 的 θ 有兩種挑法：在閘門自己的訓練影片上挑（同原文的校正方式；學習式閘門在訓練過的影片上分數偏樂觀，"
         "留出 F1 會低於目標），以及在驗證集挑（訓練折分兩半，閘門只用一半訓練、θ 在另一半挑；論文主表用這個）。",
         "- 決策用 int8 閘門（板上跑的版本）的分數；每幀時間 = N6 成本模型（VIGIL 縮圖＋閘門每幀、偵測器每次呼叫）。",
         "- 檢查：每幀都跑的計數和主掃描逐支影片比對，" + "；".join(f"{DSN[r.dataset]} {r.videos} 支不同 {r.every_frame_mismatch_videos} 支" for r in chk.itertuples()) + "。", ""]
    L += ["## 1. 主結果（留出折，最長不呼叫 ≤ 29；VIGIL-Original 依原文最多連跳 3 幀）", ""]
    for (ds, ref, kind, tgt), g in A.groupby(["dataset", "ref", "target_kind", "target"], sort=False):
        L.append(f"### {DSN[ds]}，{tgt_name(ref, kind, tgt)}")
        L.append("")
        rows = []
        m = main[(main.dataset == ds) & (main.ref == ref) & ((main.target - tgt).abs() < 1e-9)]
        for r in m.itertuples():
            if r.method not in ("every_frame", "fixed_best", "frame_diff_T", "census_A"):
                continue
            rows.append({"方法": LB[r.method], "達標": "✓" if r.reached else "✗", "呼叫率": pct(r.call_rate, 2) if r.reached else "",
                         "F1": fmt(r.f1) if r.reached else "", "每幀（ms）": fmt(r.ms) if r.reached else ""})
        for r in g.itertuples():
            if r.version == "orig" and r.rule == "grid":
                continue
            name = vname(r.version, r.rule)
            if r.reached == 0:
                rows.append({"方法": name, "達標": f"✗（0/{r.seeds}）"})
                continue
            sd = lambda c, d=3, p=False: (pct(getattr(r, c), 2) + f" ± {100 * getattr(r, c + '_sd'):.2f}" if p else f"{getattr(r, c):.{d}f} ± {getattr(r, c + '_sd'):.{d}f}")  # noqa: E731
            rows.append({"方法": name, "達標": f"✓（{r.reached}/{r.seeds}）", "呼叫率": sd("call_rate", p=True), "F1": sd("f1"), "每幀（ms）": sd("ms")})
        L.append(md_table(rows, ["方法", "達標", "呼叫率", "F1", "每幀（ms）"]))
        L.append("")
    L += ["## 2. 跨資料集（在來源資料集訓練／挑參數，直接套到目標資料集；偵測器為參考）", "",
          "VIGIL-Adapted 用來源資料集全部影片訓練（3 個 seed）；census A、fixed、frame_diff＋逾時在來源資料集全部影片挑參數。"
          "「目標 F1」是套到目標資料集後實際的 F1（可能低於目標）。", ""]
    xr = []
    for (src, tgt_ds, val, meth), g in X.groupby(["source", "target_ds", "target", "method"], sort=False):
        ok = g[g.reached]
        name = LBV["adapt"] if meth == "vigil_adapt" else LB[meth]
        if not len(ok):
            xr.append({"來源 → 目標": f"{DSN[src]} → {DSN[tgt_ds]}", "目標": f"F1 ≥ {val:g}", "方法": name, "來源上達標": "✗"})
            continue
        f = lambda c: (f"{ok[c].mean():.3f}" + (f" ± {ok[c].std(ddof=1):.3f}" if len(ok) > 1 else ""))  # noqa: E731
        p = lambda c: (f"{100 * ok[c].mean():.2f}%" + (f" ± {100 * ok[c].std(ddof=1):.2f}" if len(ok) > 1 else ""))  # noqa: E731
        xr.append({"來源 → 目標": f"{DSN[src]} → {DSN[tgt_ds]}", "目標": f"F1 ≥ {val:g}", "方法": name,
                   "來源上達標": f"✓（{len(ok)}/{len(g)}）", "目標呼叫率": p("call_rate"), "目標 F1": f("f1"),
                   "目標上 ≥ 目標值": f"{int((ok.f1 >= val - 1e-12).sum())}/{len(ok)}", "每幀（ms）": f("ms") if "ms" in ok and ok.ms.notna().all() else "—"})
    L.append(md_table(xr, ["來源 → 目標", "目標", "方法", "來源上達標", "目標呼叫率", "目標 F1", "目標上 ≥ 目標值", "每幀（ms）"]))
    L += ["", "## 3. 敏感度：「硬體免費縮圖」情境（相機前處理硬體另外輸出閘門要的縮圖）", "",
          "frame_diff、Statues、VIGIL 不用再讀整張畫面：16×16 差分只做比對、Statues 只做相減＋連通標記、VIGIL 只做組輸入＋NPU＋線性層"
          "（都是板上實測）；census 本來就只讀框邊，不受影響。呼叫序列不變，只換單位成本。", ""]
    fr = []
    for (ds, ref, kind, tgt), g in Fz.groupby(["dataset", "ref", "target_kind", "target"], sort=False):
        for r in g.itertuples():
            fr.append({"資料集": DSN[ds], "目標": tgt_name(ref, kind, tgt), "方法": LB[r.method], "每幀（ms）": fmt(r.ms), "免費縮圖（ms）": fmt(r.ms_free)})
        for r in A[(A.dataset == ds) & (A.ref == ref) & ((A.target - tgt).abs() < 1e-9) & (A.reached > 0)].itertuples():
            if r.version == "orig" and r.rule == "grid":
                continue
            nm = vname(r.version, r.rule)
            fr.append({"資料集": DSN[ds], "目標": tgt_name(ref, kind, tgt), "方法": nm, "每幀（ms）": fmt(r.ms), "免費縮圖（ms）": fmt(r.ms_free)})
    L.append(md_table(fr, ["資料集", "目標", "方法", "每幀（ms）", "免費縮圖（ms）"]))
    L += ["", "## 4. 量化與板上一致性", ""]
    if len(QA):
        q = QA.groupby(["dataset", "ref", "target_kind", "target", "rule"], sort=False).agg(decisions=("decisions", "sum"),
                                                                                           differ=("differ", "sum")).reset_index()
        L.append("int8（主結果）vs float 閘門：留出折上、挑出的 θ，閘門有判斷的幀中決策不同的比例（VIGIL-Adapted，3 個 seed 合計）。")
        L.append("")
        L.append(md_table([{"資料集": DSN[r.dataset], "目標": tgt_name(r.ref, r.target_kind, r.target), "版本": vname("adapt", r.rule),
                            "判斷次數": f"{r.decisions:,}", "決策不同": f"{r.differ:,}（{100 * r.differ / max(r.decisions, 1):.3f}%）"}
                           for r in q.itertuples()], ["資料集", "目標", "版本", "判斷次數", "決策不同"]))
        L.append("")
    if len(BA):
        L.append(f"板上 NPU vs PC int8（閘門 `{BA.model.iloc[0]}`，AMI 重播片段 {BA.frames.iloc[0]} 幀 × {BA.ages.iloc[0]} 個年齡）：")
        L.append("")
        L.append(md_table([{"目標": tgt_name(r.ref, r.target_kind, r.target), "用在留出折": r.fold, "決策數": f"{r.decisions:,}",
                            "決策不同": f"{r.differ}（{100 * r.differ / r.decisions:.3f}%）", "z 最大差": f"{r.z_maxdiff:.4f}"} for r in BA.itertuples()],
                          ["目標", "用在留出折", "決策數", "決策不同", "z 最大差"]))
        L.append("")
    (vdir(cfg) / "VIGIL.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L[:80]), flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("-c", "--config", action="append", required=True)
    ap.add_argument("cmd", choices=["frames", "train", "scores", "sweep", "analyze"])
    ap.add_argument("--workers", type=int, default=8)
    args, rest = ap.parse_known_args(argv)
    cfg = load_config(args.config)
    if args.cmd == "frames":
        cmd_frames(cfg, args.workers)
    elif args.cmd == "train":
        cmd_train(cfg, rest[0] if rest else None)
    elif args.cmd == "scores":
        cmd_scores(cfg, args.workers)
    elif args.cmd == "sweep":
        cmd_sweep(cfg, args.workers)
    elif args.cmd == "analyze":
        cmd_analyze(cfg)
    else:
        raise SystemExit(f"{args.cmd}: not implemented yet")
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
