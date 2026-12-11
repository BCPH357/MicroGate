"""產生 results/esl/ESL_RESULTS.md 與 Pareto 草圖（所有數字都從 results/esl 底下的 CSV / npz 讀）。

用法：python -m gate_sim.esl.report -c configs/base.yaml -c configs/esl.yaml
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import PROJECT_ROOT, load_config, resolve_path
from .analyze import CONSTRAINTS, LABEL, esl_out, main_methods
from .data import load_threshold

DS_NAME = {"ami": "AMI", "chokepoint": "ChokePoint", "vw300": "300-VW"}
REF_NAME = {"det": "偵測器（每幀 YOLO）", "gt": "人工標註"}
CON_NAME = {"cap30": "加限制（結構上限：N ≤ 30 且 Ne ≤ 30，最長連續不呼叫 ≤ 29 幀，R = 30）", "free": "不加限制"}
# 圖表配色（dataviz 參考調色盤，淺色模式）；fixed 用中性灰當參考線
STYLE = {
    "fixed_best": ("#52514e", "s", (0, (4, 2))), "frame_diff": ("#eb6834", "v", "-"), "statues": ("#1baf7a", "^", "-"),
    "frame_diff_T": ("#eb6834", "v", "-"), "statues_T": ("#1baf7a", "^", "-"),      # 逾時版只出現在加限制那一側，沿用同色
    "orb_ncc": ("#eda100", "D", "-"), "kalman": ("#e87ba4", "P", "-"), "D*": ("#008300", "X", "-"),
    "census_A": ("#6250d6", "o", "-"), "census_B": ("#e34948", "o", "-"), "census_v2": ("#2a78d6", "o", "-"),
}


def f3(x):
    return "—" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.3f}"


def pct(x):
    return "—" if x is None or not np.isfinite(x) else f"{100 * x:.1f}%"


def gapfmt(x):
    return "—" if x is None or not np.isfinite(x) else f"{int(x)}"


# ---------- Pareto 圖 ----------
def pareto_plots(cfg, ho: pd.DataFrame, out: Path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter

    plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#8a8984", "axes.labelcolor": "#0b0b0b",
                         "xtick.color": "#52514e", "ytick.color": "#52514e", "axes.spines.top": False,
                         "axes.spines.right": False, "font.family": ["Microsoft JhengHei", "DejaVu Sans"],
                         "axes.unicode_minus": False})
    files = []
    for (ds, ref), g in ho[ho.set == "pareto"].groupby(["dataset", "ref"], sort=False):
        fig, axes = plt.subplots(1, 2, figsize=(10, 4.8), sharey=True)
        rows = []
        for ax, cname in zip(axes, CONSTRAINTS):
            for mth in main_methods(cname):
                s = g[(g.constraint == cname) & (g.method == mth) & g.reached].sort_values("ho_call_rate")
                if s.empty:
                    continue
                c, mk, ls = STYLE[mth]
                hero = mth == "census_v2"
                ax.plot(s.ho_call_rate, s.ho_f1, color=c, marker=mk, ms=5 if not hero else 6, lw=2.2 if hero else 1.4,
                        ls=ls, label=LABEL[mth], zorder=3 if hero else 2, mec="#fcfcfb", mew=0.8)
                for r in s.itertuples():
                    rows.append({"dataset": ds, "ref": ref, "constraint": cname, "method": mth, "target": r.target,
                                 "ho_call_rate": r.ho_call_rate, "ho_f1": r.ho_f1, "ho_max_gap": r.ho_max_gap})
            ax.set_xscale("log")
            ax.xaxis.set_major_locator(FixedLocator([0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0]))
            ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{100 * x:g}%"))
            ax.xaxis.set_minor_formatter(NullFormatter())
            ax.grid(True, which="major", color="#e6e5e0", lw=0.6)
            ax.set_xlabel("留出折呼叫率（對數軸）")
            ax.set_title(CON_NAME[cname], fontsize=9, color="#52514e")
        axes[0].set_ylabel("留出折 F1" + ("（對偵測器）" if ref == "det" else "@0.5（對人工標註）"))
        h, lab = axes[0].get_legend_handles_labels()
        h2, lab2 = axes[1].get_legend_handles_labels()
        for hh, ll in zip(h2, lab2):
            if ll not in lab:
                h.append(hh)
                lab.append(ll)
        fig.legend(h, lab, loc="lower center", ncol=4, frameon=False, fontsize=8)
        fig.suptitle(f"{DS_NAME[ds]}：參考答案 = {REF_NAME[ref]}；每點 = 一個品質目標在訓練折挑參數後的留出結果", fontsize=9.5)
        fig.tight_layout(rect=(0, 0.17, 1, 0.95))
        p = out / f"pareto_{ds}_{ref}.png"
        fig.savefig(p, dpi=150)
        plt.close(fig)
        pd.DataFrame(rows).to_csv(out / f"pareto_{ds}_{ref}.csv", index=False)
        files.append(p)
    return files


# ---------- 各段落 ----------
def sec_setup(cfg, L):
    e = cfg["esl"]
    mf = load_threshold(cfg)
    L += ["## 設定", "",
          "- 偵測器：YOLOv8n-Face 320 INT8（`models/yolov8n_face_320/yolov8n_face_320_qdq_int8_stedgeai.onnx`，和 `results/stedgeai/` 編譯的同一個檔），"
          "conf 0.5、NMS IoU 0.5，onnxruntime CPU。",
          "- 前處理：長邊縮到 320（`ceil`、INTER_LINEAR）→ letterbox 置中補邊值 114；和 INT8 量化校正時 ultralytics 的流程逐位元相同"
          "（`scripts/esl/verify_letterbox.py` → `@@BASE@@/logs/verify_letterbox.log`，13 種解析度全部相同）。",
          "- census / 差分都讀這張 320×320 RGB：census 讀點時用 OpenCV BT.601 定點公式換算亮度（快取裡的 `y320.npy` 是同一個換算的結果）；"
          "16×16 粗略差分 = 320 亮度每 20×20 區塊整數平均；Statues 式 = 每 2×2 整數平均成 160×160。框座標 = 偵測器輸入座標。",
          f"- 最小評估臉尺寸：框寬 ≥ {mf['wmin_px']:.2f} px（320 輸入）；小於門檻的參考框與輸出框都不評估（見 0c）"
          + ("；這個門檻由設定檔指定（`configs/esl_w16.yaml`），依 0c 補充的召回率分析。" if mf.get("source") == "config" else "。"),
          "- 分折（2 折）：AMI 依會議（10 場，5/5）、ChokePoint 依門口（P1 / P2）、300-VW 依影片並依官方類別分層（沒有受試者編號，同一人可能跨折）。",
          f"- 挑參數：只看訓練折；達到品質目標的設定中選呼叫率最低者。主結果只從「結構上最長連續不呼叫 ≤ {e['max_gap']} 幀」的設定中挑"
          f"（所有方法都在距上次呼叫滿 N 幀〔有臉〕或 Ne 幀〔沒臉〕時強制呼叫，即 N ≤ {e['max_gap'] + 1} 且 Ne ≤ {e['max_gap'] + 1}；"
          f"Dat 2026 的 R-refresh，R = {e['max_gap'] + 1}，和資料無關）；不加限制的版本列為補充。留出折 = 兩折各用另一折挑的設定，計數加總。",
          "- frame_diff、Statues 原版沒有逾時，達不到最長不呼叫限制；主結果改用「有逾時」版（沒觸發時距上次呼叫滿 N 幀強制重跑，"
          "N ∈ {2…30}，參數同樣只在訓練折挑），補充（不加限制）保留原版。",
          "- 品質：以人工標註為參考 = F1@IoU0.5（逐幀匈牙利一對一，所有影片計數加總）；以偵測器為參考 = 一致性（輸出框被每幀偵測證實的比例）"
          "與反向一致性（每幀偵測被輸出涵蓋的比例）的調和平均（同一個 F1 公式）。",
          f"- 目標：以偵測器為參考 = {', '.join(str(x) for x in e['targets']['det'])}；以人工標註為參考 = 訓練折每幀都跑的 F1 減 "
          f"{', '.join(str(x) for x in e['targets']['gt_drop'])}。",
          "- 最壞情況指標：最長連續不呼叫幀數（留出影片中的最大值）、殘留框比例（沒有參考臉、也沒有不評估區域的幀中，仍輸出被算成 FP 的框的比例）、"
          "新臉延遲（步驟 4）。", ""]


def sec_step0(cfg, L):
    out = esl_out(cfg)
    root = resolve_path(cfg["paths"]["cache_dir"]) / cfg["detector"]["name"]
    L += ["## 步驟 0", "", "### 0a 偵測快取", ""]
    rows = []
    for ds in cfg["esl"]["datasets"]:
        metas = [json.loads(Path(p).read_text(encoding="utf-8")) for p in glob.glob(str(root / ds / "*" / "meta.json"))]
        nb = 0
        for m in metas:
            nb += len(np.load(root / ds / m["video"] / "dets.npz")["frame"])
        rows.append(f"| {DS_NAME[ds]} | {len(metas)} | {sum(m['n_frames'] for m in metas):,} | {nb:,} |")
    L += ["| 資料集 | 影片 | 幀 | YOLO 框（conf ≥ 0.5） |", "|---|---|---|---|"] + rows
    L += ["", "來源：`cache/yolov8n_face_320/<ds>/<video>/{meta.json, dets.npz}`；建置紀錄 `@@BASE@@/logs/0a_cache.log`。", ""]
    L += ["### 0b 標註換算係數", "", "| 資料集 | a1 | a2 | a3 | a4 | 用到的幀 | 說明 |", "|---|---|---|---|---|---|---|"]
    for ds in ("chokepoint", "vw300"):
        c = json.loads((root / ds / "gt_calib.json").read_text(encoding="utf-8"))
        note = "眼睛粗略框；只用兩眼距 ≥ 40 px 的臉" if ds == "chokepoint" else "68 點外接框"
        L.append(f"| {DS_NAME[ds]} | {c['a1']:+.3f} | {c['a2']:+.3f} | {c['a3']:+.3f} | {c['a4']:+.3f} | {c['n_frames_used']:,} | {note} |")
    L += ["", "box = [x1 + a1·w, y1 + a2·h, x2 + a3·w, y2 + a4·h]（相對標註框寬高；「標註一張臉、YOLO 一個框、IoU > 0.3」的幀上取中位數）。"
          "逐影片的命中率：`results/esl/chokepoint/DETECTOR_VS_GT.md`、`results/esl/vw300/DETECTOR_VS_GT.md`；係數檔 `cache/yolov8n_face_320/<ds>/gt_calib.json`。", ""]
    mf = json.loads((root / "min_face.json").read_text(encoding="utf-8"))
    L += ["### 0c 最小評估臉尺寸", "",
          f"ChokePoint「兩眼距 ≥ {mf['min_iod_px']:.0f} px」（原圖 800×600）→ 眼睛粗略框寬 2·IOD = {mf['eye_box_width_orig_px']:.0f} px → "
          f"換算成 YOLO 框寬 × (1 + a3 − a1) = {mf['box_width_orig_px']:.1f} px → 縮到 320 輸入（× {mf['chokepoint_scale_to_320']:.2f}）= "
          f"**{mf['wmin_px']:.2f} px**（正規化 {mf['wmin_norm']:.4f}）。三個資料集、兩種參考答案共用；BlazeFace 版本沒有重跑，門檻本身和偵測器無關"
          "（定義在偵測器輸入座標上）。ChokePoint 不再整幀排除，改成逐框不評估。來源：`cache/yolov8n_face_320/min_face.json`。", ""]
    th = load_threshold(cfg)
    if th.get("source") == "config":
        L += [f"**本版本的評估門檻 = {th['wmin_px']:g} px**（`configs/esl_w16.yaml`），依下方召回率分析：300-VW 召回率 ≥ 0.9 的最小框寬"
              " 16 px（ChokePoint 8 px），兩個資料集共用。上面 34 px 的推導保留作對照；34 px 版本的完整結果在 `@@BASE@@/ESL_RESULTS.md`。"
              "0b 換算係數兩個版本相同；0d 不評估區域依本版門檻重算。", ""]
    sr = base_out(cfg) / "0c_recall_vs_size.md"
    if sr.exists():
        md = sr.read_text(encoding="utf-8").splitlines()
        i = next(j for j, x in enumerate(md) if x.startswith("逐區間"))
        L += ["**補充：YOLO 召回率 vs 臉大小**（`@@BASE@@/0c_recall_vs_size.md`）", ""] + md[2:i] + \
             ["![recall vs size](@@RELBASE@@/0c_recall_vs_size.png)", ""]
    md = (out / "0d_unlabeled_faces.md").read_text(encoding="utf-8").splitlines()
    L += ["### 0d 沒標到的臉（不評估區域）", ""] + md[2:] + [""]


def sec_step2(cfg, L, ho, ef, sens, figs):
    L += ["## 步驟 2 主掃描（原始幀率、留出折）", ""]
    L += ["每幀都跑的品質（兩折合計）：", "", "| 資料集 | 參考答案 | F1 | 一致性 | 反向一致性 | mean_iou | 殘留框 | 第 0 / 1 折 F1 |", "|---|---|---|---|---|---|---|---|"]
    for r in ef.itertuples():
        L.append(f"| {DS_NAME[r.dataset]} | {REF_NAME[r.ref]} | {f3(r.all_f1)} | {f3(r.all_consistency)} | {f3(r.all_reverse)} | "
                 f"{f3(r.all_mean_iou)} | {pct(r.all_stale)} | {f3(r.train0_f1)} / {f3(r.train1_f1)} |")
    L += ["", "來源：`results/esl/step2/every_frame.csv`。每幀都跑時以偵測器為參考的 F1 = 1（定義）。", ""]
    for cname in ("cap30", "free"):
        L += [f"### 留出折結果：{CON_NAME[cname]}" + ("（主結果）" if cname == "cap30" else "（補充）"), ""]
        for (ds, ref), g in ho[(ho.set == "main") & (ho.constraint == cname)].groupby(["dataset", "ref"], sort=False):
            tg = sorted(g.target.unique())
            tl = [(f"F1 ≥ {t:.2f}" if ref == "det" else f"每幀 F1 − {t:.2f}") for t in tg]
            L += [f"**{DS_NAME[ds]}，參考答案 = {REF_NAME[ref]}**（每格：呼叫率 / F1 / 最長不呼叫；— = 訓練折沒有設定達標）", "",
                  "| 方法 | " + " | ".join(tl) + " |", "|---|" + "---|" * len(tg)]
            for mth in main_methods(cname) + ["C+D*", "O+D*"]:
                cells = []
                for t in tg:
                    r = g[(g.method == mth) & (g.target == t)]
                    if r.empty or not bool(r.reached.iloc[0]):
                        cells.append("—")
                        continue
                    r = r.iloc[0]
                    cells.append(f"{pct(r.ho_call_rate)} / {f3(r.ho_f1)} / {gapfmt(r.ho_max_gap)}")
                L.append(f"| {LABEL[mth]} | " + " | ".join(cells) + " |")
            L.append("")
        L += ["每個設定的參數、訓練折數值、一致性／反向一致性、mean_iou、殘留框、另一種參考答案下的品質：`results/esl/step2/heldout_all.csv`"
              "（`set = main`）。", ""]
    L += ["### Pareto（交叉驗證）", "",
          "每一點 = 一個品質目標：在訓練折挑參數，畫留出折的（呼叫率, F1）。左 = 加限制（主結果）、右 = 不加限制（補充）。"
          "數值：`results/esl/step2/pareto_<ds>_<ref>.csv`。", ""]
    for p in figs:
        L += [f"![{p.stem}](step2/{p.name})", ""]
    L += ["### 參數敏感度（C+D*，主要目標、加限制）", "",
          "在各折挑出的 C+D* 設定上，一次只改一個參數（其他固定），報留出折的呼叫率與 F1。★ = 挑出的值（兩折不同時標折號）。", ""]
    for (ds, ref), g in sens.groupby(["dataset", "ref"], sort=False):
        L += [f"**{DS_NAME[ds]}，{REF_NAME[ref]}**", "", "| 參數 | 值 | 呼叫率 | F1 | 最長不呼叫 |", "|---|---|---|---|---|"]
        for r in g.itertuples():
            star = "★" if (r.is_selected_f0 and r.is_selected_f1) else ("★0" if r.is_selected_f0 else ("★1" if r.is_selected_f1 else ""))
            L.append(f"| {r.param} | {r.value:g}{star} | {pct(r.ho_call_rate)} | {f3(r.ho_f1)} | {gapfmt(r.ho_max_gap)} |")
        L.append("")
    L += ["來源：`results/esl/step2/sensitivity.csv`。", ""]


def sec_step3(cfg, L, abl):
    L += ["## 步驟 3 消融（留出折，依影片重抽 1000 次，95% CI）", "",
          "每對方法各自在訓練折挑參數（同一個目標）；每支影片用它當留出時挑出的設定。呼叫比 = 方法 / 對照的呼叫次數（< 1 = 方法比較省）。", ""]
    for cname in ("cap30", "free"):
        L += [f"### {CON_NAME[cname]}" + ("（主結果）" if cname == "cap30" else "（補充）"), "",
              "| 資料集 | 參考 | 目標 | 比較 | 呼叫比 [95% CI] | F1 方法 / 對照 | ΔF1 [95% CI] |", "|---|---|---|---|---|---|---|"]
        for r in abl[abl.constraint == cname].itertuples():
            tl = f"{r.target:.2f}" if r.ref == "det" else f"−{r.target:.2f}"
            comp = f"{LABEL[r.method]} vs {LABEL[r.baseline]}"
            if not r.reached:
                L.append(f"| {DS_NAME[r.dataset]} | {r.ref} | {tl} | {comp} | 達不到 | — | — |")
                continue
            L.append(f"| {DS_NAME[r.dataset]} | {r.ref} | {tl} | {comp} | {r.call_ratio:.3f} [{r.call_ratio_lo:.3f}, {r.call_ratio_hi:.3f}] | "
                     f"{r.f1_a:.3f} / {r.f1_b:.3f} | {r.f1_diff:+.4f} [{r.f1_diff_lo:+.4f}, {r.f1_diff_hi:+.4f}] |")
        L.append("")
    L += ["來源：`results/esl/step3/ablation.csv`（含各自的呼叫率與 CI）。", ""]


def sec_step4(cfg, L):
    p = esl_out(cfg) / "step4" / "latency_summary.csv"
    if not p.exists():
        L += ["## 步驟 4 新臉延遲", "", "（尚未產生）", ""]
        return
    s = pd.read_csv(p)
    ev = json.loads((esl_out(cfg) / "step4" / "events.json").read_text(encoding="utf-8"))
    L += ["## 步驟 4 新臉延遲（ChokePoint 真實進場事件）", "",
          f"進場事件：連續 ≥ {cfg['esl']['event_gap']} 幀沒有（≥ 門檻）參考臉之後，第一張臉出現。參考臉 = 換算後標註 ∪ 0d 不評估區域。"
          f"ChokePoint 共 {ev['chokepoint']['gt']} 個事件（以 YOLO 每幀結果為參考臉時 {ev['chokepoint']['det']} 個）。"
          "延遲 = 從臉出現到輸出框和參考臉 IoU ≥ 0.5 的幀數；在臉消失前都沒對上 = 漏掉。每個方法用留出折挑出的設定（各折不同）。"
          "理論上限 = 沒臉狀態下最長多久一定會呼叫（D 型、census A、orb_ncc、kalman = Ne；fixed_skip、frame_diff / Statues 逾時版 = N；"
          "frame_diff、Statues 原版沒有上限），"
          "若偵測器在臉出現後的第一次呼叫沒抓到，延遲會超過上限。", ""]
    for cname in ("cap30", "free"):
        for ref in ("gt", "det"):
            g = s[(s.dataset == "chokepoint") & (s.kind == "gt") & (s.constraint == cname) & (s.sel_ref == ref)]
            if g.empty:
                continue
            L += [f"**{CON_NAME[cname]}；參數依「{REF_NAME[ref]}」主要目標挑選**", "",
                  "| 方法 | 事件 | 漏掉 | 中位數 | P95 | 最大 | 理論上限 | 超過上限 | 最長不呼叫 |", "|---|---|---|---|---|---|---|---|---|"]
            show = {"every_frame"} | set(main_methods(cname)) | {"C+D*", "O+D*"}
            for r in g[g.method.isin(show)].itertuples():
                L.append(f"| {LABEL.get(r.method, r.method)} | {r.n_events} | {r.n_missed} | {r.median:g} | {r.p95:g} | {r.max:g} | "
                         f"{r.bound} | {gapfmt(r.n_over_bound)} | {gapfmt(r.max_gap)} |")
            L.append("")
    L += ["以 YOLO 每幀結果定義事件（三個資料集）的延遲、其他目標：`results/esl/step4/latency_summary.csv`；逐事件：`results/esl/step4/latency_events.csv`。", ""]


def sec_orb_ops(cfg, L):
    p = esl_out(cfg) / "orb_ops" / "orb_ops_summary.csv"
    if not p.exists():
        return
    df = pd.read_csv(p)
    prim = {"det": float(cfg["esl"]["targets"]["primary_det"]), "gt": float(cfg["esl"]["targets"]["primary_gt_drop"])}
    df = df[df.apply(lambda r: abs(r.target - prim[r.ref]) < 1e-9, axis=1)]
    o = cfg["methods"]["orb_ncc"]
    L += ["## orb_ncc 每幀運算量（實測，給 N6 成本估計用）", "",
          f"每支影片用它當留出折時挑出的 orb_ncc 設定重跑（決策與輸出和主掃描逐幀相同），逐幀記錄。LK 視窗 {o['lk_win']}×{o['lk_win']}、"
          f"{int(o['lk_levels']) + 1} 層金字塔、每點正向＋反向各一次、迭代上限 20 / eps 0.03；NCC 把框內區塊縮到 {o['ncc_size']}×{o['ncc_size']}。"
          "OpenCV 不回報 LK 迭代次數：每 10 個追蹤幀抽 1 幀，對每個點找最小的迭代上限 m 使結果和上限 20 相同（= 每層都在 m 次內收斂，"
          "總迭代 ≤ 層數 × m）。讀取 byte 用步驟 5 的公式（RGB888 每像素 3 B），追蹤幀 = LK 點數 × 視窗² × 4 × 層數 × 3 B + NCC 區塊 × 3 B；"
          "逾時幀直接呼叫偵測器，不算追蹤。主要目標（偵測器 F1 ≥ 0.95；人工標註 每幀 F1 − 0.02）。", "",
          "| 資料集 | 參考 | 限制 | 呼叫率 | 追蹤幀比例 | LK 點／追蹤幀（平均 / P95 / 最大） | 每點每層迭代上限 m（正 / 反） | "
          "NCC 次／追蹤幀 | NCC 讀取 px／次 | ORB 點／次 | 讀取／追蹤幀（平均 / P95） | 相對 307 KB |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in df.itertuples():
        L.append(f"| {DS_NAME[r.dataset]} | {r.ref} | {r.constraint} | {pct(r.call_rate)} | {pct(r.track_frame_rate)} | "
                 f"{r.lk_pts_per_track_frame:.1f} / {r.lk_pts_p95:.0f} / {r.lk_pts_max:.0f} | {r.lk_it_per_pt_fwd:.2f} / {r.lk_it_per_pt_bwd:.2f} | "
                 f"{r.ncc_per_track_frame:.2f} | {r.ncc_px_per_cmp:,.0f} | {r.orb_kps_per_run:.1f} | "
                 f"{r.bytes_track_frame_mean / 1e3:,.0f} / {r.bytes_track_frame_p95 / 1e3:,.0f} KB | {r.bytes_track_frame_mean / 307200:.2f}× |")
    L += [""]
    if "lk_calls_per_track_frame" in df.columns and df.lk_calls_per_track_frame.notna().any():
        o = cfg["methods"]["orb_ncc"]
        L += ["**建金字塔與梯度（P3 補上；像素數）**", "",
              "三種做法：(1) 照 OpenCV：每次 `calcOpticalFlowPyrLK`（每張臉正反向各一次）對兩張影像各建金字塔第 1.."
              f"{o['lk_levels']} 層（pyrDown），並對前一張影像的每層算 Scharr 梯度；每次 ORB detect 對整張影像建 {o['orb_nlevels']} 層"
              f"（scale {o['orb_scale']}），FAST 跑在每層整張影像上。(2) 整張畫面、跨幀重用：每幀只對這一幀建一次 LK 金字塔與梯度。"
              f"(3) 只算框附近：每張臉、每層只算追蹤點外框外擴 lk_win//2 + 2 px 的區域（兩張影像，不跨幀重用，上限估計）；"
              "ORB 只算框外擴 edgeThreshold 的區域，FAST 只跑框內。板上成本模型用 (3)。", "",
              "| 資料集 | 參考 | 限制 | LK 呼叫／追蹤幀 | LK 金字塔 px／追蹤幀（OpenCV / 框附近） | LK 梯度 px／追蹤幀（OpenCV / 框附近） | "
              "LK 金字塔＋梯度 px／幀（OpenCV / 重用 / 框附近） | ORB 金字塔 px／次（整張 / 框附近） | ORB FAST px／次（整張 / 框附近） |",
              "|---|---|---|---|---|---|---|---|---|"]
        for r in df[df.lk_calls_per_track_frame.notna()].itertuples():
            pf = lambda a, b: f"{a / 1e3:,.1f} / {b / 1e3:,.1f} k"  # noqa: E731
            L.append(f"| {DS_NAME[r.dataset]} | {r.ref} | {r.constraint} | {r.lk_calls_per_track_frame:.2f} | "
                     f"{pf(r.lk_pyr_px_opencv_per_track_frame, r.lk_pyr_px_roi_per_track_frame)} | "
                     f"{pf(r.lk_grad_px_opencv_per_track_frame, r.lk_grad_px_roi_per_track_frame)} | "
                     f"{(r.lk_pyr_px_opencv_per_frame + r.lk_grad_px_opencv_per_frame) / 1e3:,.1f} / "
                     f"{(r.lk_pyr_px_cached_per_frame + r.lk_grad_px_cached_per_frame) / 1e3:,.1f} / "
                     f"{(r.lk_pyr_px_roi_per_frame + r.lk_grad_px_roi_per_frame) / 1e3:,.1f} k | "
                     f"{pf(r.orb_pyr_px_full_per_run, r.orb_pyr_px_roi_per_run)} | {pf(r.orb_fast_px_full_per_run, r.orb_fast_px_roi_per_run)} |")
        L += [""]
    L += ["全部目標與欄位（ORB 讀取區域、呼叫幀讀取量、抽樣幀數、各做法逐項像素數）：`results/esl/orb_ops/orb_ops_summary.csv`；"
          "逐幀：`results/esl/orb_ops/<ds>/<video>.npz`。", ""]


def sec_step5(cfg, L):
    p = esl_out(cfg) / "step5_read_volume.csv"
    df = pd.read_csv(p)
    L += ["## 步驟 5 讀取量（公式）", "",
          "以偵測器輸入 320×320×3 = 307,200 B 為基準；影像在記憶體裡是 RGB888，讀一個像素 = 3 B（census 讀點時才換算亮度）。", "",
          "| 方法 | 每幀讀取（公式） | 每幀讀取 | 佔 307,200 B | 常駐緩衝（公式） | 常駐緩衝 |", "|---|---|---|---|---|---|"]
    for r in df.itertuples():
        L.append(f"| {r.method} | {r.read_formula} | {r.read_bytes:,.0f} B | {pct(r.read_bytes / 307200)} | {r.buffer_formula} | {r.buffer_bytes:,.0f} B |")
    L += ["", "來源：`results/esl/step5_read_volume.csv`（`gate_sim/esl/report.py` 的 `read_volume()`）。", ""]


def read_volume(cfg) -> pd.DataFrame:
    """步驟 5：讀取量公式（每張臉、每幀）。"""
    S = 320
    full = S * S * 3
    o = cfg["methods"]["orb_ncc"]
    win, lv, npts = int(o["lk_win"]), int(o["lk_levels"]), int(o["orb_nfeatures"])
    rows = []
    for K in (20, 32):
        rows.append(dict(method=f"census K={K}（每張臉）", read_formula=f"K × 25 px × 3 B = {K}×75", read_bytes=K * 75,
                         buffer_formula=f"K × (3 B census 碼 + 4 B 座標) = {K}×7", buffer_bytes=K * 7))
    rows.append(dict(method="16×16 粗略差分（20×20 區塊平均）", read_formula="320×320 px × 3 B（整張讀一次）", read_bytes=full,
                     buffer_formula="16×16 × 1 B（上一次偵測當下的區塊平均）", buffer_bytes=256))
    rows.append(dict(method="Statues 式（2×2 平均 → 160×160）", read_formula="320×320 px × 3 B（整張讀一次）", read_bytes=full,
                     buffer_formula="160×160 × 1 B 前一幀（另需 160×160 標記暫存）", buffer_bytes=160 * 160))
    lk = win * win * 4 * (lv + 1) * 3
    rows.append(dict(method=f"orb_ncc（每張臉，{npts} 點）",
                     read_formula=f"點數 × {win}² px × 4（前後幀 × 正反向）× {lv + 1} 層 × 3 B + 框內 NCC 區塊（框面積 × 3 B）",
                     read_bytes=npts * lk + 80 * 80 * 3,
                     buffer_formula="前一幀亮度 320×320 B（LK 要前後兩幀）+ 24×24 float NCC 模板",
                     buffer_bytes=S * S + 24 * 24 * 4))
    rows.append(dict(method="kalman（每張臉）", read_formula="不讀影像", read_bytes=0, buffer_formula="8 維狀態 + 8×8 共變異（float32）",
                     buffer_bytes=(8 + 64) * 4))
    rows.append(dict(method="fixed_skip", read_formula="不讀影像", read_bytes=0, buffer_formula="—", buffer_bytes=0))
    df = pd.DataFrame(rows)
    df["ratio_to_det_input"] = df.read_bytes / full
    return df


def rel_path(p) -> str:
    try:
        return Path(p).resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return Path(p).as_posix()


def base_out(cfg) -> Path:
    """共用檔案（0c 召回率分析、快取與主掃描 log）所在的結果資料夾。"""
    b = cfg["esl"].get("base_results_dir")
    return resolve_path(b) if b else esl_out(cfg)


def crash_log(cfg, L):
    dirs = list(dict.fromkeys([esl_out(cfg) / "logs", base_out(cfg) / "logs"]))
    logs = sorted({p for d in dirs for p in glob.glob(str(d / "*.log"))})
    hits = []
    for p in logs:
        for line in Path(p).read_text(encoding="utf-8", errors="ignore").splitlines():
            if "!!" in line:
                hits.append(f"- `{rel_path(p)}`：{line.strip()}")
    L += ["## 當機重跑紀錄", ""] + (hits or ["- 沒有（所有 log 裡都沒有 `!!` 開頭的重跑紀錄）。"]) + [""]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("-c", "--config", action="append", required=True)
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    out = esl_out(cfg)
    s2 = out / "step2"
    ho = pd.read_csv(s2 / "heldout_all.csv")
    ef = pd.read_csv(s2 / "every_frame.csv")
    sens = pd.read_csv(s2 / "sensitivity.csv")
    abl = pd.read_csv(out / "step3" / "ablation.csv")
    rv = read_volume(cfg)
    rv.to_csv(out / "step5_read_volume.csv", index=False)
    figs = pareto_plots(cfg, ho, s2)
    th = load_threshold(cfg)
    cmd = " ".join(f"-c {Path(c).as_posix()}" for c in args.config)
    L = [f"# ESL 實驗結果（YOLOv8n-Face 320 INT8；最小評估框寬 {th['wmin_px']:.1f} px）", "",
         f"所有數字由 `python -m gate_sim.esl.report {cmd}` 從 `results/esl/` 底下的檔案產生；"
         "完整流程見 `scripts/esl/run_all.sh`。主掃描（步驟 2）一次算完 34 px 與 16 px 兩種門檻，分別寫到 `@@BASE@@/sweep/` 與 "
         "`results/esl_w16/sweep/`；其餘步驟各自用自己的設定檔跑。", ""]
    sec_setup(cfg, L)
    sec_step0(cfg, L)
    sec_step2(cfg, L, ho, ef, sens, figs)
    sec_step3(cfg, L, abl)
    sec_step4(cfg, L)
    sec_step5(cfg, L)
    sec_orb_ops(cfg, L)
    still = pd.read_csv(s2 / "still_ratio_per_video.csv")
    L += ["## 每支影片的靜止比例（失敗案例用）", "",
          "靜止幀 = 16×16 粗略差分和前一幀比沒有任何格子變化 > 15 的幀。逐影片：`results/esl/step2/still_ratio_per_video.csv`。", "",
          "| 資料集 | 影片數 | 中位數 | 最小 | 最大 |", "|---|---|---|---|---|"]
    for ds, g in still.groupby("dataset", sort=False):
        L.append(f"| {DS_NAME[ds]} | {len(g)} | {g.still_ratio.median():.3f} | {g.still_ratio.min():.3f} | {g.still_ratio.max():.3f} |")
    L.append("")
    rel, base = rel_path(out), rel_path(base_out(cfg))
    L = [x.replace("results/esl/", f"{rel}/") if rel != "results/esl" else x for x in L]
    crash_log(cfg, L)
    relbase = Path(os.path.relpath(base_out(cfg), out)).as_posix()        # 圖片連結相對於這份 md
    L = [x.replace("@@BASE@@", base).replace("@@RELBASE@@", relbase) for x in L]
    (out / "ESL_RESULTS.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"wrote {out / 'ESL_RESULTS.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
