"""P6–P9 彙總：E0、E1、E2、E3（由 E4 紀錄產生）、E4 的表格與圖。

  .venv/Scripts/python.exe scripts/n6/p9_report.py
→ results/n6/E0_validate.md、E1_detector_stages.md、E2_gates.csv/.md、E3_budget.csv/.md、E3_budget_cdf.png、E4_replay.md
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from n6_common import OUT  # noqa: E402

DS = {"ami": "AMI", "vw300": "300-VW"}
ML = {"every_frame": "每幀都跑", "fixed_best": "fixed（定期）", "frame_diff_T": "frame_diff＋逾時", "orb_ncc": "orb_ncc",
      "census_A": "census A（主方法）", "C+D*": "C+D*（census A＋沒臉差分，消融）"}
COLOR = {"every_frame": "#8a8984", "fixed_best": "#52514e", "frame_diff_T": "#eb6834", "orb_ncc": "#eda100", "census_A": "#2a78d6",
         "C+D*": "#6250d6"}
KS = [8, 12, 20, 32]


def f(x, d=3):
    return "—" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{d}f}"


def md_table(df, cols=None):
    cols = cols or list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(out)


# ---------------------------------------------------------------- E0
def e0():
    s = json.loads((OUT / "E0" / "summary.json").read_text(encoding="utf-8"))
    v = s["validate"]
    rows = []
    for k, name in (("random", "隨機輸入（10 筆）"), ("real", "重播片段真實影格（30 筆）")):
        x = v[k]
        rows.append(dict(輸入=name, 推論時間_ms=f"{x['dur_ms']:.3f}（{x['dur_min_ms']:.3f}–{x['dur_max_ms']:.3f}）", cos=f(x["cos"], 6),
                         rmse=f(x["rmse"], 6), snr_dB=f(x["snr"], 2), HW_SW=f"{x['hw_pct']}% / {x['sw_pct']}%"))
    b = s["boxes_board_vs_pc"]
    txt = ["# E0：偵測器正確性（stedgeai validate --mode target）", "",
           f"裝置：{v['real']['device_attrs']}", "",
           md_table(pd.DataFrame(rows)), "",
           "cos／rmse／snr：板上 NPU 的 int8 輸出（反量化）對 stedgeai 在 PC 上跑原始 QDQ ONNX 的輸出。", "",
           "## 解碼成框後和 PC（onnxruntime，同一個 QDQ 模型）逐幀比（30 張真實影格）", "",
           f"- 框數相同的幀：{b['same_count']}/{b['frames']}；配對框 {b['matched_boxes']} 個",
           f"- 配對框座標最大差：{b['max_coord_diff_px']} px（320 輸入上）；最小 IoU：{b['min_iou']}；分數最大差：{b['max_score_diff']}",
           f"- int8 輸出逐元素相同的比例：{s['q_equal_frac']:.3f}（最大差 {s['q_absdiff_max']} 個量化階）",
           f"- stedgeai 的參考輸出 vs 本專案 onnxruntime：最大絕對差 {s['stedgeai_ref_vs_onnxruntime_maxabs']:.4f}", "",
           "板上 NPU 和 PC 不是逐位元相同（NPU 的整數運算與混合／純 CPU epoch 的捨入不同），所以 E4 的呼叫序列比對改用",
           "「板上的框在 PC 上重模擬」（計畫書 6.5 已預留）。全片段逐幀比對見 E4_replay.md。", ""]
    (OUT / "E0_validate.md").write_text("\n".join(txt), encoding="utf-8")


# ---------------------------------------------------------------- E1
def e1():
    s = pd.read_csv(OUT / "E1_detector_stages.csv")
    lb = pd.read_csv(OUT / "E1" / "letterbox_cpu.csv")
    dc = json.loads((OUT / "E1" / "decode_check.json").read_text(encoding="utf-8"))
    name = {"t_load": "搬影格（flash → AXISRAM，另記）", "t_a": "a. 輸入準備（快取同步）", "t_b": "b. NPU 推論", "t_c": "c. 後處理（反量化＋解碼＋NMS）",
            "t_det": "a＋b＋c"}
    s["階段"] = s.stage.map(name)
    s["資料集"] = s.dataset.map(DS)
    for c in ("mean_ms", "p50_ms", "p95_ms", "max_ms"):
        s[c] = s[c].map(lambda x: f"{x:.3f}")
    txt = ["# E1：偵測器分段時間（板上實測，CPU 800 MHz／NPU 1 GHz）", "",
           "每個資料集 3 段重播片段的全部影格（AMI 486 幀、300-VW 585 幀），DWT 週期計數。", "",
           md_table(s, ["資料集", "階段", "frames", "mean_ms", "p50_ms", "p95_ms", "max_ms"]), "",
           "對照（results/stedgeai/README.md）：編譯器估算 27.4 ms（理想記憶體 15.7 ms）；ST 公布同架構 YOLOv8n 320 人體模型實測 32.26 ms。", "",
           "## CPU letterbox 參考（沒有 DCMIPP 時；來源影像在 PSRAM；20 次）", ""]
    lb["來源→輸出"] = lb.apply(lambda r: f"{r.src_w}×{r.src_h} → {r.dst_w}×{r.dst_h}", axis=1)
    for c in ("mean_ms", "min_ms", "max_ms"):
        lb[c] = lb[c].map(lambda x: f"{x:.3f}")
    txt += [md_table(lb[lb.dataset == lb.dataset.iloc[0]], ["來源→輸出", "mean_ms", "min_ms", "max_ms"]), "",
            "## 後處理 C 程式 vs PC 解碼（同一份板上 int8 輸出）", ""]
    for ds, d in dc.items():
        txt.append(f"- {DS[ds]}：{d['frames']} 幀中 {d['exact_vs_stable_python']} 幀框與分數逐位元相同（PC 用同樣的穩定排序）；"
                   f"和 numpy 預設排序比：框數相同 {d['vs_numpy_default_sort']['same_count']}/{d['frames']}，"
                   f"最小 IoU {d['vs_numpy_default_sort']['min_iou']}；候選錨點最多 {d['n_cand_max']} 個")
    (OUT / "E1_detector_stages.md").write_text("\n".join(txt) + "\n", encoding="utf-8")


# ---------------------------------------------------------------- E2
def e2():
    files = sorted((OUT / "E2").glob("*_c*.csv"))
    d = pd.concat([pd.read_csv(p) for p in files], ignore_index=True)
    hz = float(d.cpu_hz.iloc[0])
    us = lambda c: c / hz * 1e6  # noqa: E731
    rows = []

    def add(ds, item, unit, cyc, ref=None, n_unit=None, note=""):
        cyc = np.asarray(cyc, float)
        if n_unit is not None:
            n_unit = np.asarray(n_unit, float)
            m = n_unit > 0
            cyc, n_unit = cyc[m], n_unit[m]
            per = cyc / n_unit
        else:
            per = cyc
        r = dict(dataset=ds, item=item, unit=unit, n=len(per), mean_us=us(per.mean()), p95_us=us(np.percentile(per, 95)),
                 max_us=us(per.max()), mean_cyc=per.mean(), note=note)
        if ref is not None:
            rr = np.asarray(ref, float)
            if n_unit is not None:
                rr = rr[np.asarray(m)] / n_unit
            r["read_B_measured"] = rr.mean() * 32
        rows.append(r)

    for ds, g in d.groupby("dataset"):
        # 比對的臉數 = 同一段片段的上一幀臉數；每段片段的第 0 幀沒有模板（ver_cyc = 0），不能沿用前一段片段最後一幀
        prevn = g.groupby("clip").nface.shift(1).fillna(0).to_numpy()
        for k in KS:
            add(ds, f"census K={k} 比對", "每張臉", g[f"ver_cyc_K{k}"], g[f"ver_ref_K{k}"], prevn)
            add(ds, f"census K={k} 取點（關鍵幀）", "每張臉", g[f"sel_cyc_K{k}"], g[f"sel_ref_K{k}"], g.nface)
        add(ds, "16×16 粗略差分", "每幀", g.d16_cyc, g.d16_ref)
        add(ds, "Statues 式（不提早結束）", "每幀", g.st_cyc, g.st_ref)
        add(ds, "kalman（預測＋更新）", "每幀", g.kf_step_cyc + g.kf_upd_cyc)
        add(ds, "亮度轉換 RGB→Y8", "每像素", g.luma_cyc, g.luma_ref, np.full(len(g), 102400))
        add(ds, "pyrDown 320→160", "每輸出像素", g.pyr_cyc, g.pyr_ref, np.full(len(g), 25600))
        add(ds, "Scharr 160×160", "每像素", g.sch_cyc, g.sch_ref, np.full(len(g), 25600))
        add(ds, "FAST-9 整張 320×320", "每像素", g.fast_cyc, g.fast_ref, np.full(len(g), 102400))
        add(ds, "Harris（ORB）", "每關鍵點", g.harris_cyc, None, g.nkp)
        add(ds, "IC 方向（ORB）", "每關鍵點", g.angle_cyc, None, g.nkp)
        add(ds, "雙線性縮小 320→267", "每輸出像素", g.rs_cyc, g.rs_ref, np.full(len(g), 267 * 267))
        add(ds, "NCC 取樣（框內）", "每框內像素", g.ncc_cyc, None, g.ncc_px)
        add(ds, "NCC 內積 24×24", "每次", g.dot_cyc)
        t = g[(g.key == 0) & (g.trk_iters > 0)]
        add(ds, "orb_ncc ROI 追蹤幀（總，有臉的幀）", "每幀", t.trk_cyc, note="亮度＋金字塔＋梯度＋LK 正反向＋NCC")
        add(ds, "　其中 LK 正反向", "每次迭代", t.trk_lk, None, t.trk_iters)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "E2_gates.csv", index=False)
    md = ["# E2：閘門單項測試（板上，冷快取，純量 C：-O2 -mcpu=cortex-m55+nomve+nodsp）", "",
          "每項量測前整個 D-cache clean+invalidate；時間為平均／P95／最大（µs）；讀取量 = L1 D-cache refill 次數 × 32 B（平均）。",
          "census 比對用上一幀選出的模板（不提早結束，K 個點全比）；Statues 量不提早結束的上限；orb_ncc 單位核心在整張 320×320 亮度上量。", ""]
    cols = ["項目", "單位"] + [f"{DS[ds]} 時間（µs）" for ds in ("ami", "vw300")] + [f"{DS[ds]} 讀取（B）" for ds in ("ami", "vw300")]
    tab = []
    for (item, unit), h in out.groupby(["item", "unit"], sort=False):
        r = {"項目": item, "單位": unit}
        for ds in ("ami", "vw300"):
            x = h[h.dataset == ds]
            r[f"{DS[ds]} 時間（µs）"] = "—" if not len(x) else f"{x.mean_us.iloc[0]:.2f} / {x.p95_us.iloc[0]:.2f} / {x.max_us.iloc[0]:.2f}"
            rb = x.read_B_measured.iloc[0] if len(x) and "read_B_measured" in x and np.isfinite(x.read_B_measured.iloc[0]) else None
            r[f"{DS[ds]} 讀取（B）"] = "—" if rb is None else f"{rb:,.0f}"
        tab.append(r)
    md += [md_table(pd.DataFrame(tab), cols), "",
           "公式讀取量（results/esl_w16/step5_read_volume.csv）：census 每張臉 K × 75 B（K = 32 → 2,400 B）、16×16 差分與 Statues 307,200 B。",
           "實測比公式大的原因：refill 以 32 B 快取行為單位，census 每點 5×5 RGB 視窗跨 5 列、每列 15 B 但碰到 1–2 條快取行；",
           "Statues 另外讀寫 160×160 的前一幀與標記暫存。", ""]
    (OUT / "E2_gates.md").write_text("\n".join(md), encoding="utf-8")
    return out, d


# ---------------------------------------------------------------- E3 / E4
def load_e4():
    files = sorted((OUT / "E4_logs").glob("e4_*.csv"))
    return pd.concat([pd.read_csv(p) for p in files], ignore_index=True)


def e3(d):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.ticker  # noqa: F401
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#8a8984", "axes.labelcolor": "#0b0b0b", "xtick.color": "#52514e",
                         "ytick.color": "#52514e", "axes.spines.top": False, "axes.spines.right": False,
                         "font.sans-serif": ["Microsoft JhengHei", "DejaVu Sans"]})
    d = d.copy()
    # 每幀處理時間 = 影格就緒 → 結果出來（閘門＋偵測幀的 NPU 三階段＋關鍵幀處理）；搬影格另外報（計畫書第 5 節）
    d["proc_ms"] = (d.t_gate + d.t_a + d.t_b + d.t_c + d.t_key) / d.cpu_hz * 1e3
    d["with_load_ms"] = (d.t_load + d.t_gate + d.t_a + d.t_b + d.t_c + d.t_key) / d.cpu_hz * 1e3
    d["budget_ms"] = d.period / d.cpu_hz * 1e3
    d["late_ms"] = d.late / d.cpu_hz * 1e3
    rows = []
    for (ds, m), g in d.groupby(["dataset", "method"]):
        over = g.proc_ms > g.budget_ms
        runs, longest = 0, 0
        for (c, r), h in g.groupby(["clip", "rep"]):
            cur = 0
            for o in (h.sort_values("frame").proc_ms > h.budget_ms):
                cur = cur + 1 if o else 0
                longest = max(longest, cur)
        rows.append(dict(dataset=ds, method=m, frames=len(g), budget_ms=g.budget_ms.min(), mean_ms=g.proc_ms.mean(),
                         p95_ms=np.percentile(g.proc_ms, 95), max_ms=g.proc_ms.max(), with_load_max_ms=g.with_load_ms.max(),
                         with_load_over_frac=(g.with_load_ms > g.budget_ms).mean(), over_frac=over.mean(), longest_over=longest,
                         max_late_ms=g.late_ms.max(), late_gt_period=int((g.late > g.period).sum()),
                         gate_mean_ms=(g.t_gate / g.cpu_hz * 1e3).mean(), gate_max_ms=(g.t_gate / g.cpu_hz * 1e3).max(),
                         load_mean_ms=(g.t_load / g.cpu_hz * 1e3).mean(),
                         npu_busy=(g.t_b.sum() / g.cpu_hz.iloc[0]) / (len(g) * g.budget_ms.mean() / 1e3)))
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "E3_budget.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.4), sharey=True)
    for ax, ds in zip(axes, ["ami", "vw300"]):
        g0 = d[d.dataset == ds]
        if not len(g0):
            continue
        for m in ML:
            x = np.sort(g0[g0.method == m].proc_ms.to_numpy())
            if not len(x):
                continue
            y = np.arange(1, len(x) + 1) / len(x)
            ax.step(x, y, where="post", color=COLOR[m], lw=2, label=ML[m], ls="--" if m in ("every_frame", "C+D*") else "-")
        bs = sorted(g0.budget_ms.round(2).unique())
        for b in bs:
            ax.axvline(b, color="#0b0b0b", lw=0.8, ls=":")
        ax.text(bs[0], 0.08, f"預算 {bs[0]:.1f} ms ", fontsize=7, color="#52514e", ha="right", bbox=dict(fc="white", ec="none", pad=1))
        ax.set_xscale("log")
        ax.set_xlim(5e-4, 60)
        ax.set_xticks([0.001, 0.01, 0.1, 1, 10])
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_title(DS[ds], fontsize=9, color="#52514e")
        ax.set_xlabel("每幀處理時間（ms，對數；不含搬影格）")
        ax.grid(True, color="#e6e5e0", lw=0.6)
    axes[0].set_ylabel("累積比例")
    h1, l1 = axes[0].get_legend_handles_labels()
    fig.legend(h1, l1, loc="lower center", ncol=3, fontsize=7, frameon=False, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    fig.savefig(OUT / "E3_budget_cdf.png", dpi=200)
    plt.close(fig)
    return t


def cost_model(e2d, e4d):
    """orb_ncc 成本模型（計畫書 4.3）：用 E2 的追蹤幀擬合
         LK 週期 = a × 迭代次數 + b × 點層數（點數 × 3 層）；亮度＋金字塔＋梯度週期 = c × ROI 像素
       再拿去預測 E4（另一次執行）的追蹤幀閘門時間，報預測誤差；另外用 PC 記錄的運算量（P5_reference）代入同一組單位成本。"""
    out = {}
    hz = float(e2d.cpu_hz.iloc[0])
    for ds, g in e2d.groupby("dataset"):
        t = g[(g.key == 0) & (g.trk_iters > 0)]
        X = np.c_[t.trk_iters, t.trk_pts * 3]
        y = t.trk_lk.to_numpy(float)
        coef = np.linalg.lstsq(X, y, rcond=None)[0]
        r2 = 1 - ((y - X @ coef) ** 2).sum() / ((y - y.mean()) ** 2).sum()
        c_pyr = float(((t.trk_luma + t.trk_pyr) / t.trk_pyrpx).mean())
        ncc = float(t.trk_ncc.mean())
        e = e4d[(e4d.dataset == ds) & (e4d.method == "orb_ncc") & (e4d.called == 0) & (e4d.lk_iters > 0)]
        pred = coef[0] * e.lk_iters + coef[1] * e.lk_pts * 3 + c_pyr * e.pyr_px + ncc
        err = (pred.sum() - e.t_gate.sum()) / e.t_gate.sum()
        ref = np.load(OUT / "P5_reference" / f"{ds}.npz")
        it = np.concatenate([ref[f"c{c}_orb_lk_it_fwd"] + ref[f"c{c}_orb_lk_it_bwd"] for c in range(int(ref["n_clips"]))])
        pts = np.concatenate([ref[f"c{c}_orb_lk_pts"] for c in range(int(ref["n_clips"]))])
        calls = np.concatenate([ref[f"c{c}_orb_lk_calls"] for c in range(int(ref["n_clips"]))])
        roi = np.concatenate([ref[f"c{c}_orb_lk_roi0_px"] for c in range(int(ref["n_clips"]))])
        m = it > 0
        pc_pred = coef[0] * it[m] + coef[1] * pts[m] * calls[m] * 3 + c_pyr * roi[m] + ncc
        out[ds] = dict(lk_cyc_per_iter=float(coef[0]), lk_cyc_per_point_level=float(coef[1]), fit_r2=float(r2),
                       roi_cyc_per_px=c_pyr, ncc_cyc_per_face=ncc, e2_track_frames=int(len(t)),
                       e4_track_frames=int(len(e)), e4_measured_ms=float(e.t_gate.mean() / hz * 1e3),
                       e4_predicted_ms=float(pred.mean() / hz * 1e3), e4_total_error=float(err),
                       board_iters_per_frame=float(e.lk_iters.mean()), board_pts_per_frame=float(e.lk_pts.mean() / 2),
                       pc_iters_per_frame=float(it[m].mean()), pc_pts_per_frame=float(pts[m].mean()),
                       pc_count_predicted_ms=float(pc_pred.mean() / hz * 1e3))
    (OUT / "E2" / "orb_cost_model.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out


def e4_md(t, cm, g):
    s = pd.DataFrame(json.loads((OUT / "E4_summary.json").read_text(encoding="utf-8")))
    txt = ["# E4：端到端重播（板上，CPU 800 MHz／NPU 1 GHz）", "",
           "每個資料集 3 段片段 × 6 個方法 × 重播 3 次，依原生幀率排時間槽（AMI 25 fps、300-VW 這 3 段都是 29.97 fps）。",
           "參數 = P5 選的設定（16 px、加限制、偵測器 F1 ≥ 0.95，片段所在折以外那一折挑的）；census A（主方法）的設定與 PC 參考序列",
           "見 P5_census_A.md（同樣的挑法，片段不變）。", "",
           "## 檢查", ""]
    chk = []
    for ds, x in s.groupby("dataset"):
        gm = x[x.method != "every_frame"]
        pol = gm[gm.method != "orb_ncc"]
        ef = x[x.method == "every_frame"]
        bvp = [r for r in ef.board_vs_pc_boxes]
        chk.append(dict(資料集=DS[ds],
                        三次重播呼叫序列相同=f"{int(x.reps_identical.sum())}/{len(x)}",
                        呼叫幀框和每幀都跑相同=f"{int(gm.call_boxes_match_every_frame.sum())}/{len(gm)}",
                        板上框重模擬_不同幀數=int(pol.resim_mismatch.sum()),
                        最長不呼叫最大值=int(gm.max_gap.max()),
                        和PC參考序列不同幀數=int(gm.diff_vs_pc_reference.sum()),
                        每幀都跑框數相同=f"{sum(b['same_count'] for b in bvp)}/{sum(b['frames'] for b in bvp)}",
                        框最小IoU=f"{min(b['min_iou'] for b in bvp):.3f}",
                        框座標最大差px=f"{max(b['max_coord_diff_px'] for b in bvp):.2f}"))
    txt += [md_table(pd.DataFrame(chk)), "",
            "「和 PC 參考序列不同」來自板上 NPU 與 PC 的偵測框差異（E0）：census 模板、差分參考幀跟著框走。用板上的框在 PC 上重模擬，",
            "C 程式的決策和板上逐幀相同（上表「重模擬不同幀數」）。", "",
            "## 每段片段的呼叫率與 F1@0.5（相對板上每幀都跑；orb_ncc 的 F1 取自 PC 模擬）", ""]
    rows = []
    for _, r in s[s.method != "every_frame"].iterrows():
        rows.append(dict(資料集=DS[r.dataset], 片段=r.clip_name, 方法=ML[r.method], 呼叫=int(r.calls), 呼叫率=f"{r.call_rate:.3f}",
                         最長不呼叫=int(r.max_gap), F1_板上=f(r.get("f1_board", np.nan)), F1_PC=f(r.f1_pc_p5),
                         和PC序列不同=int(r.diff_vs_pc_reference)))
    txt += [md_table(pd.DataFrame(rows)), "", "## E3：每幀時間預算（不含搬影格；搬影格另列）", ""]
    tt = t.copy()
    tt["資料集"] = tt.dataset.map(DS)
    tt["方法"] = tt.method.map(ML)
    for c in ("budget_ms", "mean_ms", "p95_ms", "max_ms", "gate_mean_ms", "gate_max_ms", "load_mean_ms", "max_late_ms"):
        tt[c] = tt[c].map(lambda v: f"{v:.3f}")
    tt["over_frac"] = tt.over_frac.map(lambda v: f"{v:.4f}")
    tt["with_load_over_frac"] = tt.with_load_over_frac.map(lambda v: f"{v:.4f}")
    tt["npu_busy"] = tt.npu_busy.map(lambda v: f"{v:.3f}")
    txt += [md_table(tt, ["資料集", "方法", "frames", "budget_ms", "mean_ms", "p95_ms", "max_ms", "over_frac", "longest_over",
                          "with_load_over_frac", "max_late_ms", "late_gt_period", "gate_mean_ms", "gate_max_ms", "load_mean_ms", "npu_busy"]), "",
            "over_frac：處理時間超過預算的幀比例；longest_over：最長連續超時幀數；late_gt_period：開始處理時已晚超過一個幀期",
            "（1 幀緩衝會被塞滿）的幀數；npu_busy：NPU 推論時間 ÷ 總時間。圖：E3_budget_cdf.png。", "",
            "## orb_ncc 成本模型驗證（E2 擬合 → 預測 E4）", ""]
    for ds, c in cm.items():
        txt.append(f"- {DS[ds]}：LK {c['lk_cyc_per_iter']:.0f} 週期／迭代 ＋ {c['lk_cyc_per_point_level']:.0f} 週期／點層（R² {c['fit_r2']:.4f}）；"
                   f"ROI 亮度＋金字塔＋梯度 {c['roi_cyc_per_px']:.0f} 週期／像素；E4 追蹤幀實測 {c['e4_measured_ms']:.2f} ms、"
                   f"預測 {c['e4_predicted_ms']:.2f} ms（總誤差 {100 * c['e4_total_error']:+.1f}%）；"
                   f"代入 PC 記錄的運算量（每幀 {c['pc_iters_per_frame']:.0f} 次迭代，板上 {c['board_iters_per_frame']:.0f} 次）預測 {c['pc_count_predicted_ms']:.2f} ms")
    (OUT / "E4_replay.md").write_text("\n".join(txt) + "\n", encoding="utf-8")


def main():
    e0()
    e1()
    g, e2d = e2()
    d = load_e4()
    t = e3(d)
    cm = cost_model(e2d, d)
    e4_md(t, cm, g)
    print(g.round(3).to_string())
    print(t.round(3).to_string())
    print(json.dumps(cm, indent=1))


if __name__ == "__main__":
    main()
