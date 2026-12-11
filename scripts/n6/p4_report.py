"""P4 報告：讀 scripts/n6/p4_gate_check.py 的輸出，寫 results/n6/P4_gates_host.md。"""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "n6"


def main():
    R = json.loads((OUT / "P4_gate_check.json").read_text(encoding="utf-8"))
    ss = pd.read_csv(OUT / "P4_small16_statues_check.csv")
    fa = pd.read_csv(OUT / "P4_fast_check.csv")
    lk = pd.read_csv(OUT / "P4_lk_check.csv")
    km = pd.read_csv(OUT / "P4_kalman_check.csv")
    po = pd.read_csv(OUT / "P4_policy_check.csv")
    xc = (ROOT / "n6" / "host" / "build" / "xcheck.txt").read_text(encoding="utf-8").strip().splitlines()
    hc = (ROOT / "n6" / "host" / "build" / "host_compiler.txt").read_text(encoding="utf-8").strip()
    it = lk.dropna(subset=["cv_m_sum"])
    L = ["# P4 閘門 C 程式：PC 對照結果", "",
         "由 `scripts/n6/p4_gate_check.py`（檢查）與 `scripts/n6/p4_report.py`（本檔）產生。C 原始碼在 `n6/gates/`，"
         f"PC 用 `n6/host/build.sh` 編成兩個 DLL（{hc}，`-O2 -ffp-contract=off`）：`gates_y8.dll` 直接吃快取的亮度 y320，"
         "`gates_rgb.dll` 和板上一樣吃 RGB888、讀點時才換算亮度。", "",
         "## 結果", "",
         "| 項目 | 比對對象 | 範圍 | 結果 |", "|---|---|---|---|",
         f"| RGB → 亮度 | cv2.COLOR_RGB2GRAY | 全部 {R['luma']['colors']:,} 種顏色 | 不同 {R['luma']['mismatch']} |",
         f"| census 挑點＋碼 | `select_points`、`census_codes` | {R['census']['trials']:,} 次（AMI、300-VW 各 3 支影片的真實框與隨機框，K、band 隨機） | "
         f"亮度輸入不同 {R['census']['mismatch_y8']}；RGB 輸入不同 {R['census']['mismatch_rgb']}；最大帶狀區域 {R['census']['max_band']:,} 點（暫存上限 32,768） |",
         f"| 16×16 區塊平均 | 快取 small16 | {len(ss)} 支影片 {ss.frames.sum():,} 幀（RGB 輸入各前 300 幀） | 不同的幀 {int(ss.small16_mismatch_frames.sum())}（RGB {int(ss.rgb_small16_mismatch.sum())}） |",
         f"| Statues 最大區域 | 快取 statues.npz | 同上 × 6 種 pix（{ss.statues_cells.sum():,} 格） | 不同 {int(ss.statues_mismatch.sum())}（RGB {int(ss.rgb_statues_mismatch.sum())}） |",
         f"| 呼叫策略（fixed_skip、fixed_skip_E、frame_diff_T、C+D*、every） | P2 存下的主掃描呼叫序列 | AMI {po[po.dataset == 'ami'].video.nunique()} 支、"
         f"300-VW {po[po.dataset == 'vw300'].video.nunique()} 支影片的全部幀，每支用它當留出時挑出的設定，共 {len(po):,} 組（影片 × 設定）、"
         f"{int(po.frames.sum()):,} 幀次 | 不同的幀 {int(po.mismatch_frames.sum())}；挑點暫存溢位 {int(po.scratch_overflow.sum())} |",
         f"| kalman | `run_kalman` | {km.video.nunique()} 支影片 × 挑出的設定，{len(km)} 組、{int(km.frames.sum()):,} 幀 | 呼叫不同的幀 {int(km.mismatch_frames.sum())}；原因不同 {int(km.reason_mismatch.sum())} |",
         f"| LK 追蹤 | cv2.calcOpticalFlowPyrLK（視窗 23、3 層、20 次 / 0.03） | orb_ncc 實際追蹤中擷取的 {len(lk)} 次呼叫、{int(lk.points.sum()):,} 點 | "
         f"狀態不同 {int(lk.status_mismatch.sum())}；座標最大差 {lk.max_abs_diff_px.max():.4f} px；差 > 0.01 px 的點 {int(lk.n_diff_gt_0p01.sum())} |",
         f"| LK 迭代次數 | orb_ops 的估計法（最小迭代上限 m） | {len(it)} 次呼叫、{int(it.points.sum()):,} 點 | 相同 {int(it.iter_exact_points.sum()):,} 點（{it.iter_exact_points.sum() / it.points.sum():.1%}）；"
         f"C 實際迭代總和 {int(it.c_iters_max_level_sum.sum()):,}、估計總和 {int(it.cv_m_sum.sum()):,}（差 {int(it.iter_absdiff_sum.sum()):,}） |",
         f"| FAST-9 | cv2.FAST（門檻 10、非極大值抑制） | {len(fa)} 幀 | 角點集合差異 {int(fa.sym_diff.sum())} |", "",
         "## 說明", "",
         "- **LK 迭代次數**：OpenCV 不回報迭代次數，orb_ops 用「結果和上限 20 次相同（1e-4 px 內）的最小迭代上限」估計，最後幾次只移動不到 1e-4 px 的迭代會被省略，"
         "所以是下限。C 移植版直接數實際迭代（各層取最大），每一點都 ≥ 估計值（兩個總和的差 = 逐點差的絕對值總和）。板上成本模型用 C 移植版實際執行，不用估計值。",
         "- **LK 座標差**：OpenCV 用 SIMD 累加 float 的順序和純量版不同，座標差在 float 捨入範圍內；狀態（追蹤成功與否）全部相同。",
         "- **kalman** 用 double（和 Python 一致）；板上要確認 FPU 有雙精度（計畫書第 10 節）。",
         "", "## 板上旗標交叉編譯（只編譯，反組譯檢查）", ""] + [f"    {x}" for x in xc] + [
         "", "檢查的指令樣式：Helium（q 暫存器、vctp、vldr*/vstr* 向量版、.i8/.s8/.u8）與 DSP 打包 SIMD（sadd8、usad8、usada8、smlad、sel 等）。"
         "正式的反組譯附錄在 P8 用板上實際連結的韌體再做一次。", "",
         "逐項明細：`results/n6/P4_policy_check.csv`、`P4_lk_check.csv`、`P4_kalman_check.csv`、`P4_small16_statues_check.csv`、`P4_fast_check.csv`；"
         "執行紀錄：`results/n6/P4_gate_check.log`。快速版測試：`tests/test_n6_gates.py`。", ""]
    (OUT / "P4_gates_host.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("wrote", OUT / "P4_gates_host.md")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
