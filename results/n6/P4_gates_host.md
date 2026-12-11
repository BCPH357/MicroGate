# P4 閘門 C 程式：PC 對照結果

由 `scripts/n6/p4_gate_check.py`（檢查）與 `scripts/n6/p4_report.py`（本檔）產生。C 原始碼在 `n6/gates/`，PC 用 `n6/host/build.sh` 編成兩個 DLL（gcc.exe (Rev13, Built by MSYS2 project) 15.2.0，`-O2 -ffp-contract=off`）：`gates_y8.dll` 直接吃快取的亮度 y320，`gates_rgb.dll` 和板上一樣吃 RGB888、讀點時才換算亮度。

## 結果

| 項目 | 比對對象 | 範圍 | 結果 |
|---|---|---|---|
| RGB → 亮度 | cv2.COLOR_RGB2GRAY | 全部 16,777,216 種顏色 | 不同 0 |
| census 挑點＋碼 | `select_points`、`census_codes` | 3,000 次（AMI、300-VW 各 3 支影片的真實框與隨機框，K、band 隨機） | 亮度輸入不同 0；RGB 輸入不同 0；最大帶狀區域 17,136 點（暫存上限 32,768） |
| 16×16 區塊平均 | 快取 small16 | 6 支影片 50,363 幀（RGB 輸入各前 300 幀） | 不同的幀 0（RGB 0） |
| Statues 最大區域 | 快取 statues.npz | 同上 × 6 種 pix（302,178 格） | 不同 0（RGB 0） |
| 呼叫策略（fixed_skip、fixed_skip_E、frame_diff_T、C+D*、every） | P2 存下的主掃描呼叫序列 | AMI 40 支、300-VW 114 支影片的全部幀，每支用它當留出時挑出的設定，共 3,106 組（影片 × 設定）、13,807,105 幀次 | 不同的幀 0；挑點暫存溢位 0 |
| kalman | `run_kalman` | 8 支影片 × 挑出的設定，56 組、356,920 幀 | 呼叫不同的幀 0；原因不同 0 |
| LK 追蹤 | cv2.calcOpticalFlowPyrLK（視窗 23、3 層、20 次 / 0.03） | orb_ncc 實際追蹤中擷取的 400 次呼叫、15,894 點 | 狀態不同 0；座標最大差 0.0042 px；差 > 0.01 px 的點 0 |
| LK 迭代次數 | orb_ops 的估計法（最小迭代上限 m） | 150 次呼叫、5,894 點 | 相同 5,265 點（89.3%）；C 實際迭代總和 15,252、估計總和 14,621（差 631） |
| FAST-9 | cv2.FAST（門檻 10、非極大值抑制） | 60 幀 | 角點集合差異 0 |

## 說明

- **LK 迭代次數**：OpenCV 不回報迭代次數，orb_ops 用「結果和上限 20 次相同（1e-4 px 內）的最小迭代上限」估計，最後幾次只移動不到 1e-4 px 的迭代會被省略，所以是下限。C 移植版直接數實際迭代（各層取最大），每一點都 ≥ 估計值（兩個總和的差 = 逐點差的絕對值總和）。板上成本模型用 C 移植版實際執行，不用估計值。
- **LK 座標差**：OpenCV 用 SIMD 累加 float 的順序和純量版不同，座標差在 float 捨入範圍內；狀態（追蹤成功與否）全部相同。
- **kalman** 用 double（和 Python 一致）；板上要確認 FPU 有雙精度（計畫書第 10 節）。

## 板上旗標交叉編譯（只編譯，反組譯檢查）

    arm-none-eabi-gcc.exe (GNU Tools for STM32 14.3.rel1.20251027-0700) 14.3.1 20250623
    flags: -O2 -std=c11 -mcpu=cortex-m55+nomve+nodsp -mthumb -mfloat-abi=hard -ffp-contract=off -fno-fast-math -Wall -Wextra -Wno-unused-parameter
    SIMD/packed instructions found: 0

檢查的指令樣式：Helium（q 暫存器、vctp、vldr*/vstr* 向量版、.i8/.s8/.u8）與 DSP 打包 SIMD（sadd8、usad8、usada8、smlad、sel 等）。正式的反組譯附錄在 P8 用板上實際連結的韌體再做一次。

逐項明細：`results/n6/P4_policy_check.csv`、`P4_lk_check.csv`、`P4_kalman_check.csv`、`P4_small16_statues_check.csv`、`P4_fast_check.csv`；執行紀錄：`results/n6/P4_gate_check.log`。快速版測試：`tests/test_n6_gates.py`。

