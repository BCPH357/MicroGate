# PC 上的閘門成本 ÷ 一次偵測（和 N6 並排）：結論（2026-12-28）

使用者要求（清單外、PC 上做，不上板，不改論文表格）。完整的表在 `results/esl_w16/pc_cost/PC_COST.md`。

## 做了什麼

在同一台 PC 的同一顆 CPU 核心上跑閘門，只換偵測器跑在哪裡，算「閘門成本 ÷ 一次偵測」，和 N6 並排。

- **偵測器：** YOLOv8n-Face 320 的 FP32 ONNX（`models/yolov8n_face_320/yolov8n_face_320_float_stedgeai.onnx`），量兩個點：
  - ONNX Runtime 1.32.0 CPU，單執行緒；
  - ONNX Runtime 1.32.0 CUDA，batch 1，含上傳和下載。
  - 計時範圍對齊 N6 的 D（E4 的 t_a + t_b + t_c）：從記憶體裡已經 letterbox 好的 320×320 RGB 開始，算前處理、推論、後處理（解碼、conf 0.5、NMS 0.5）。
  - N6 的前處理只有快取同步。PC 的 FP32 模型多了轉 float、HWC 轉 CHW、除以 255，這段算進 D。
- **閘門：** 直接用 N6 的同一份 C 程式（`n6/gates/`、`n6/fw/app/orbroi.c`），RGB 版，和板上一樣每像素 3 B。
  - 編譯：gcc 15.2 `-O2 -fno-tree-vectorize -fno-tree-slp-vectorize`。反組譯確認 0 道 packed SIMD 運算指令。
  - 計時程式：`n6/host/pcbench/pc_bench.c`。在 C 裡用 rdtscp 只包住閘門本身，扣掉計時開銷（39 個 TSC tick，約 11 ns）。
  - **輸入和 N6 逐幀相同：** 用 N6 E2／E4 同一批片段（每個資料集 3 段，AMI 486 幀、300-VW 585 幀），框和參數也相同。orb_ncc 重播 N6 E4 的呼叫序列和 N6 偵測框。
- **VIGIL：** 縮圖、組輸入、線性層用 C。80×80 模型用 N6 量測的同一個（`adapt_ami_f0_s42`），照你的決定用 FP32，跑 ONNX Runtime CPU 單執行緒。
- **量法：**
  - 行程綁在同一顆 P-core（邏輯 CPU 2，EfficiencyClass 1），HIGH 優先權。電源計畫在量測期間切成「高效能」，量完切回「平衡」，三次量測都有切回。
  - 實際核心頻率 5.28–5.40 GHz，用相依 imul 鏈估計。
  - **冷快取（主值）：** 每個量測前寫一塊 64 MB 緩衝區，把 L1／L2／L3（33 MB）洗掉，對應 N6 E2 的 D-cache clean+invalidate。
  - **熱快取（不報，2026-12-28 使用者定；數字留在 `unit_costs_long.csv`）：** 同一個量測先跑一次不計時，再計時。
  - 次數：暖機 10 幀；每幀量 3 次（CUDA 合併 3 輪量測，第 3 輪 5 次）取中位數。
  - 統計：表報各幀的中位數 [IQR]。成本模型照 n6cost 用平均。
- **成本模型：** `n6cost.trace` 不改，透過 `paper.DS` 把單位成本換成 PC 的，算主表各操作點（`paper_main.csv` 的設定）的「每幀閘門成本 ÷ D」和「每幀總時間 ÷ D」。
  - VIGIL 用 N6 主表的每幀閘門時間反推「閘門有判斷的幀比例」，再乘 PC 的單位成本。

## 檢查

- **計算結果和 N6 逐幀相同。** 同一份 C、同一份輸入，比的是結果不是時間。
  - 範圍：冷、熱快取各比 E2 共 3,213 幀、E4 追蹤幀共 3,081 幀。
  - 比的項目：census 挑點數與比對失敗數（K = 8／12／20／32）、16×16 差分的變化格數、Statues 最大區域、kalman 的決策、orb 追蹤的 LK 迭代數與金字塔像素數。
  - 結果：0 處不同（`checks.json`）。熱快取量測會先存狀態、跑一次再還原，這也沒有改變結果。
- **N6 欄重現論文。**
  - 用 N6 的單位成本跑同一套程式，主表各列的閘門時間和 `paper_main.csv` 相同（最大差 9×10⁻¹³ µs）。
  - 從逐幀原始紀錄重算的 N6 平均和 `n6cost` 逐位相同。BoxCensus 比對原本差 0.35–0.47%（見下面「發現的既有小問題」），2026-12-28 修正 `p9_report.py` 後也逐位相同。
- **偵測器：**
  - CPU 的 218 個節點全在 CPU 上跑，CUDA 的 174 個節點全在 GPU 上跑（ORT profiling）。
  - CPU 和 CUDA 的輸出：1,071 幀框數全部相同，第一個框座標最多差 0.20 px。
- **測試：** 新增 `test_pccost_helpers`，共 82 個，全過。

## 結果

### 1. 單項成本（冷快取，AMI；300-VW 幾乎相同，只有取點因框比較大，K = 32 時較貴）

D：N6 21.90 ms、PC-CPU 16.16 ms、PC-GPU 3.66 ms（快狀態；慢狀態 7.00 ms，見第 4 點）。

| 項目（中位數） | PC（µs） | N6（µs） | N6 ÷ PC | ÷ D，PC-CPU | ÷ D，PC-GPU | ÷ D，N6 |
|---|---|---|---|---|---|---|
| BoxCensus 比對 K=8／32，每張臉 | 2.66／4.99 | 10.0／35.3 | 3.7／7.1 | 0.016%／0.031% | 0.073%／0.14% | 0.045%／0.16% |
| BoxCensus 取點 K=8／32，每張臉 | 39.2／133 | 677／1,887 | 17／14 | 0.24%／0.82% | 1.1%／3.6% | 3.1%／8.6% |
| 16×16 差分，每幀 | 72.8 | 2,247 | 31 | 0.45% | 2.0% | 10.3% |
| Statues 式差分，每幀 | 75.4 | 2,607 | 35 | 0.47% | 2.1% | 11.9% |
| ORB＋LK＋NCC 追蹤幀 | 871 | 27,465 | 32 | 5.4% | 24% | 125% |
| ORB＋LK＋NCC 關鍵幀 | 659 | 14,406 | 22 | 4.1% | 18% | 66% |
| Kalman，每幀 | 2.70 | 58.4 | 22 | 0.017% | 0.074% | 0.27% |
| VIGIL 縮圖 320→80 | 49.8 | 1,607 | 32 | 0.31% | 1.4% | 7.3% |
| VIGIL 閘門（組輸入＋模型＋線性層） | 162 | 604 | 3.7 | 1.0% | 4.4% | 2.8% |

**PC 對 N6 的加速倍數差很多。**
- 全畫面閘門（差分、Statues、ORB、VIGIL 縮圖）快 31–35 倍。
- BoxCensus 比對只快 3.7–7.7 倍。它每張臉只讀幾十條分散的快取行，冷快取時每條都要等 DRAM（約 80 ns）。全畫面閘門是連續讀取，吃得到預取和頻寬。
- （熱快取不報，這句只留作紀錄）熱快取時 BoxCensus 比對是 0.23–0.88 µs，比冷快取快約 5–12 倍；差分、Statues、ORB 只快 1.01–1.27 倍，VIGIL 縮圖快 2.0 倍。
- N6 的 SRAM 相對 CPU 時脈延遲低，沒有這個不對稱。
- VIGIL 的模型在 N6 跑 NPU（287 µs），在 PC 跑 CPU（154 µs），只快 1.9 倍。

### 2. 主表操作點的「每幀閘門成本 ÷ D」（冷快取）

F1 ≥ 0.95 的 7 個目標（兩個資料集的偵測器參考 0.95、0.98，以及 300-VW 人工標註三個目標）的範圍。PC-GPU 欄不放 VIGIL（它的模型在 CPU 上跑，數字偏貴；2026-12-28 使用者定）：

| 方法 | PC-CPU | PC-GPU（快） | N6 | PC-GPU（慢） |
|---|---|---|---|---|
| BoxCensus | 0.043–0.11% | 0.19–0.46% | 0.33–0.92% | 0.10–0.24% |
| 16×16 差分 | 0.45% | 2.0% | 10.3% | 1.0% |
| Statues | 0.47% | 2.0–2.1% | 11.9% | 1.1% |
| kalman | 0.014–0.017% | 0.061–0.075% | 0.21–0.26% | 0.032–0.039% |
| ORB＋LK＋NCC | 4.7–5.1% | 20–22% | 106–116% | 11–12% |
| VIGIL | 1.3% | —（不放） | 10.0–10.1% | —（不放） |

- **N6 上全畫面閘門約是 D 的 10–12%，PC-CPU 上降到 0.5% 以下，PC-GPU 上約 2%。** 偵測器越快，閘門成本佔的比例越大：N6 的 NPU 和 GPU 都屬於這種情況，這時閘門本身便不便宜才有影響。
- **BoxCensus 在每個平台上都是讀影像的閘門裡最便宜的。** 只有不讀影像的 kalman 比它低。不過兩者的差距在 PC 上變小：全畫面閘門是 BoxCensus 的倍數，N6 約 11–36 倍，PC-CPU 約 4–11 倍。

### 3. 每幀總時間（÷ D）的排名

- **在 PC-CPU、PC-GPU（快、慢兩種狀態）、熱快取的 PC 上，排名都和 N6 相同：**
  - F1 ≥ 0.95 的 7 個目標，BoxCensus 都是每幀總時間最低（7/7）；
  - F1 0.90 是 fixed 最低（2/2），和論文主表一致。
- **BoxCensus ÷ fixed：** N6 0.49–0.76、PC-CPU 0.44–0.69、PC-GPU（快）0.46–0.71。
- **BoxCensus ÷（BoxCensus 以外最低的方法）：**
  - N6 0.49–0.76（最低的是 fixed 或 kalman）；
  - PC-CPU 0.72–0.91（多半是 16×16 差分：PC 上它的閘門只有 D 的 0.45%，呼叫率又比 fixed 低）；
  - PC-GPU（快）0.61–0.77。
  - 也就是說，PC-CPU 上 BoxCensus 領先的幅度最小。

### 4. GPU 偵測器的兩種狀態（要注意）

- ORT CUDA 的推論段在這台 Windows 桌機上有兩種狀態，一進入就持續整段片段：
  - 快狀態約 2.9 ms，D 約 3.7 ms；
  - 慢狀態約 5.9 ms，D 約 7.0 ms。
- 慢狀態時 GPU 時脈仍是 2,850 MHz（P1）、使用率約 20%，瓶頸在 CPU 端送出 kernel。這是 WDDM 模式，GPU 同時要服務 Chrome、Teams、Discord 等桌面程式。
- 改綁核心、把 CUDA 輔助執行緒移開、設計時器解析度，都沒有穩定消除。
- 三輪量測合併後依片段分類：冷快取快 27 段、慢 39 段；熱快取快 18 段、慢 48 段（`cuda_states.csv`）。
- **主表的 PC-GPU 用快狀態**，慢狀態並列。慢狀態下 GPU 欄的比例約是快狀態的 0.52 倍（3.66 ÷ 7.00）。

## 和計畫的差異

- **CUDA 的核心綁定：**
  - 整個行程綁在一顆邏輯核心時，CUDA 的輔助執行緒和主執行緒互搶，時間會變兩倍。
  - 所以 CUDA 的行程可用 8 顆 P-core，主執行緒仍固定在 CPU 2，和閘門同一顆。CPU 偵測器、VIGIL 模型、C 閘門照計畫綁單一核心。
  - 另外留了 `--isolate` 和 `--timer1ms` 兩個診斷選項，正式量測沒用。
- **GPU 的 D 報兩種狀態：** 計畫只有一個值，見結果第 4 點。CUDA 量了 3 輪（第 1 輪只給遮罩、第 2、3 輪固定主執行緒）並合併；第 3 輪每幀 5 次。
- **VIGIL 在 PC 上兩個資料集各自量：** N6 只量了 AMI、兩個資料集共用。兩個資料集的結果幾乎相同（162 和 163 µs）。
- **PC-GPU 欄的 VIGIL 模型跑在 CPU：** 這是照你「閘門在 CPU」的設定。實際的 GPU 系統大概會放在 GPU，所以這欄的 VIGIL 偏貴，開工前的清單已經提過。

## 自己修掉的小問題

- **頻率估計：** 原本用相依的 add 立即數鏈，結果算出 26 GHz。這代 Intel 核心會在重新命名階段把連續的 add 立即數合併，所以改成 imul 鏈（延遲 3 個週期）。
- **Statues 計時：** 中間多一次讀 TSC，原本少扣一次開銷，已改正。
- **Windows API 宣告：**
  - `GetSystemCpuSetInformation` 要 `_WIN32_WINNT=0x0A00` 才有宣告；
  - Python 用 ctypes 設定核心綁定時，沒宣告 HANDLE 型別，64 位元下被截成 32 位元，第一次 ONNX 量測因此在開頭失敗（`results/esl_w16/logs/pc_cost_measure_20261228.log`）。修好後重跑（`pc_cost_onnx_20261228.log`）。
- **彙整程式：** pandas 的 `L.mode` 指到 DataFrame 的 `mode()` 方法，改成 `L["mode"]`。另外修正人工標註目標的標題。

## 當機重跑紀錄

- 沒有當機。
- 第一次 ONNX 量測因為上面的 ctypes 問題，一開始就停了。C 閘門那段已經完成，沒有重跑。
- 第 2 輪 ONNX 量測（`pc_cost_onnx2_20261228.log`）用新的 CUDA 綁定重跑全部 ONNX 項目：CPU 偵測器和 VIGIL 是正式值；CUDA 和第 1、3 輪（`pc_cost_cuda3_20261228.log`）合併。

## 發現的既有小問題（2026-12-28 已修，見 `docs/acceptance/census_ver_fix_prop2.md`）

- **論文用的 N6 BoxCensus 比對成本偏低 0.47%（AMI）／0.35%（300-VW）。**
  - 位置：`results/n6/E2_gates.csv`，由 `scripts/n6/p9_report.py` 產生，`n6cost` 讀它。
  - 原因：彙整時「上一幀臉數」用 `shift(1)`，跨了片段邊界。片段 1、2 的第 0 幀板子沒有量比對（記 0），卻除上前一段最後一幀的臉數，每個資料集多算進 2 個 0。
  - 影響：比對每張臉只有 10–35 µs。用正確的比對成本重算，BoxCensus 在主表 9 個目標的 N6 每幀時間多 0.007–0.015%（例如 AMI F1 0.95：1.00887 → 1.00897 ms），結論不變。**更正：** 這裡原本寫「主表到小數第 3 位不變」是錯的；實際重產後，300-VW 有 3 格（偵測器 0.90、0.95、人工標註 −0.05）從 1.105 變成 1.106 ms。
  - 修正後 `E2_gates.csv`、論文表格和所有下游結果都已重產。

## 需要使用者決定的事（2026-12-28 已決定）

1. **放不放論文：** 用在論文的跨平台翻轉圖，放哪裡之後定。
2. **PC-GPU 的 D：** 主值用快狀態（3.7 ms）；慢狀態（7.0 ms）的數字留在結果檔，不另外整理。
3. **N6 BoxCensus 比對的既有小問題：** 修了，見 `docs/acceptance/census_ver_fix_prop2.md`。
4. **熱快取：** 不報。
5. **另外：** PC-GPU 欄不放 VIGIL；命題 2 的篩選核對見 `docs/acceptance/census_ver_fix_prop2.md`。

## 檔案

- **程式：**
  - `gate_sim/esl/pccost.py`：準備輸入、量測、彙整、成本模型；
  - `n6/host/pcbench/`：`pc_bench.c`、`pc_shim.h`、`build.sh`；
  - `scripts/pc/pc_onnx_time.py`。
- **結果（`results/esl_w16/pc_cost/`）：**
  - `PC_COST.md`：所有表格；
  - `unit_cost_table.csv`：三欄並排；
  - `gate_ratio_main.csv`：主表操作點；
  - `unit_costs_long.csv`、`unit_costs_pc.json`；
  - `cuda_states.csv`、`checks.json`、`env.json`、`inputs.csv`；
  - `raw/`：逐幀紀錄。
- **log：** `results/esl_w16/logs/pc_cost_*_20261228.log`、`pc_venv_gpu_install.log`。
- **編譯紀錄：** `n6/host/pcbench/build/pc_compiler.txt`、`pc_simd_check.txt`。
- **不進 git：** 輸入檔 `cache/pc_bench/`（含影格，約 330 MB）；GPU 版 ONNX Runtime 的 venv `.venv_gpu/`。
