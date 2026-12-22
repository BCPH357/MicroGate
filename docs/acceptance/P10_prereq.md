# P10 前置：A1–A4、B3、B1、E 分析程式（2026-12-21）

> 計畫書 4.6.0、4.6.1。這一輪沒有量功率：INA226 到了，ESP32-S3 和電表還沒接。所有板上檢查都在除錯器下跑。

## 0. 摘要

- **計畫書先對齊**（v4.2）：論文主張、能量的報法、偵測器能量的擬合法、每幀都搬影格、Statues／kalman／VIGIL 用模型推，都寫進 1.1、1.4、4.6.3。
- **A1–A3 韌體完成**，板上自我測試全部通過：
  - GPIO 階段標記：讀回 0–7 正確。
  - TIM2：10 MHz，用 DWT 校對差 0.8 ppm。
  - 時間槽：TIM2 比較中斷喚醒，延遲最多 0.4–0.5 µs（原本 SysTick 1 kHz 平均約 0.4–0.5 ms）。
  - DMA 搬影格：和 CPU 複製逐位元組相同，AMI 1.06 ms、300-VW 0.76 ms（CPU 複製 2.00／1.40 ms）。
- **A4 決策一致性：** P10 路徑重跑整個 E4（2 個資料集 × 3 段 × 6 個方法 × 3 次重播 = 36 組）。
  - 呼叫序列和 P9 的 E4 逐幀相同，0 幀不同。
  - 呼叫幀的框逐位元相同；3 次重播決策相同；錯誤 0。
  - 偵測器時間差 ≤ 0.01%。閘門時間差 −0.8 ～ +2.8 µs（下面 2.2 節）。
- **B3 供電路徑：** 建議 JP2 撥 USB_SNK，從 USB1（CN18）用 USB-C 電源轉接器供電，分流電阻串在 VBUS。這樣 ST-LINK 不算在內，也不必接 PC。需要你準備轉接板（第 6 節）。
- **B1：** ESP32-S3 讀取程式編譯通過，還沒上硬體。PC 端錄製腳本寫好，要裝 pyserial。
- **E 分析程式：** `gate_sim/esl/power.py`，有 11 個單元測試（合成串流）。全部 65 個測試通過。

## 1. 做了什麼

### 1.1 計畫書與索引（v4.2，你 2026-12-21 給的決定）
- **1.1、0.2、3.1 定位表：論文主張。** 相對每幀都跑說省電；相對其他方法說「F1 ≥ 0.95 時處理成本較低」；不主張比 fixed 省電；F1 0.90 時 fixed 比較省，照實放在 Pareto 圖和內文。
- **1.4 新增 5 筆決定：** 主張、能量報法、偵測器能量擬合、每幀都用 DMA 搬影格、Statues／kalman／VIGIL 用模型推。
- **4.6.3 重寫：**
  - 能量表兩欄（整板、扣掉底線）。
  - Pareto 圖：F1 對每幀能量，含 fixed。
  - 表 III 加「每次能量」欄。
  - 空畫面比例圖維持時間版。
  - E6 偵測器每次能量：主值 = fixed 掃呼叫比例的擬合斜率，分流 ±1% 一起報。「每幀都跑」的 NPU 階段積分只當檢查，不另外量。
- **2 節 P10 那一列：** 驗收標準跟著改。
- **`RESEARCH_INDEX.md` 第 7 節：** 拿掉能量版空畫面比例圖。

### 1.2 A1–A3 韌體（`n6/fw/app/pwr.c`、`pwr.h`）
- **A1 GPIO 階段標記：**
  - 腳位：PE9／PE10／PE13（ARDUINO D3／D5／D6，CN11 pin 4／6／7），一次寫 BSRR，3 條線同時改變。UM3300 Table 16 和 I/O 表裡，這 3 支腳沒有接其他功能。
  - 碼：0 閒置（WFI）、1 搬影格、2 閘門（含呼叫後的 census 取點等關鍵幀處理）、3 偵測器（快取同步＋NPU＋後處理）、4 VIGIL 的 NPU、5 其他 CPU 工作、7 分段標記。
- **分段標記 `pwr_mark(id)`：** SYNC 10 ms → 8 個位元（碼 4／5，各 2 ms）→ SYNC 10 ms，PC 端 `power.decode_marks()` 解碼。
- **A3 TIM2 每幀喚醒：**
  - TIM2 跑 10 MHz，軟體延伸成 64 位元；用比較中斷喚醒 WFI，取代 SysTick 1 kHz。
  - 量測迴圈期間暫停 SysTick，只剩 TIM2、DMA、NPU 的中斷會叫醒 CPU。
  - 「檢查旗標 → WFI」之間關中斷，避免睡過頭。
- **A2 DMA 搬影格：**
  - HPDMA1 channel 12 的 2D 模式：一列一個 block，重複 act_h 次。
  - 傳完中斷喚醒，接著 clean+invalidate 影格區域，快取狀態和原本 CPU 複製版一樣。
  - 通道屬性照 ST 的 N6 範例（secure、privileged、CID 1）；RISAF 原本就對 AXISRAM2 和 XSPI2 全開。
- **E4 加 P10 路徑：**
  - `args[5]` bit0 = 1 時：DMA 搬影格、TIM2 時間槽、暫停 SysTick、階段標記。
  - `args[5]` = 0 時是原本 P6–P9 的路徑，程式不變。
  - 每幀紀錄多 `tim_late`、`tim_load` 兩欄（+8 位元組）；`scripts/n6/p9_e4.py` 的紀錄格式跟著加。
- **自我測試（mode 10）：** TIM2 頻率、WFI 期間 DWT 是否在數、GPIO 讀回、50 個時間槽的延遲，以及每段片段 3 幀的 DMA 與 CPU 複製逐位元組比對。
- **純量檢查：** `gates_fw.dis`（閘門＋app，含 pwr.c）用 `n6/host/build.sh` 同一組樣式找 Helium／DSP 打包指令，0 個。

### 1.3 A4 決策一致性（`scripts/n6/p10_prereq.py a4`）
- 設定、片段、payload 和 P9 的 E4 完全相同（直接沿用 `p9_e4.py` 的函式），只把 `args[5]` 設成 1。
- 比對對象是既有的 `results/n6/E4_logs/`：
  - 呼叫序列：3 次重播都和舊紀錄第 0 次逐幀比。
  - 呼叫幀的框：逐位元比。
  - 時間：閘門、偵測器、關鍵幀處理；搬影格時間和時間槽延遲另報。

### 1.4 B3 供電路徑（UM3300 Rev 1）
- **5 V 來源由 JP2 選（7.4.1 Table 5）：**
  - 5V_STLK：ST-LINK USB CN6，出廠預設。
  - USB_SNK：USB1 CN18。
  - 5V_VIN：CN8 pin 8 的 VIN，經板上 LDO，最多 0.8 A。
- **CN6 不適合：**
  - ST-LINK 的 MCU 由 VBUS_STLK 經自己的 3.3 V LDO 供電（Figure 7），從 CN6 供電時它的耗電會算進去。
  - 從 CN6 供電時，板子要等和主機的 USB 列舉完成才會要 2 A（7.4.2），等於量測時要接 PC。
- **建議 USB1：**
  - JP2 撥 USB_SNK，用 USB-C 電源轉接器供電，分流電阻串在 VBUS；USB1 可供到 3 A（7.4.3）。
  - ST-LINK 不供電，量測時拔掉 CN6。
- **5V_VIN 不建議：** 量到的是 LDO 前的功率，不是「5 V 輸入」。
- **開機開關（Table 7）：** SW1 = BOOT1、SW2 = BOOT0。BOOT1 = 1 是 development boot（目前用的）；兩個都 0 是 flash boot。
- **CN2（7.4.6）：** 可以分開量 VDDCORE、VDDIO 等，但要拆 0 Ω 電阻，也不符合整板慣例，不用。
- 以上都寫進計畫書 4.6.1。

### 1.5 B1 ESP32-S3 讀取程式（`n6/esp32/n6pwr_logger/n6pwr_logger.ino`）
- **INA226 設定：** 連續量分流＋匯流排，AVG 1、VSHCT 588 µs、VBUSCT 140 µs，每 728 µs 一筆（約 1.37 kHz）。只讀原始暫存器，功率在 PC 上算。
- **讀取方式：** ALERT 設成「轉換完成」。中斷裡記時間，主迴圈讀分流、匯流排，再讀 Mask/Enable 放開 ALERT。超過 10 ms 沒 ALERT 就主動解除卡住，並記下次數。
- **階段標記：** 3 支腳任一改變，就在中斷裡記時間和碼。每筆樣本屬於哪個階段，由 PC 依時間窗算佔比；不在樣本當下取一次碼，因為 INA226 的分流量測窗比 ALERT 早 140–728 µs。
- **輸出：** 12 位元組固定長度的二進位紀錄（樣本、階段改變、每秒狀態、卡住解除）。
- **指令：** 'H' 標頭（含 INA226 ID）、'S'／'X' 開始／停止、'A' 取 1000 筆平均（B4 接線檢查用）。
- **編譯：** Arduino 1.8 + ESP32 core 2.0.14，`esp32:esp32:esp32s3` 通過，程式 277,249 B、RAM 22,784 B。
- **PC 端錄製：** `scripts/n6/p10_logger.py`（header／avg／record）。原始檔放 `cache/n6_power/raw/`（每次約 5 MB，不進 git）。

### 1.6 E 分析程式（`gate_sim/esl/power.py`、`scripts/n6/p10_power.py`）
- **解析與時間窗：**
  - 解析串流：照同步位元組重新對齊，展開 32 位元時間。
  - 每筆樣本的分流時間窗 [t − 週期, t − 週期 × 140／728]；週期用實測 ALERT 間隔的中位數。
- **分段與每段統計：**
  - 時間窗在 8 種碼的佔比；分段標記解碼；每段的平均功率。
  - 各階段「純」樣本平均：該碼佔比 ≥ 0.99。
- **同段差值與直接量法：**
  - 同一段內「某碼 − 閒置碼」的功率差與標準誤（`inseg_delta`）。
  - 偵測器直接量法（`det_direct`，檢查用）。
- **重複量測與擬合：**
  - 彙整重複量測，算 Type A。
  - 偵測器擬合 `fit_detector`：P = P0 + 每秒呼叫次數 × E_det，報 R²。95% 區間照 Dat 的 JCGM 101 Monte Carlo：Type A 用 t 分布（ν = 次數 − 1），分流 ±1% 用均勻分布當共同比例因子。
- **Dat 的量：** κ = E_active／E_idle（都是高於底線的邊際能量），底線佔比與最多能省。
- **能量模型 `frame_energy`：**
  - 接 `n6cost.summarize()` 的分項時間，每項乘上對應閘門量到的功率差，偵測器用每次能量。
  - 輸出兩欄：整板、扣掉底線。
- **測試：** `tests/test_power.py` 11 個，用合成串流（含分段標記、每 40 ms 的 DMA／偵測週期）驗證解析、佔比、標記解碼、每段平均、直接量法、擬合（含區間覆蓋真值）、能量模型。
- **CLI：** `p10_power.py segments` 先只做「每段統計」。E5–E7 的彙整要等量測排程定下來（第 3 節）。

## 2. 結果

### 2.1 自我測試（`results/n6/P10_prereq/pwrtest_ami.json`、`pwrtest_vw300.json`、`pwrtest_dma_*.csv`）

| 項目 | AMI 片段（A4 用的韌體） | 300-VW 片段（最終韌體） |
|---|---|---|
| TIM2 頻率（DWT 忙等 100 ms 對照） | 9,999,992 Hz | 9,999,991 Hz |
| WFI 期間 DWT／TIM2 | 1.0000009 | 1.0000012 |
| GPIO 寫 0–7 讀回 | 全對 | 全對 |
| 50 個 40 ms 時間槽的延遲（最大） | 0.4 µs | 0.4 µs |
| DMA vs CPU 複製（3 段 × 3 幀，整個影格緩衝） | 9/9 逐位元組相同 | 9/9 逐位元組相同 |
| DMA 一幀 | 1064.7–1065.6 µs | 762.0–763.0 µs |
| CPU 複製一幀 | 1995.5–1996.0 µs | 1402.1–1403.5 µs |

- WFI 期間 DWT 仍在數，這是接著除錯器時的結果。脫離除錯器後不保證，所以跨 WFI 的時間一律用 TIM2。

### 2.2 A4（`results/n6/P10_prereq/A4_check.csv`，逐幀紀錄在 `E4p_logs/`）

**決策：** 36 組全部：
- 呼叫序列 0 幀不同（每組 3 次重播都和舊紀錄比），呼叫次數和舊紀錄相同。
- 呼叫幀的框逐位元相同；3 次重播決策相同。
- NPU 錯誤 0、DMA 錯誤 0、時間槽整個錯過 0 幀。

**時間（P10 路徑 − 原本的路徑，每段片段第 0 次重播的每幀平均）：**

| 方法 | 每幀閘門時間差 | 相對 | 偵測器（a+b+c） | 呼叫後的關鍵幀處理 |
|---|---|---|---|---|
| census A | −0.80 ～ −0.52 µs | −5.4% ～ −1.4% | ±0.01% 內 | −0.08% ～ 0.00%（census 取點） |
| C+D* | −0.78 ～ +0.52 µs | −2.1% ～ +0.1% | ±0.01% 內 | −0.07% ～ +0.01% |
| frame_diff＋逾時 | +2.69 ～ +2.84 µs | +0.1% | ±0.01% 內 | 0.00% |
| orb_ncc | −25.8 ～ +48.5 µs | −0.1% ～ +0.3% | ±0.01% 內 | −1.4% ～ −0.5%（ORB 關鍵幀） |
| fixed、每幀都跑 | −0.10 ～ −0.02 µs | （只有呼叫策略的記帳，約 0.7 µs） | ±0.01% 內 | +0.1 µs（同上） |

- **偵測器：** AMI 21.899 ms、300-VW 21.900 ms，舊的 21.900 ms；NPU 本身 21.741 ms。暫停 SysTick 不影響 NPU 的 WFE 等待。
- **census 閘門變快 0.5–0.8 µs，可能的原因（推測，沒有另外驗證）：** CPU 複製會經過 D-cache 讀 250 KB 來源、寫整個影格，把呼叫策略的資料擠出快取；DMA 不經過 CPU 快取。
  - 論文成本模型用的是 E2 冷快取的單位成本（每次量之前整個 D-cache clean+invalidate），不受這個影響。
  - 相對 DMA 路徑，冷快取的單位成本是偏保守的。
- **搬影格：**
  - AMI 1064.3 µs（舊 CPU 複製 1995.3 µs）、300-VW 761.7 µs（舊 1403.3 µs）。
  - 除錯器下 DWT 和 TIM2 量的差 ≤ 0.12 µs。
- **時間槽延遲：**
  - P10 路徑除了 orb_ncc，最大 0.5 µs；原本的路徑平均 400–500 µs、最大 0.5–1.0 ms（SysTick 1 kHz 的粒度）。
  - orb_ncc 有 3 段片段最大 1.0–1.7 ms（舊路徑同樣片段 2.6–3.7 ms）。原因：呼叫幀要做偵測器 21.9 ms＋ORB 關鍵幀 9–17 ms＋搬影格，會超過一個時間槽，下一幀晚開始。這是 orb_ncc 本身的負載，和新路徑無關。

## 3. 和計畫的差異

1. **階段標記用 3 條線，不是例子裡的 2 條。** 這樣才能把 VIGIL 的 NPU 和偵測器分開（4.6.4 要求），也能標分段。ESP32 多接一條線。
2. **「量測流程自動跑完」還沒做（A1 的一部分）。** 這次只做了分段標記（韌體 `pwr_mark` 和 PC 解碼都有）。
   - 排程本身（E5、fixed 各呼叫比例、各方法循環重播、閘門長迴圈的順序與時長）要和 A5 從 flash 開機一起做，因為排程要燒在 flash 裡。
   - 長迴圈的做法要等你決定扣除基準（第 6 節第 1 項）。
3. **閘門長迴圈的扣除基準，改提新的建議（計畫書 4.6.4，待確認）。**
   - 我在對齊計畫書時發現不能直接扣 E5 底線（它含 DMA）。先寫了「加量 E5a 閒置」，後來改成建議「同一段內閘門與 WFI 交錯，扣同一段的 WFI 樣本」：不必多量一個模式，也不受溫度漂移影響。PC 端用同一個函式（`inseg_delta`），「每幀都跑」的偵測器直接量法檢查也是這樣做。
4. **A4 用了兩個版本的韌體。**
   - 33 組在 A4 版本跑（sha256 267a07eb…，`a4_elf_sha256.txt`），之後加了 `pwr_mark()` 再編。E4 的程式路徑沒變，只多一個沒被呼叫的函式。
   - 300-VW 的 census A 3 組用最終版（08c184f1…）重跑，取代原本的列，結果一樣（`a4_final_build_census_A.log`）。
   - AMI 的自我測試在 A4 版本；300-VW 的自我測試在最終版。
5. **E4 每幀紀錄多 8 位元組。** 原本的路徑這兩欄是 0；`p9_e4.py` 的格式跟著改，舊的 E4 結果沒有重跑。

## 4. 自己修掉的小問題

- **`n6/fw/Makefile` 的目的檔沒有相依網路標頭檔（`$(NET)/*.h`）。** `.claude/rules/n6-board.md` 說過這個漏掉會造成板上和 PC 差 1/3，但 `n6/fw` 的 Makefile 沒加（`fw_vigil` 有）。已補上。
- **自我測試的結果檔原本固定叫 `pwrtest.json`，換資料集會蓋掉。** 改成 `pwrtest_<資料集>.json`，第一次（AMI）的檔案改名保存。

## 5. 當機重跑紀錄

- 沒有當機或重跑。A4 一次跑完：AMI 18 組 → 重燒 300-VW 片段 → 300-VW 18 組，log 在 `results/n6/P10_prereq/a4_run.log`。
- 300-VW census A 那 3 組是刻意用最終韌體重跑（第 3 節第 4 項），不是當機。
- 這一輪沒有多行程的 Python 工作。

## 6. 需要你決定的事

1. **閘門長迴圈的扣除基準（4.6.4）。** 建議同一段內閘門約 20 ms 和 WFI 約 20 ms 交錯，扣同一段的 WFI 樣本。替代做法是多量一個 E5a 閒置模式。
   - 附帶一個細節：INA226 一筆約 0.6 ms，分不出「冷快取維護」和「閘門」（census 比對每張臉只有 10–35 µs）。
   - 我的想法是整段 burst 標成閘門，用功率差 × E2 的單次時間，前提是兩者的 CPU 功率差不多，論文寫明。
2. **Pareto 圖的能量軸**用整板還是扣掉底線（兩種都會準備）。
3. **原本的拆解表要不要另外做。** 建議不做：閘門、偵測器的每次能量放表 III，底線功率、κ、底線佔比寫在內文。
4. **供電方式（4.6.1）。** 是否照建議走 USB1（JP2 = USB_SNK）。要的話需要：
   - 一個 USB-C 電源轉接器（5 V，≥ 1.5 A）；
   - 一個能把 VBUS 接出來、CC 線照常通過的 USB-C 轉接板，分流電阻接在那裡。
5. **ESP32-S3 和電表的狀況。** 到了以後我的順序是：
   - 裝 pyserial；
   - 燒 ESP32、讀 INA226 的 ID；
   - 電表量峰值電流，決定 0.1 Ω 夠不夠；
   - 接線檢查（B4）；
   - 再做 A5 從 flash 開機（要你撥 SW1／SW2）和量測排程。

## 7. 產出檔

- **韌體：**
  - 新增 `n6/fw/app/pwr.c`、`pwr.h`。
  - 修改 `app/e4.c`（P10 路徑）、`app/main.c`（初始化、mode 10）、`app/bench.h`（mode 編號）、`Makefile`（HAL DMA、網路標頭相依）。
  - `n6/fw/README.md` 加第 3 節。
- **ESP32：** `n6/esp32/n6pwr_logger/n6pwr_logger.ino`
- **PC：**
  - `gate_sim/esl/power.py`、`tests/test_power.py`；
  - `scripts/n6/p10_prereq.py`（pwrtest、a4）、`p10_logger.py`、`p10_power.py`；
  - 修改 `scripts/n6/p9_e4.py`（紀錄格式）。
- **結果：** `results/n6/P10_prereq/`
  - `pwrtest_ami.json`、`pwrtest_vw300.json`、`pwrtest_dma_ami.csv`、`pwrtest_dma_vw300.csv`
  - `A4_check.csv`、`E4p_logs/`（36 組逐幀 CSV＋呼叫幀的框）
  - `a4_run.log`、`a4_final_build_census_A.log`、`a4_elf_sha256.txt`、`tests.log`
- **文件：**
  - 計畫書 v4.2／v4.3（1.1、1.4、0、2、4.6.0、4.6.1、4.6.3、4.6.4、6）；
  - `RESEARCH_INDEX.md`；
  - `.claude/rules/n6-board.md`（P10 那幾點）。

## 8. 重跑

```
.venv/Scripts/python.exe scripts/n6/p10_prereq.py pwrtest            # 用目前 flash 裡的資料集
.venv/Scripts/python.exe scripts/n6/p10_prereq.py a4 --datasets ami vw300
.venv/Scripts/python.exe -m pytest -q tests                          # 65 個
"/c/Program Files (x86)/Arduino/arduino_debug.exe" --verify --board esp32:esp32:esp32s3 n6/esp32/n6pwr_logger/n6pwr_logger.ino
```
