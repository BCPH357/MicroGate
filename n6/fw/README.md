# STM32N6 量測韌體（P6–P9）

板子：STM32N6570-DK（開發模式，韌體由 gdb 載入 AXISRAM1 執行）。CPU 800 MHz、NPU 1 GHz（ST 預設超頻）。

## 1. 部署版網路（P6）

```
stedgeai generate -m models/yolov8n_face_320/yolov8n_face_320_qdq_int8_stedgeai.onnx --target stm32n6 \
  --st-neural-art "face_deploy@C:/n6_face/n6/fw/mpool/user_neuralart_face.json" --c-api st-ai \
  --inputs-ch-position chlast --input-data-type uint8 --no-inputs-allocation \
  -o cache/n6_build/gen_deploy/out -w cache/n6_build/gen_deploy/ws
```

- 用的是 ST Edge AI Core 4.1.0（`C:/ST/STEdgeAI/4.1`），和 `results/stedgeai/` 的估算同版本。編譯選項同 `profile_default`（-O3 …）。
- `mpool/stm32n6_face.mpool` 和 ST 的 `stm32n6.mpool` 只差兩處：
  - octoFlash 從 0x71000000 搬到 0x77D00000（3 MB）。flash 前段留給重播片段（0x70100000 起），最前面 1 MB 留給之後功率實驗要燒的開機韌體。
  - cpuRAM2（AXISRAM2）設成 0。原本編譯器也沒用到它，現在整塊給影格緩衝、命令區與結果區。
- 這份編譯和原本 `results/stedgeai/` 那份比：
  - 權重 blob 逐位元組相同（`results/n6/E0/weights_sha256.txt`）。
  - epoch 一樣 112 個（102 純 NPU／6 混合／4 純 CPU），activation 一樣 839.551 kB。
  - 只差在輸入格式：uint8、channel-last，由應用程式提供輸入緩衝；NPU 直接讀 AXISRAM2 的 RGB888 影格，和 DCMIPP 寫進去的格式相同。
- 權重燒錄和 `stedgeai validate --mode target` 用的是 ST 的 NPU_Validation 專案：
  - 專案從本機 ST 安裝複製到 `cache/n6_build/st41`，不進版本庫。
  - 燒錄用 `n6_loader.py --config loader/tools.json --loader-config loader/loader_validate.json`。
  - validate 用 `scripts/n6/p6_e0_validate.py`。

## 2. 量測韌體

```
make -C n6/fw          # → cache/n6_build/fw/bench.elf、gates_fw.dis（反組譯）
```

- **系統初始化**照 NPU_Validation（時脈、快取、NPU、PSRAM／NOR 記憶體映射、RISAF），量測期間不用 UART。
- **編譯旗標**：`n6/gates/*.c` 與 `app/*.c` 一律用 `-O2 -mcpu=cortex-m55+nomve+nodsp`（純量）；ST 的檔案照原本的設定。
- **記憶體配置**見 `app/bench.h`。
- **主機流程**（`scripts/n6/n6_bench.py`）：
  1. CubeProgrammer powerdown 重置。
  2. 啟動 ST-LINK_gdbserver。
  3. gdb 載入 → 停在 `bench_wait()` → 把命令 restore 到 0x34150000 → 繼續 → 停在 `bench_done()` → dump 0x34160000 起的結果。
- **重播片段**（P5 的映像）燒在 0x70100000，一次燒一個資料集，約 16 分鐘。燒錄前要先 powerdown 重置，不然 hotplug 會認不到晶片。

| 檔案 | 內容 |
|---|---|
| `app/main.c` | 初始化、命令分派 |
| `app/npu.c`、`app/post.c` | 偵測器三階段（快取同步／NPU／反量化＋解碼＋NMS） |
| `app/clips.c` | 片段讀取：CPU 複製到預填 114 的緩衝區中間，再 clean+invalidate，模擬 DMA 剛寫入 |
| `app/prof.c` | DWT 計時、PMU（L1 D-cache refill／access）、冷快取、WFI 等待 |
| `app/e1.c` | E1 偵測器分段時間，以及 CPU letterbox 參考 |
| `app/e2.c` | E2 閘門單項測試 |
| `app/e4.c` | E4 端到端重播 |
| `app/orbroi.c` | orb_ncc 的板上 ROI 實作 |
| `app/pwr.c`、`app/pwr.h` | P10 前置（2026-12-21）：GPIO 階段標記、TIM2 每幀喚醒、HPDMA 搬影格、分段標記 `pwr_mark()`、自我測試（mode 10） |

執行與分析：`scripts/n6/p7_e1.py`、`p8_e2.py`、`p9_e4.py`、`p9_report.py`。結果在 `results/n6/`。

## 3. P10 功率前置（計畫書 4.6.0）

- **GPIO 階段標記：** PE9／PE10／PE13（ARDUINO D3／D5／D6，CN11 pin 4／6／7），一次寫 BSRR。碼的定義見 `app/pwr.h`。
- **TIM2：** 10 MHz、軟體延伸成 64 位元。時間槽用比較中斷喚醒 WFI，取代 SysTick 1 kHz；量測迴圈期間暫停 SysTick。跨 WFI 的時間一律用 TIM2 量：除錯器下 DWT 在 WFI 時仍在數（自我測試實測），脫離除錯器後不保證。
- **HPDMA1 channel 12（2D）：** 一列一個 block，重複 act_h 次。傳完中斷喚醒，接著 clean+invalidate 影格區域，快取狀態和 CPU 複製版相同。
- **E4 的 P10 路徑：** `args[5]` bit0 = 1（DMA＋TIM2＋暫停 SysTick＋階段標記）。0 是 P6–P9 原本的路徑，程式不變；每幀紀錄多了 `tim_late`、`tim_load` 兩欄（原本的路徑為 0）。
- **檢查：** `scripts/n6/p10_prereq.py pwrtest`（自我測試）、`p10_prereq.py a4`（P10 路徑重跑 E4，和 P9 紀錄逐幀比），結果在 `results/n6/P10_prereq/`。
- **持續負載（MODE_PWRHOLD = 11，2026-12-22）：** `p10_prereq.py hold --kind 0|1|2`：0 = 閒置 WFI、整段固定階段碼（碼 7 用來量標記線電壓）；1 = 偵測器連續跑（量程檢查）；2 = 每幀都跑（依片段幀率，DMA＋偵測器）。給量程檢查、和電表比用，除錯器連著也能跑。結果 `results/n6/P10_bench/hold_<tag>.json`。
- **閘門長迴圈（MODE_GATELOOP = 13，2026-12-22，`app/gl.c`；計畫書 4.6.4）：** 每週期：準備（碼 5；census 比對的模板、差分和 Statues 的參考用還在緩衝裡的上一幀算）→ DMA 搬這一幀（碼 1）→ 關鍵幀等準備（碼 5）→ WFI 20 ms（碼 0）→ 閘門段 20 ms（碼 2；每次呼叫前 `dcache_cold()`，和 E2 相同）。閘門 0 = 只做冷快取準備（驗證準備和閘門功率差不多）、1 census 比對、2 census 取點、3 16×16 差分、4 Statues、5 kalman、6 orb_ncc 追蹤幀。orb_ncc 追蹤一次約 26 ms，每週期只追一幀（和 E4 一樣逐幀往下，關鍵幀每 30 幀、在準備階段做，不算閘門段）。參數和 payload 和 E2 同一套（`p10_boot.py gl_clip_params`）。info 記閘門段總時間（TIM2）和冷快取／閘門兩部分的 DWT 週期數，冷快取的時間比例從除錯器功能測試讀。PC 端 `power.gateloop_stats`、`cold_correct`。
- **ESP32-S3 讀取程式：** `n6/esp32/n6pwr_logger/`（Arduino，ESP32 core 2.0.14 編譯通過）。PC 端錄製用 `scripts/n6/p10_logger.py`，分析用 `gate_sim/esl/power.py`、`scripts/n6/p10_power.py`。
- **從 flash 開機（A5，2026-12-22，`docs/acceptance/P10_bench.md`）：**
  - 流程：開機 ROM → FSBL（`boot/fsbl.c`、`boot/fsbl.ld`；載入到 0x34180400）→ 初始化 NOR → 把量測韌體映像複製到 0x34000000、檢查 CRC → 在 BENCH_IN 寫入 MODE_SCHED → 跳過去 → 量測韌體照平常初始化，照排程跑（`app/sched.c`）。
  - flash 配置（`app/boot_img.h`）：0x70000000 FSBL（ST 簽章標頭）、0x70040000 映像（32 B 表頭＋`bench.bin`）、0x700F0000 排程（16 B 表頭＋每段 144 B＋payload）。
  - 編譯、簽章、燒錄：`scripts/n6/p10_boot.py build`／`flash [--sched check --sec 60]`／`flash-sched`（只換排程）。Makefile 目標 `fsbl`、`appbin`；要在 Git Bash 下跑 make（recipe 用 `mkdir -p`）。
  - 上板前的驗證：`p10_boot.py devtest`（除錯器下直接 MODE_SCHED）、`ramtest`（gdb 把 FSBL 放進 RAM 跑；除了開機 ROM 讀標頭以外整條路都驗到）。
  - FSBL 一定要做的兩件事（2026-12-22 板上試出來的）：自己打開 XSPIM 時脈（ST 的 BSP 只在 PSRAM 那一路打開）；XSPI2 核心時脈用 IC3（PLL1 分頻），用 HCLK 時命令一直忙碌、逾時。FSBL 不碰 OTP 熔絲。
  - FSBL 的標記線：執行中碼 6；失敗時碼 6 和錯誤碼交替（1 NOR 初始化、2 記憶體映射、3 映像表頭、4 CRC）。
  - 排程：每段前後各 20 ms 碼 0 和 `pwr_mark(id)`（段的內容是碼 7 時，不留碼 0 標記會解不出來），最後 `pwr_mark(255)`；每段的結果表頭在 BENCH_IN + 0xC000（最多 128 段）（`p10_boot.py readlog` 用 CubeProgrammer 熱插拔讀，還沒上板試過）。排程：`check`（檢查用）、`e57_<ds>`／`e57test_<ds>`（E5–E7）、`gl_<ds>`／`gltest_<ds>`（閘門長迴圈）；相同的 payload 只存一份（2026-12-22 起）。
  - 開機開關（UM3300 Table 7）：SW1 = BOOT1、SW2 = BOOT0；兩個都在 0（ST 範本寫的 1-2 位置）是 flash 開機，SW1 在 1-3 是除錯器用的 development boot。
