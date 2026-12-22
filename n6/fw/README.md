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
- **ESP32-S3 讀取程式：** `n6/esp32/n6pwr_logger/`（Arduino，ESP32 core 2.0.14 編譯通過）。PC 端錄製用 `scripts/n6/p10_logger.py`，分析用 `gate_sim/esl/power.py`、`scripts/n6/p10_power.py`。
- **還沒做：** 從 flash 開機（要撥開機開關 SW1／SW2，UM3300 Table 7），以及脫離除錯器後自動跑完整個量測流程的排程。
