---
paths:
  - "n6/**"
  - "scripts/n6/**"
---

# STM32N6 板上工作

- **板子：** STM32N6570-DK，用 ST-LINK（SWD）連線。開發模式下用 gdb 把韌體載入 AXISRAM1 執行，不是從 flash 開機。時脈：CPU 800 MHz、NPU 1 GHz。
- **主機端流程：** 照 `scripts/n6/n6_bench.py` 的 `run()`：
  1. CubeProgrammer powerdown 重置；
  2. 啟動 ST-LINK_gdbserver；
  3. gdb 載入，停在 `bench_wait()`；
  4. 把命令寫到 0x34150000；
  5. 停在 `bench_done()` 後，從 0x34160000 讀回結果。
  - 量測韌體在 `n6/fw/`；VIGIL 量測韌體在 `n6/fw_vigil/`（`scripts/n6/vigil_bench.py` 把 `n6_bench.ELF` 換掉後共用同一個 `run()`）。
- **燒錄外部 flash：**
  - 前一定要先 powerdown 重置，不然 hotplug 認不到晶片。
  - CubeProgrammer 的 `--download` 不接受 `.raw` 副檔名，要先複製成 `.bin`。
  - 外部 loader：`MX66UW1G45G_STM32N6570-DK.stldr`。
- **外部 NOR flash 配置**（不要重疊）：

  | 位址 | 內容 |
  |---|---|
  | 0x70000000–0x700FFFFF | P10 從 flash 開機：0x70000000 FSBL、0x70040000 量測韌體映像、0x700F0000 排程（`n6/fw/app/boot_img.h`） |
  | 0x70100000 起 | 重播片段（一次只放得下一個資料集；AMI 122 MB、300-VW 101 MB） |
  | 0x77C00000（1 MB） | VIGIL 閘門權重 |
  | 0x77D00000（3 MB） | 偵測器權重 |

  - 目前燒的是哪個資料集的片段，記在 `cache/n6_build/flash_state.json`；`n6_bench.flash_clips(ds)` 會自動判斷要不要重燒（約 16 分鐘）。
- **記憶體配置：** 見 `n6/fw/app/bench.h`、`n6/fw_vigil/app/vbench.h`。
  - AXISRAM2 整塊給應用程式（影格緩衝、命令區、結果區）；偵測器網路的自訂 mpool 把 cpuRAM2 設成 0。
- **網路編譯：**
  - 工具：ST Edge AI 4.1（`C:/ST/STEdgeAI/4.1/Utilities/windows/stedgeai.exe`）。
  - 偵測器：選項見 `scripts/n6/n6_common.py` 的 `GEN_OPTS`（輸入 uint8、channel-last、`--no-inputs-allocation`、mpool 在 `n6/fw/mpool/`）。
  - 第二個網路要用 `--name` 改名（VIGIL 用 `--name vigil`）。
- **ST 專案檔：** 系統初始化與 NPU runtime 用 `cache/n6_build/st41/`，從本機 ST 安裝複製過來，不在 repo 裡；複製方式見 `n6/fw/README.md`。
- **Makefile：** 目的檔必須相依網路標頭檔（`$(NET)/*.h`）。換網路後，量化刻度等巨集才會跟著重新編譯。這個漏掉過一次，造成板上和 PC 差約 1/3。
- **量測慣例：**
  - 每個閘門量測前呼叫 `dcache_cold()`，從冷快取開始；
  - 量測期間不用 UART；
  - 用 DWT 計時；
  - 用 PMU 的 L1 D-cache refill × 32 B 當實際讀取量。
- **板上 NPU 的輸出和 PC 的 onnxruntime 不是逐位元相同**（偵測器、VIGIL 都一樣）。所以比對呼叫序列時，用板上的框或分數在 PC 上重新模擬。
- **FPU 有雙精度**（MVFR0 = 0x10110221），kalman 用 double。
- **P10 功率：**
  - 從 flash 開機已完成（2026-12-22）：FSBL `n6/fw/boot/`，映像與排程用 `scripts/n6/p10_boot.py` 燒（細節 `n6/fw/README.md` 第 3 節）。開機開關 SW1 = BOOT1、SW2 = BOOT0；兩個都 0 是 flash boot，SW1 = 1 是 development boot。**2026-12-22 起板子的開關在 flash boot**；要用 gdb 跑 E1／E2／E4 前，請使用者把 SW1 撥回 1-3（flash boot 狀態下 gdb 流程沒測過）。
  - 電流校正係數 k = 1.094（`gate_sim/esl/power.py` 的 `CAL_K`，`p10_power.py` 預設乘上）；5 V 軌 5.01 V。正式數據不接 ST-LINK（接著時 VIN 電流少 22–25 mA）。
  - ESP32 燒錄：esptool 加 `--before usb_reset`（Arduino IDE 的上傳會寫入逾時）；PC 開 ESP32 的 USB 口前要把 DTR／RTS 設成 0，不然 ESP32 會重開（`p10_logger.py` 已處理）。
  - 量測時拔掉除錯連線。
  - 供電走 ARDUINO VIN（JP2 = 5V_VIN，實驗室電源 7.2 V、限流 0.8 A，INA226 串在 VIN）；接線對照表 `n6/esp32/README.md`。功率報 5 V 等效（電流 × 5 V 軌實測電壓）。
  - 量法見計畫書 4.6；前置的實作（階段標記腳位、TIM2、DMA、E4 的 `args[5]`）見 `n6/fw/README.md` 第 3 節。
  - 量測期間跨 WFI 的時間用 TIM2（`tnow()`），不用 DWT。
  - `n6/fw_vigil/` 也會編 `n6/fw/app/prof.c`、`clips.c`：這兩個檔不能呼叫 `pwr.c` 的函式，不然 fw_vigil 連結會失敗。
