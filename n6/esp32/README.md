# P10 功率量測：接線與 ESP32 讀取程式

計畫書 4.6.1。讀取程式：`n6pwr_logger/n6pwr_logger.ino`（ESP32-S3-DevKitM-1，紀錄走晶片內建的 USB）。

## 接線對照表（2026-12-22）

來源：
- N6 端：UM3300 Rev 1，Table 16（ARDUINO 接頭）、Table 24（I/O 配置；PE9／PE10／PE13 板上沒有接其他功能）。
- ESP32 端：Espressif「ESP32-S3-DevKitM-1 User Guide」的 Header Block（J1、J3）。

### 1. 供電（主電流路徑）

| 從 | 到 | 說明 |
|---|---|---|
| 實驗室電源 ＋（7.2 V，限流 0.8 A） | INA226 **IN+** | 高側量測 |
| INA226 **IN−** | N6 **CN8 pin 8（VIN）** | |
| 實驗室電源 − | N6 **CN8 pin 6 或 7（GND）** | |
| N6 **JP2** | 撥到 **5V_VIN** | UM3300 7.4.4：這個模式沒有輸入電流保護，建議最多取 800 mA |
| INA226 **VBUS**（模組上常標 VBS） | IN−（VIN 板子那側），用一條短線跳過去 | 模組有單獨拉出 VBS 腳時，板上通常沒接，要自己接。只有檢查模式用得到（和 20 V 檔電表比 VIN）；沒接的話量測模式照常，但檢查模式讀到的匯流排電壓沒有意義 |

IN+／IN− 接反時分流讀數是負的；ESP32 的標頭和 PC 端會看得出來。

### 2. INA226 ↔ ESP32-S3-DevKitM-1

| INA226 | ESP32 GPIO | DevKitM-1 排針 |
|---|---|---|
| VCC | 3V3 | **J1-1** |
| GND | G | **J1-22** |
| SDA | GPIO8 | **J1-10** |
| SCL | GPIO9 | **J1-11** |
| ALERT | GPIO10 | **J1-12**（開汲極；ESP32 開內部上拉） |
| A0、A1（有拉出來才接） | 接 GND | I²C 位址 0x40。模組沒拉出來就不用管：位址由模組板上決定，韌體開機時自動掃 0x40–0x4F，找製造商 ID 0x5449 的那顆，標頭印 `ina_addr` |

### 3. N6 階段標記 ↔ ESP32

| N6 接頭 | N6 腳位（Arduino 名稱） | 階段碼位元 | ESP32 GPIO | DevKitM-1 排針 |
|---|---|---|---|---|
| **CN11 pin 4** | PE9（D3） | bit0 | GPIO4 | **J1-6** |
| **CN11 pin 6** | PE10（D5） | bit1 | GPIO5 | **J1-7** |
| **CN11 pin 7** | PE13（D6） | bit2 | GPIO6 | **J1-8** |
| **CN12 pin 7**（GND；或 CN8 pin 6／7） | GND | — | G | **J3-1**（或 J1-22） |

- **共地：** ESP32、INA226、N6、實驗室電源的負極要接在一起。最好都接到 N6 的 GND，接成一點。
- **選配：** 三條標記線各串一顆 1 kΩ。這樣 ESP32 沒上電時，N6 輸出高電位也不會經保護二極體灌電流進去。對 ESP32 輸入的延遲是奈秒級，沒有影響。
  - 不串也可以，量到的資料一樣（ESP32 端是不帶上下拉的輸入，平常只有漏電流）。只要守住上電順序：先插 ESP32 的 USB，再開實驗室電源；關的時候先關實驗室電源，再拔 ESP32。N6 開著的時候不要拔 ESP32，要拔就先拔標記線。
- **電壓：** PE9、PE10、PE13 在 VDD 電源域，板上是 3.3 V。來源是 DS14791 Rev 12 腳位表的註 2，以及 UM3300 Table 16 註 1。不在 SD 卡用的、可切 1.8 V 的 VDDIO5（PE4 才是）。
  - ESP32-S3 輸入要約 2.5 V 以上才算高電位，3.3 V 夠。
  - 實際電壓可以量一次：韌體跑 `p10_prereq.py hold --kind 0 --code 7`（三條線都高），用電表量 CN11 pin 4／6／7 對 GND。
- **三條線同時改變：** 韌體一次寫 port E 的 BSRR，三支腳在同一次匯流排寫入裡改變。ESP32 任一支腳變化就進中斷，用一次 `GPIO_IN` 讀三個位元。

### 4. USB

| 連接 | 說明 |
|---|---|
| ESP32 的「ESP32-S3 USB」口（內建 USB，GPIO19／20）→ PC | 紀錄與燒錄都走這個口。另一個 USB-to-UART 口可以不接 |
| N6 的 ST-LINK（CN6）→ PC | 只在開發模式（除錯器載入）時接，例如量程檢查、和電表比。正式量測（從 flash 開機）時拔掉 |

JP2 撥在 5V_VIN 時，板子的 5 V 只來自 VIN。ST-LINK 的 USB 只供 ST-LINK 自己。

### 5. 電表（只做一次對照）

| 電表 | 檔位 | 量哪裡 |
|---|---|---|
| 一台（DM-3200 或 YF-3503） | 200 mV | 分流電阻兩端（IN+ 對 IN−） |
| 另一台 | 20 V | VIN：CN8 pin 8 對 GND |
| 任一台，量一次 | 20 V | 5 V 軌：CN8 pin 5 對 GND。論文的 5 V 等效功率用這個值 |

## INA226 設定

依據 TI SBOS547C。

| 模式 | 用途 | 設定 | 一筆的時間 | 分流積分蓋到的時間 |
|---|---|---|---|---|
| 5（預設） | 量測 | 只轉換分流、連續，VSHCT 588 µs、AVG 1 | 名目 588 µs（約 1.7 kHz）；這顆實測 513 µs（約 1.95 kHz） | 一筆接一筆 |
| 7 | 和電表比 | 分流＋匯流排輪流（588 ＋ 140 µs） | 728 µs（約 1.37 kHz） | 約 81% |

- **假 ALERT 中斷（2026-12-22 板上發現，已修）：** 讀 Mask 放開 ALERT 的那一刻，約 3–4% 的週期會多進一次 FALLING 中斷，舊版會多讀一筆舊值（3 秒多約 250 筆）。現在兩道過濾：中斷裡腳位已經是高就丟掉（`spurious_alert` 計數）；讀 Mask 時 CVRF = 0 就丟掉樣本（`stale` 計數）。修完後 5 秒 10,045 筆，和「時長 ÷ 513 µs」相符，missed 0、stale 0。樣本時間戳有約 ±15 µs 的中斷延遲抖動。

- datasheet 寫的轉換時間是典型 588 µs、上限 646 µs。PC 端用實際的 ALERT 間隔（中位數）當週期。
- 分流滿刻度 ±81.92 mV，1 LSB = 2.5 µV。0.1 Ω 時是 819 mA、25 µA。

## 編譯與燒錄

```
"C:/Program Files (x86)/Arduino/arduino_debug.exe" --verify --board esp32:esp32:esp32s3:USBMode=hwcdc,CDCOnBoot=cdc ^
    --pref "build.path=<Windows 路徑>" n6/esp32/n6pwr_logger/n6pwr_logger.ino
```

- build.path 要用反斜線的 Windows 路徑：用斜線時，ESP32 平台複製 partitions.csv 那一步會失敗。
- 燒錄把 `--verify` 換成 `--upload --port COMx`。2026-12-22 實際燒錄時 Arduino IDE 的上傳會寫入逾時，改用 esptool 加 `--before usb_reset` 才成功（指令：`esptool.exe --chip esp32s3 --port COMx --before usb_reset --after hard_reset write_flash -z --flash_mode keep --flash_freq keep --flash_size keep 0x0 <bootloader.bin> 0x8000 <partitions.bin> 0xe000 <boot_app0.bin> 0x10000 <n6pwr_logger.ino.bin>`，bin 檔在 build.path）。
- 第一次燒錄如果認不到：按住 BOOT 鍵再按 RESET，讓晶片進下載模式。

## PC 端

```
.venv/Scripts/python.exe scripts/n6/p10_logger.py header                      # INA226 ID：mfr 0x5449、die 0x2260
.venv/Scripts/python.exe scripts/n6/p10_logger.py avg --seconds 20 --r-shunt 0.1   # 和電表比（自動切檢查模式）
.venv/Scripts/python.exe scripts/n6/p10_logger.py record --seconds 70 --name range_det --r-shunt 0.1
.venv/Scripts/python.exe scripts/n6/p10_power.py range cache/n6_power/raw/range_det.bin
```

`--port` 不給時，會自動找 Espressif 內建 USB（VID 0x303A）。

## 2026-12-22 實機紀錄
- **INA226 位址是 0x44**（這個模組沒拉出 A0／A1）；程式開機時自動掃 0x40–0x4F，標頭印 `ina_addr`。
- **INA226 被碰到會回到出廠設定**（0x4127、ALERT 關掉）：程式在 10 ms 沒有 ALERT 時回讀設定，不對就重新設定，次數記在狀態 3 紀錄的 `reinit`（PC 端 `ina_reinit`，有的話會警告）。量電表時盡量別碰模組的 VCC／GND 排針。
- **讀數偏低，要乘校正係數 k = 1.094**：INA226 只讀到分流電阻本體兩端電壓的約 91.4%（DM-3200 200 mV 檔量 4 個電流，`results/n6/P10_bench/cal_k.json`）。`p10_power.py` 預設乘 k。
- **PC 開 USB 口要把 DTR／RTS 設成 0**：ESP32-S3 內建 USB 把它們當重置線，開關埠時可能重開、寫入卡住（`p10_logger.py` 已處理）。
- **VBS 沒接**：只有檢查模式讀 VIN 用得到，量測不需要。

