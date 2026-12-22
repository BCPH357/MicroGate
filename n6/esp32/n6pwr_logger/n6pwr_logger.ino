// P10 功率量測（計畫書 4.6.1）：ESP32-S3 讀 INA226，同時記錄 N6 的 GPIO 階段標記，二進位串流給 PC。
//
// 板子：ESP32-S3-DevKitM-1，紀錄走晶片內建的 USB（「ESP32-S3 USB」那個口，USB Serial/JTAG）。
//   編譯選項：USB Mode = Hardware CDC and JTAG、USB CDC On Boot = Enabled
//   （arduino-cli／arduino_debug：--board esp32:esp32:esp32s3:USBMode=hwcdc,CDCOnBoot=cdc）。
//   沒開 CDC On Boot 時改走 UART 橋（921600 baud），協定一樣。
//
// INA226（TI SBOS547C）：原始暫存器值直接送 PC（功率在 PC 上算；不用 INA226 的電流、功率暫存器）。
//   量測模式（預設，'M5'）：只轉換分流電壓、連續，VSHCT = 588 µs、AVG = 1 → 一筆接一筆，名目約 1.7 kHz（板上這顆實測 513 µs，約 1.95 kHz）；
//     每筆的積分時間就是這段時間本身（不和匯流排輪流）。供電走 VIN 時功率用「電流 × 5 V 軌實測電壓」，不需要匯流排電壓。
//   檢查模式（'M7'）：分流＋匯流排輪流、連續（588 µs ＋ 140 µs → 每 728 µs 一筆）；分流只蓋到約 81% 的時間。
//   ALERT 設成「轉換完成」（CNVR）：每筆轉換完成時拉低，ESP32 在中斷裡記時間，主迴圈讀分流（檢查模式再讀匯流排），
//   再讀 Mask/Enable 放開 ALERT。超過 10 ms 沒有 ALERT 就主動讀 Mask/Enable 解除卡住（記在 stalls）。
// 階段標記：N6 的 PE9／PE10／PE13（CN11 的 D3／D5／D6）接到這裡的 3 支腳；任一支改變就在中斷裡讀一次 GPIO_IN
//   （3 位元同一次讀），碼真的改變才記一筆。每筆 INA226 樣本屬於哪個階段，在 PC 上用時間軸對回去（gate_sim/esl/power.py）。
// 時間：esp_timer（µs，32 位元，約 71 分鐘回繞，PC 端展開）。
//
// 接線（ESP32-S3-DevKitM-1，J1 排針；完整對照表見 n6/esp32/README.md）：
//   INA226 VCC → J1-1（3V3）、GND → J1-22（G）、SDA → GPIO8（J1-10）、SCL → GPIO9（J1-11）、ALERT → GPIO10（J1-12）
//   N6 CN11-4（D3，PE9）→ GPIO4（J1-6）、CN11-6（D5，PE10）→ GPIO5（J1-7）、CN11-7（D6，PE13）→ GPIO6（J1-8）
//   N6 GND（CN12-7 或 CN8-6/7）→ ESP32 GND（J3-1）：必須共地
//
// 和 PC 的協定（scripts/n6/p10_logger.py）：
//   'H'：印一行 ASCII 標頭（'#N6PWR' 開頭，含 INA226 設定與 ID）
//   'S'：開始串流二進位紀錄；'X'：停止；'Z'：計數歸零
//   'M5'／'M7'：切換量測模式（只分流）／檢查模式（分流＋匯流排）；切換後印標頭
//   'A<秒數>\n'：停止串流，用檢查模式（分流＋匯流排）取 N 秒平均，印一行 ASCII（和電表比），再切回原本模式
//   二進位紀錄固定 12 位元組（little-endian）：
//     u8 0xA5、u8 type、u16 a、u32 t_us、i16 b、u16 c
//     type 1 樣本：a = 序號、b = 分流原始值（2.5 µV/LSB）、c = 匯流排原始值（1.25 mV/LSB；量測模式沒量，填 0xFFFF）
//     type 2 階段改變：a = 新的碼（0–7）
//     type 3 狀態（每秒）：a = 目前的碼、b = 漏掉的轉換（低 15 位元）、c = 丟掉的階段事件
//     type 4 卡住解除：a = 累計次數
//     type 5 狀態 2（每秒）：a = USB 送不出去而丟掉的紀錄數（低 16 位元）、b = 分流頂到滿刻度的筆數（低 15 位元）、c = 目前的 INA226 設定
//     type 6 狀態 3（每秒）：a = 濾掉的假 ALERT 中斷（低 16 位元）、b = CVRF = 0 而丟掉的舊樣本（低 15 位元）、c = INA226 被重置後重新設定的次數
#include <Arduino.h>
#include <Wire.h>
#include "esp_timer.h"
#include "soc/gpio_reg.h"

#define PIN_SDA 8
#define PIN_SCL 9
#define PIN_ALERT 10
#define PIN_PH0 4
#define PIN_PH1 5
#define PIN_PH2 6
// INA226 位址由 A0／A1 決定（0x40–0x4F）；模組沒拉出來時由板上接法決定，開機時自動掃描
static uint8_t ina_addr = 0x40;
#define I2C_HZ 400000
#define SERIAL_BAUD 921600   // 只在走 UART 橋時有意義
#define TXBUF 16384

#define INA_AVG 0     // 000 = 1 次
#define INA_VBUSCT 0  // 000 = 140 µs
#define INA_VSHCT 3   // 011 = 588 µs
static uint8_t ina_mode = 5;   // 101 = 只分流、連續；111 = 分流＋匯流排、連續
static inline uint16_t ina_cfg(uint8_t mode) {
  return 0x4000 | (INA_AVG << 9) | (INA_VBUSCT << 6) | (INA_VSHCT << 3) | (mode & 7);
}
static const uint16_t INA_MASK = 0x0400;  // CNVR
static const uint16_t CT_US[8] = {140, 204, 332, 588, 1100, 2116, 4156, 8244};
static const uint16_t AVG_N[8] = {1, 4, 16, 64, 128, 256, 512, 1024};

enum { REG_CFG = 0x00, REG_SHUNT = 0x01, REG_BUS = 0x02, REG_MASK = 0x06, REG_MFR = 0xFE, REG_DIE = 0xFF };

typedef struct __attribute__((packed)) {
  uint8_t sync, type;
  uint16_t a;
  uint32_t t;
  int16_t b;
  uint16_t c;
} rec_t;

// 中斷 → 主迴圈的佇列（單一生產者、單一消費者）
#define QN 256
static volatile uint32_t alert_t[QN];
static volatile uint32_t alert_head, alert_tail;
static volatile uint32_t edge_t[QN];
static volatile uint8_t edge_code[QN];
static volatile uint32_t edge_head, edge_tail, edge_dropped;
static volatile uint8_t last_code = 0xFF;

static bool streaming = false;
static uint16_t seq = 0;
static uint32_t missed = 0, stalls = 0, tx_dropped = 0, saturated = 0, last_alert_ms = 0, last_status_ms = 0;
// 2026-12-22 板上發現：ALERT 放開（讀 Mask）那一刻，約 4% 的週期會多進一次 FALLING 中斷，多讀一筆舊值。
// 兩道過濾：中斷裡腳位已經是高就丟掉（spurious）；讀 Mask 時 CVRF = 0 表示這次沒有新的轉換，樣本丟掉（stale）
static volatile uint32_t spurious = 0;
static uint32_t stale = 0;
// 2026-12-22 板上遇到：INA226 的電源被碰到一下就回到出廠設定（0x4127、ALERT 關掉），ESP32 一直等不到 ALERT。
// 卡住（10 ms 沒有 ALERT）時回讀設定，和預期不同就整個重新設定（reinit 計數，放在狀態 3 的 c）
static uint32_t reinit = 0;
static uint8_t outbuf[1200];   // 100 筆
static size_t outlen = 0;

static inline uint8_t read_code(void) {
  uint32_t in = REG_READ(GPIO_IN_REG);
  return (uint8_t)(((in >> PIN_PH0) & 1u) | (((in >> PIN_PH1) & 1u) << 1) | (((in >> PIN_PH2) & 1u) << 2));
}

void IRAM_ATTR on_alert() {
  if ((REG_READ(GPIO_IN_REG) >> PIN_ALERT) & 1u) { spurious = spurious + 1; return; }   // 真的轉換完成時 ALERT 會一直低到讀 Mask
  uint32_t h = alert_head;
  alert_t[h % QN] = (uint32_t)esp_timer_get_time();
  alert_head = h + 1;
}

void IRAM_ATTR on_phase() {
  uint32_t t = (uint32_t)esp_timer_get_time();
  uint8_t c = read_code();
  if (c == last_code) return;
  last_code = c;
  uint32_t h = edge_head;
  if (h - edge_tail >= QN) { edge_dropped++; return; }
  edge_t[h % QN] = t;
  edge_code[h % QN] = c;
  edge_head = h + 1;
}

static bool rd16(uint8_t reg, uint16_t *v) {
  Wire.beginTransmission(ina_addr);
  Wire.write(reg);
  if (Wire.endTransmission(false) != 0) return false;
  if (Wire.requestFrom((uint16_t)ina_addr, (uint8_t)2) != 2) return false;
  uint16_t hi = Wire.read(), lo = Wire.read();
  *v = (uint16_t)((hi << 8) | lo);
  return true;
}

static bool wr16(uint8_t reg, uint16_t v) {
  Wire.beginTransmission(ina_addr);
  Wire.write(reg);
  Wire.write((uint8_t)(v >> 8));
  Wire.write((uint8_t)(v & 0xFF));
  return Wire.endTransmission() == 0;
}

// 整批送；USB 緩衝區放不下就整批丟掉並計數（不送半筆，PC 端不會錯位）
static void flush_out(void) {
  if (!outlen) return;
  if ((size_t)Serial.availableForWrite() >= outlen) Serial.write(outbuf, outlen);
  else tx_dropped += outlen / sizeof(rec_t);
  outlen = 0;
}

static void emit(uint8_t type, uint16_t a, uint32_t t, int16_t b, uint16_t c) {
  if (!streaming) return;
  rec_t r = {0xA5, type, a, t, b, c};
  if (outlen + sizeof(r) > sizeof(outbuf)) flush_out();
  memcpy(outbuf + outlen, &r, sizeof(r));
  outlen += sizeof(r);
}

static void print_header(void) {
  uint16_t mfr = 0, die = 0, cfg = 0, mask = 0;
  rd16(REG_MFR, &mfr);
  rd16(REG_DIE, &die);
  rd16(REG_CFG, &cfg);
  rd16(REG_MASK, &mask);
  Serial.printf("#N6PWR v3 board=esp32s3-devkitm1 usb=%s ina_addr=0x%02X ina_cfg=0x%04X ina_mode=%u ina_mask=0x%04X mfr=0x%04X die=0x%04X i2c_hz=%d "
                "vshct_us=%u vbusct_us=%u avg=%u pins_sda=%d scl=%d alert=%d ph=%d,%d,%d code_now=%u\n",
#if ARDUINO_USB_CDC_ON_BOOT
                "native",
#else
                "uart",
#endif
                ina_addr, cfg, ina_mode, mask, mfr, die, I2C_HZ, CT_US[INA_VSHCT], CT_US[INA_VBUSCT], AVG_N[INA_AVG], PIN_SDA, PIN_SCL,
                PIN_ALERT, PIN_PH0, PIN_PH1, PIN_PH2, read_code());
}

static void ina_set_mode(uint8_t mode) {
  ina_mode = mode;
  wr16(REG_MASK, INA_MASK);
  wr16(REG_CFG, ina_cfg(mode));   // 寫設定暫存器會清掉 CVRF，重新開始轉換
  uint16_t m;
  rd16(REG_MASK, &m);
  alert_tail = alert_head;
}

// 掃 0x40–0x4F，找製造商 ID = 0x5449（"TI"）的那顆；找不到就留 0x40，標頭的 mfr 會是 0，PC 端會報錯
static void ina_find(void) {
  for (uint8_t a = 0x40; a <= 0x4F; a++) {
    ina_addr = a;
    uint16_t m = 0;
    if (rd16(REG_MFR, &m) && m == 0x5449) return;
  }
  ina_addr = 0x40;
}

static void ina_setup(void) {
  ina_find();
  wr16(REG_CFG, 0x8000);  // 重置
  delay(2);
  wr16(REG_MASK, INA_MASK);
  ina_set_mode(ina_mode);
}

// 和電表比（B4）：停止串流，用檢查模式（分流＋匯流排）取 sec 秒，輪詢 CVRF，印 ASCII
static void ascii_average(int sec) {
  streaming = false;
  flush_out();
  uint8_t prev = ina_mode;
  ina_set_mode(7);
  double ss = 0, ss2 = 0, bs = 0, bs2 = 0;
  int smin = 32767, smax = -32768, bmin = 65535, bmax = 0;
  long n = 0;
  uint32_t t0 = millis();
  while (millis() - t0 < (uint32_t)sec * 1000u) {
    uint16_t m, s, b;
    if (!rd16(REG_MASK, &m) || !(m & 0x0008)) continue;  // CVRF
    if (!rd16(REG_SHUNT, &s) || !rd16(REG_BUS, &b)) continue;
    int si = (int16_t)s;
    ss += si; ss2 += (double)si * si; bs += b; bs2 += (double)b * b;
    if (si < smin) smin = si;
    if (si > smax) smax = si;
    if (b < bmin) bmin = b;
    if (b > bmax) bmax = b;
    n++;
  }
  double sm = n ? ss / n : 0, bm = n ? bs / n : 0;
  double ssd = n > 1 ? sqrt((ss2 - n * sm * sm) / (n - 1)) : 0, bsd = n > 1 ? sqrt((bs2 - n * bm * bm) / (n - 1)) : 0;
  Serial.printf("#AVG sec=%d n=%ld shunt_uV_mean=%.2f shunt_uV_sd=%.2f shunt_uV_min=%.1f shunt_uV_max=%.1f "
                "bus_mV_mean=%.2f bus_mV_sd=%.2f bus_mV_min=%.2f bus_mV_max=%.2f\n",
                sec, n, 2.5 * sm, 2.5 * ssd, 2.5 * smin, 2.5 * smax, 1.25 * bm, 1.25 * bsd, 1.25 * bmin, 1.25 * bmax);
  ina_set_mode(prev);
}

static int read_int_line(int dflt) {   // 'A' 後面接的秒數，到換行為止（最多等 200 ms）
  int v = 0, got = 0;
  uint32_t t0 = millis();
  while (millis() - t0 < 200) {
    if (!Serial.available()) continue;
    int ch = Serial.read();
    if (ch >= '0' && ch <= '9') { v = v * 10 + (ch - '0'); got = 1; }
    else break;
  }
  return got ? v : dflt;
}

void setup() {
#if ARDUINO_USB_CDC_ON_BOOT
  Serial.begin();
  Serial.setTxBufferSize(TXBUF);
  Serial.setTxTimeoutMs(0);   // 不阻塞：放不下就整批丟掉並計數（flush_out）
#else
  Serial.setTxBufferSize(TXBUF);
  Serial.begin(SERIAL_BAUD);
#endif
  Wire.begin(PIN_SDA, PIN_SCL, I2C_HZ);
  pinMode(PIN_ALERT, INPUT_PULLUP);
  pinMode(PIN_PH0, INPUT);
  pinMode(PIN_PH1, INPUT);
  pinMode(PIN_PH2, INPUT);
  ina_setup();
  last_code = read_code();
  attachInterrupt(digitalPinToInterrupt(PIN_ALERT), on_alert, FALLING);
  attachInterrupt(digitalPinToInterrupt(PIN_PH0), on_phase, CHANGE);
  attachInterrupt(digitalPinToInterrupt(PIN_PH1), on_phase, CHANGE);
  attachInterrupt(digitalPinToInterrupt(PIN_PH2), on_phase, CHANGE);
  last_alert_ms = last_status_ms = millis();
}

void loop() {
  while (Serial.available()) {
    int ch = Serial.read();
    if (ch == 'H') { bool s = streaming; streaming = false; flush_out(); print_header(); streaming = s; }
    else if (ch == 'S') { seq = 0; alert_tail = alert_head; edge_tail = edge_head; streaming = true;
                          emit(2, read_code(), (uint32_t)esp_timer_get_time(), 0, 0); }   // 開頭先記一次目前的碼
    else if (ch == 'X') { streaming = false; flush_out(); }
    else if (ch == 'Z') { missed = stalls = tx_dropped = saturated = stale = reinit = 0; spurious = 0; edge_dropped = 0; }
    else if (ch == 'M') { int m = read_int_line(5); if (m == 5 || m == 7) { bool s = streaming; streaming = false; flush_out();
                          ina_set_mode((uint8_t)m); print_header(); streaming = s; } }
    else if (ch == 'A') { ascii_average(read_int_line(10)); }
  }

  uint32_t h = alert_head;
  if (h != alert_tail) {
    if (h - alert_tail > 1) { missed += h - alert_tail - 1; alert_tail = h - 1; }   // 來不及讀的轉換已被覆蓋
    uint32_t t = alert_t[alert_tail % QN];
    alert_tail++;
    uint16_t s = 0, b = 0xFFFF, m = 0;
    bool ok = rd16(REG_SHUNT, &s);
    if (ok && ina_mode == 7) ok = rd16(REG_BUS, &b);
    bool mok = rd16(REG_MASK, &m);   // 放開 ALERT
    if (ok && mok && !(m & 0x0008)) { stale++; ok = false; }   // CVRF = 0：沒有新的轉換
    if (ok) {
      if (s == 0x7FFF || s == 0x8000) saturated++;
      emit(1, seq, t, (int16_t)s, b);
      seq++;
    }
    last_alert_ms = millis();
  } else if (millis() - last_alert_ms > 10) {
    uint16_t m, cf = 0;
    rd16(REG_MASK, &m);
    if (rd16(REG_CFG, &cf) && (cf != ina_cfg(ina_mode) || !(m & INA_MASK))) {
      ina_setup();
      reinit++;
    }
    stalls++;
    last_alert_ms = millis();
    emit(4, (uint16_t)stalls, (uint32_t)esp_timer_get_time(), 0, 0);
  }

  while (edge_tail != edge_head) {
    uint32_t i = edge_tail % QN;
    emit(2, edge_code[i], edge_t[i], 0, 0);
    edge_tail++;
  }

  uint32_t now = millis();
  if (now - last_status_ms >= 1000) {
    last_status_ms = now;
    uint32_t ts = (uint32_t)esp_timer_get_time();
    emit(3, read_code(), ts, (int16_t)(missed & 0x7FFF), (uint16_t)edge_dropped);
    emit(5, (uint16_t)tx_dropped, ts, (int16_t)(saturated & 0x7FFF), ina_cfg(ina_mode));
    emit(6, (uint16_t)(spurious & 0xFFFF), ts, (int16_t)(stale & 0x7FFF), (uint16_t)(reinit & 0xFFFF));
    flush_out();
  }
  if (outlen >= 600) flush_out();
}
