// P10 功率量測（計畫書 4.6.1）：ESP32-S3 讀 INA226，同時記錄 N6 的 GPIO 階段標記，二進位串流給 PC。
//
// INA226：連續模式量分流電壓＋匯流排電壓（原始暫存器值，功率在 PC 上算；不用 INA226 的功率暫存器）。
//   預設 AVG = 1、VSHCT = 588 µs、VBUSCT = 140 µs → 每 728 µs 一筆（約 1.37 kHz，計畫目標 ≥ 1 kHz）。
//   ALERT 設成「轉換完成」（CNVR）：每筆轉換完成時拉低，ESP32 在中斷裡記時間，主迴圈讀分流、匯流排，
//   再讀 Mask/Enable 放開 ALERT。超過 10 ms 沒有 ALERT 就主動讀 Mask/Enable 解除卡住（記在 stalls）。
// 階段標記：N6 的 PE9／PE10／PE13（D3／D5／D6）接到這裡的 3 支腳；任一支改變就在中斷裡記時間和 3 位元碼
//   （只在碼真的改變時記一筆）。每筆 INA226 樣本屬於哪個階段，在 PC 上用時間軸對回去（gate_sim/esl/power.py）。
// 時間：esp_timer（µs，32 位元，約 71 分鐘回繞，PC 端展開）。
//
// 接線（ESP32-S3-DevKitC-1 的預設；其他板子改下面的腳位）：
//   INA226 SDA → GPIO8、SCL → GPIO9、ALERT → GPIO10（INA226 模組的 ALERT 是開汲極，這裡開內部上拉）
//   N6 D3（PE9）→ GPIO4、D5（PE10）→ GPIO5、D6（PE13）→ GPIO6；N6 的 GND（CN12 pin 7）接 ESP32 GND（必須共地）
//
// 和 PC 的協定（序列埠；用原生 USB CDC 或 UART 橋都可以，UART 用 921600 baud）：
//   PC 送 'H'：印一行 ASCII 標頭（'#' 開頭，含 INA226 設定與 ID）
//   PC 送 'S'：開始串流二進位紀錄；'X'：停止；'Z'：計數歸零
//   PC 送 'A'：停止串流，取 1000 筆平均，印一行 ASCII（接線檢查 B4 用：和電表比）
//   二進位紀錄固定 12 位元組（little-endian）：
//     u8 0xA5、u8 type、u16 a、u32 t_us、i16 b、u16 c
//     type 1 樣本：a = 序號、b = 分流原始值（2.5 µV/LSB）、c = 匯流排原始值（1.25 mV/LSB）
//     type 2 階段改變：a = 新的碼（0–7）
//     type 3 狀態（每秒）：a = 目前的碼、b = 漏掉的轉換、c = 丟掉的階段事件
//     type 4 卡住解除：a = 累計次數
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
#define INA_ADDR 0x40
#define I2C_HZ 400000
#define SERIAL_BAUD 921600

#define INA_AVG 0     // 000 = 1 次
#define INA_VBUSCT 0  // 000 = 140 µs
#define INA_VSHCT 3   // 011 = 588 µs
#define INA_MODE 7    // 分流＋匯流排，連續
static const uint16_t INA_CFG = 0x4000 | (INA_AVG << 9) | (INA_VBUSCT << 6) | (INA_VSHCT << 3) | INA_MODE;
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
static uint32_t missed = 0, stalls = 0, last_alert_ms = 0, last_status_ms = 0;
static uint8_t outbuf[1024];
static size_t outlen = 0;

static inline uint8_t read_code(void) {
  uint32_t in = REG_READ(GPIO_IN_REG);
  return (uint8_t)(((in >> PIN_PH0) & 1u) | (((in >> PIN_PH1) & 1u) << 1) | (((in >> PIN_PH2) & 1u) << 2));
}

void IRAM_ATTR on_alert() {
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
  Wire.beginTransmission(INA_ADDR);
  Wire.write(reg);
  if (Wire.endTransmission(false) != 0) return false;
  if (Wire.requestFrom((uint16_t)INA_ADDR, (uint8_t)2) != 2) return false;
  uint16_t hi = Wire.read(), lo = Wire.read();
  *v = (uint16_t)((hi << 8) | lo);
  return true;
}

static bool wr16(uint8_t reg, uint16_t v) {
  Wire.beginTransmission(INA_ADDR);
  Wire.write(reg);
  Wire.write((uint8_t)(v >> 8));
  Wire.write((uint8_t)(v & 0xFF));
  return Wire.endTransmission() == 0;
}

static void flush_out(void) {
  if (outlen) { Serial.write(outbuf, outlen); outlen = 0; }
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
  Serial.printf("#N6PWR v1 ina_cfg=0x%04X ina_mask=0x%04X mfr=0x%04X die=0x%04X i2c_hz=%d vshct_us=%u vbusct_us=%u avg=%u "
                "pins_sda=%d scl=%d alert=%d ph=%d,%d,%d code_now=%u\n",
                cfg, mask, mfr, die, I2C_HZ, CT_US[INA_VSHCT], CT_US[INA_VBUSCT], AVG_N[INA_AVG], PIN_SDA, PIN_SCL, PIN_ALERT,
                PIN_PH0, PIN_PH1, PIN_PH2, read_code());
}

static void ina_setup(void) {
  wr16(REG_CFG, 0x8000);  // 重置
  delay(2);
  wr16(REG_CFG, INA_CFG);
  wr16(REG_MASK, INA_MASK);
  uint16_t m;
  rd16(REG_MASK, &m);     // 放開可能已拉低的 ALERT
}

// 接線檢查（B4）：停止串流，取 n 筆平均（輪詢 CVRF），印 ASCII
static void ascii_average(int n) {
  streaming = false;
  flush_out();
  int64_t ssum = 0, bsum = 0;
  int got = 0;
  uint32_t t0 = millis();
  while (got < n && millis() - t0 < 5000) {
    uint16_t m, s, b;
    if (!rd16(REG_MASK, &m) || !(m & 0x0008)) continue;  // CVRF
    if (!rd16(REG_SHUNT, &s) || !rd16(REG_BUS, &b)) continue;
    ssum += (int16_t)s;
    bsum += b;
    got++;
  }
  Serial.printf("#AVG n=%d shunt_raw_mean=%.3f bus_raw_mean=%.3f shunt_uV=%.2f bus_mV=%.2f\n", got,
                got ? (double)ssum / got : 0.0, got ? (double)bsum / got : 0.0, got ? 2.5 * ssum / got : 0.0,
                got ? 1.25 * bsum / got : 0.0);
}

void setup() {
  Serial.begin(SERIAL_BAUD);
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
    else if (ch == 'Z') { missed = stalls = 0; edge_dropped = 0; }
    else if (ch == 'A') { ascii_average(1000); }
  }

  uint32_t h = alert_head;
  if (h != alert_tail) {
    if (h - alert_tail > 1) { missed += h - alert_tail - 1; alert_tail = h - 1; }   // 來不及讀的轉換已被覆蓋
    uint32_t t = alert_t[alert_tail % QN];
    alert_tail++;
    uint16_t s = 0, b = 0, m = 0;
    bool ok = rd16(REG_SHUNT, &s) && rd16(REG_BUS, &b);
    rd16(REG_MASK, &m);   // 放開 ALERT
    if (ok) emit(1, seq, t, (int16_t)s, b);
    seq++;
    last_alert_ms = millis();
  } else if (millis() - last_alert_ms > 10) {
    uint16_t m;
    rd16(REG_MASK, &m);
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
    emit(3, read_code(), (uint32_t)esp_timer_get_time(), (int16_t)(missed & 0x7FFF), (uint16_t)edge_dropped);
    flush_out();
  }
  if (outlen >= 512) flush_out();
}
