/* P10 功率實驗的前置（計畫書 4.6.0）：GPIO 階段標記、TIM2 硬體計時器（每幀喚醒）、HPDMA 搬影格。
 *
 * GPIO 階段標記：3 條線，都在 port E，一次寫 BSRR 同時改變（ARDUINO 接頭 CN11，UM3300 Table 16；
 * 這 3 支腳在板上沒有接其他功能）。
 *   bit0 = PE9（D3，CN11 pin 4）、bit1 = PE10（D5，CN11 pin 6）、bit2 = PE13（D6，CN11 pin 7）；GND 用 CN12 pin 7 或 CN8 pin 6/7。
 * 階段碼（ESP32-S3 每個樣本記錄當下的碼）：見 enum。計畫書 4.6.1 的例子是 2 條線 4 種碼，這裡用 3 條線，
 * 才能把 VIGIL 的 NPU 和偵測器分開（4.6.4），並留一個分段標記碼。
 *
 * TIM2：32 位元、預除到 10 MHz（0.1 µs），軟體延伸成 64 位元（每 < 429 s 至少呼叫一次 tnow()）。
 *   每幀時間槽用比較中斷喚醒 WFI，取代 SysTick 1 kHz 喚醒；量測迴圈期間 SysTick 暫停（pwr_begin／pwr_end）。
 *   不在除錯器下時 CPU 進 WFI 可能停 DWT，所以跨 WFI 的時間一律用 TIM2 量。
 *
 * HPDMA1 channel 12（2D）：外部 flash 的片段影格 → AXISRAM2 影格緩衝，一列一個 block（BNDT = act_w×3），
 *   重複 act_h 次，目的位址每列再跳 (320 − act_w)×3。搬運期間 CPU WFI，傳完中斷喚醒；搬完 clean+invalidate 影格區域，
 *   和 CPU 複製版（clips.c frame_load）的快取狀態相同。 */
#ifndef PWR_H
#define PWR_H

#include <stdint.h>
#include "bench.h"

enum {
    PH_IDLE = 0,      /* WFI 等下一個時間槽 */
    PH_DMA = 1,       /* DMA 搬影格（CPU WFI 等傳完） */
    PH_GATE = 2,      /* 閘門（含呼叫後的關鍵幀處理，例如 census 取點） */
    PH_DET = 3,       /* 偵測器：快取同步＋NPU＋反量化／解碼／NMS */
    PH_VIGIL_NPU = 4, /* VIGIL 閘門的 NPU 部分（fw_vigil 用） */
    PH_AUX = 5,       /* 其他 CPU 工作（紀錄、冷快取等） */
    PH_RSV = 6,       /* FSBL 開機時；fw_vigil 的 VIGIL 閘門長迴圈用來標縮圖 320→80（2026-12-24） */
    PH_SYNC = 7       /* 分段標記 */
};

#define PH_PORT GPIOE
extern uint32_t g_ph_bsrr[8];
static inline void phase(uint32_t code) { PH_PORT->BSRR = g_ph_bsrr[code & 7u]; }
void pwr_gpio_init(void);
uint32_t pwr_gpio_read(void);              /* 從 IDR 讀回 3 條線的碼（自我測試用） */

void tim_init(void);
uint32_t tim_hz(void);
uint64_t tnow(void);                       /* 64 位元 TIM2 計數（10 MHz） */
void tim_wait_until(uint64_t t);           /* 比較中斷喚醒的 WFI，直到 tnow() ≥ t */

int dma_init(void);                        /* 0 = 成功 */
int dma_frame_load(const clip_t *c, int k); /* 0 = 成功；搬完已 clean+invalidate 影格區域 */
uint32_t dma_errors(void);

void pwr_begin(void);                      /* 暫停 SysTick（量測迴圈期間只有 TIM2、DMA、NPU 中斷會喚醒 CPU） */
void pwr_end(void);

/* 分段標記（PC 端解碼：gate_sim/esl/power.py 的 decode_marks）：
 *   SYNC 10 ms → 8 個位元（高位先，位元 0 = 碼 4、位元 1 = 碼 5，各 2 ms）→ SYNC 10 ms → 回到 IDLE，之後是該段內容。
 *   相鄰位元相同時沒有邊緣，PC 用持續時間（2 ms 的倍數）解碼。時間由 TIM2 控制。id 255 = 整個流程結束。 */
#define MARK_SYNC_US 10000u
#define MARK_BIT_US 2000u
void pwr_mark(uint8_t id);
void periph_off(void);                     /* LCD 顯示、背光關掉（PQ3、PQ6 拉低）；所有模式開機時都呼叫 */

/* P10 A5：照 flash 0x700F0000 的排程依序跑（boot_img.h）；每段前 pwr_mark(id)，最後 pwr_mark(255)。
 * 每段的結果表頭存在 BENCH_IN + SCHED_LOG_OFF；跑完也複製到 out（除錯器模式可以讀回）。 */
void run_sched(const bench_cmd_t *cmd, bench_res_t *res, uint8_t *out);

void run_pwrtest(const bench_cmd_t *cmd, bench_res_t *res, uint8_t *out);

/* MODE_PWRHOLD（11）：持續負載，給量程檢查（B2）、和電表比（B4）、量標記線電壓用。除錯器連著也能跑（供電走 VIN，和除錯器無關）。
 *   args[0] kind：0 = 閒置（WFI，TIM2 每 10 ms 喚醒一次），整段固定階段碼 args[2]（7 = 三條線都高，量電壓用）；
 *                 1 = 偵測器連續跑（NPU 一直忙；輸入是片段第 0 幀，只搬一次）：最重的持續負載，量程檢查用；
 *                 2 = 每幀都跑（依片段幀率，每幀 DMA 搬影格＋偵測器）：量測模式裡最重的；
 *                 3 = E5 底線（2026-12-22）：依片段幀率每幀 DMA 搬影格，不處理（CPU 其餘時間 WFI）。
 *   args[1] 秒數（1–600）；args[3] 片段序號（kind 1、2、3）。
 *   info：kind、秒數、碼、偵測次數、幀數、時間槽最大／平均延遲（TIM2 tick）、實際時長（tick）、TIM2 頻率、DMA 錯誤、NPU 錯誤、幀率×1000 */
void run_pwrhold(const bench_cmd_t *cmd, bench_res_t *res, uint8_t *out);

/* MODE_GATELOOP（13）：閘門長迴圈（計畫書 4.6.4），說明見 gl.c。 */
void run_gateloop(const bench_cmd_t *cmd, bench_res_t *res, uint8_t *out);

#endif
