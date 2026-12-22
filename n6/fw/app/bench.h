/* 量測韌體共用定義（P6–P9）。
 *
 * 記憶體配置（網路的 activation 只用 npuRAM4/5，見 cache/n6_build/gen_deploy/out/network_generate_report.txt；
 * 自訂 mpool 把 cpuRAM2 設成 0，所以 AXISRAM2 整塊給應用程式；npuRAM3/6 網路沒用到）：
 *   AXISRAM1 0x34000000  1 MB   程式碼、資料、堆疊（ST 的 linker script）
 *   AXISRAM2 0x34100000  300 KB 目前影格（320×320 RGB888，letterbox 補邊 114）＝偵測器的輸入緩衝（--no-inputs-allocation）
 *            0x34150000   64 KB 主機寫入的命令與參數（gdb restore）
 *            0x34160000  512 KB 結果（gdb dump）
 *            0x341E0000  128 KB census 挑點暫存
 *   npuRAM3  0x34200000  448 KB orb_ncc／LK 的 ROI 金字塔、亮度影像
 *   npuRAM6  0x34350000  448 KB Statues 的 160×160 緩衝、其他暫存
 *   xSPI2 NOR 0x70100000        重播片段映像（P5 格式）；權重在 0x77D00000
 *   PSRAM    0x90000000         CPU letterbox 參考量測的原生解析度來源影像
 */
#ifndef BENCH_H
#define BENCH_H

#include <stdint.h>
#include "stm32n6xx_hal.h"
#include "gate_img.h"

#define FRAMEBUF        ((uint8_t *)0x34100000u)
#define FRAME_BYTES     (320u * 320u * 3u)
#define BENCH_IN        ((uint8_t *)0x34150000u)
#define BENCH_IN_SZ     0x10000u
#define BENCH_OUT       ((uint8_t *)0x34160000u)
#define BENCH_OUT_SZ    0x80000u
#define CENSUS_SCRATCH  ((uint32_t *)0x341E0000u)
#define NPURAM3         ((uint8_t *)0x34200000u)
#define NPURAM3_SZ      (448u * 1024u)
#define NPURAM6         ((uint8_t *)0x34350000u)
#define NPURAM6_SZ      (448u * 1024u)
#define CLIPS_BASE      0x70100000u
#define PSRAM_BASE      ((uint8_t *)0x90000000u)

#define CMD_MAGIC 0x43364E42u   /* "BN6C" */
#define RES_MAGIC 0x52364E42u   /* "BN6R" */

enum { MODE_E1 = 1, MODE_E2 = 2, MODE_E4 = 4, MODE_PING = 9, MODE_PWRTEST = 10, MODE_PWRHOLD = 11, MODE_SCHED = 12, MODE_GATELOOP = 13 };

typedef struct {
    uint32_t magic, mode, n_args, payload_bytes;
    int32_t args[28];
} bench_cmd_t;                         /* 128 B；之後接 payload */

typedef struct {
    uint32_t magic, mode, status, bytes;   /* bytes = 標頭之後的資料長度 */
    uint32_t cpu_hz, n_rec, rec_bytes, err;
    uint32_t info[24];
} bench_res_t;                         /* 128 B；之後接紀錄 */

/* ---- 計時與效能計數器 ---- */
void prof_init(void);
static inline uint32_t cyc(void) { return DWT->CYCCNT; }
uint64_t now64(void);                    /* 64 位元週期數（每 < 5 s 至少呼叫一次） */
void pmu_reset(void);
uint32_t pmu_refill(void);               /* L1 D-cache refill 次數（32 位元，鏈接兩個 16 位元計數器） */
uint32_t pmu_access(void);               /* L1 D-cache access 次數 */
void dcache_cold(void);                  /* 整個 D-cache clean + invalidate（量測前的冷快取狀態） */
void wait_until(uint64_t t);             /* WFI（SysTick 1 kHz 喚醒）直到 now64() ≥ t */

/* ---- 片段 ---- */
typedef struct {
    char name[24];
    uint32_t fps_milli, n_frames;
    uint16_t act_w, act_h, left, top;
    uint32_t frame_bytes, data_offset;
} clip_t;
int clips_count(void);
int clip_get(int i, clip_t *c);
void frame_prepare_pad(void);            /* 影格緩衝填 114 */
void frame_load(const clip_t *c, int k); /* 影像區搬進緩衝區中間，然後 clean+invalidate（模擬 DMA 剛寫入） */

/* ---- 偵測器 ---- */
typedef struct {
    int n;
    gate_box_t box[10];
    float score[10];
} dets_t;
int npu_init(void);
void npu_stage_a(void);                  /* 推論前的快取同步（和 ST NPU_Validation 相同） */
int npu_stage_b(void);                   /* NPU 推論（含混合／純 CPU epoch） */
void npu_stage_c(dets_t *d);             /* 輸出反量化、解碼、NMS */
const int8_t *npu_output(void);
int post_decode(const int8_t *q, dets_t *d);

/* ---- 實驗 ---- */
void run_e1(const bench_cmd_t *cmd, bench_res_t *res, uint8_t *out);
void run_e2(const bench_cmd_t *cmd, bench_res_t *res, uint8_t *out);
void run_e4(const bench_cmd_t *cmd, bench_res_t *res, uint8_t *out);

#endif
