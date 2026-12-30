/* MP2（STM32MP257F-DK，Cortex-A35，Linux）量測用的韌體替代定義：和 n6/host/pcbench/pc_shim.h 同一個做法。
 * 先定義 BENCH_H，讓 n6/fw/app/bench.h（含 STM32 HAL）整個被略過；orbroi.c 需要的 cyc()、CENSUS_SCRATCH、NPURAM3、NPURAM6
 * 換成 Linux 上的計數器與靜態緩衝區。編譯時用 -include 放在最前面（見 build_on_board.sh）。 */
#ifndef MP2_SHIM_H
#define MP2_SHIM_H
#define BENCH_H

#include <stdint.h>
#include "gate_img.h"

extern uint32_t pc_census_scratch[];      /* N6：0x341E0000 起 128 KB */
extern uint8_t pc_npuram3[];              /* N6：npuRAM3 448 KB（ROI 金字塔） */
extern uint8_t pc_npuram6[];

#define CENSUS_SCRATCH (pc_census_scratch)
#define NPURAM3 (pc_npuram3)
#define NPURAM6 (pc_npuram6)
#define NPURAM3_SZ (448u * 1024u)
#define NPURAM6_SZ (448u * 1024u)

/* orbroi.c 只用 cyc() 記分項計數（不影響計算）；A35 上換成架構計時器 cntvct_el0 的低 32 位元 */
static inline uint32_t cyc(void)
{
    uint64_t v;
    __asm__ volatile("mrs %0, cntvct_el0" : "=r"(v));
    return (uint32_t)v;
}

#endif
