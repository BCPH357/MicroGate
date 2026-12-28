/* PC 版量測用的韌體替代定義：先定義 BENCH_H，讓 n6/fw/app/bench.h（含 STM32 HAL）整個被略過；
 * orbroi.c 需要的 cyc()、CENSUS_SCRATCH、NPURAM3、NPURAM6 在這裡換成 PC 上的時間戳記與靜態緩衝區。
 * 編譯時用 -include 放在最前面（見 build.sh）。 */
#ifndef PC_SHIM_H
#define PC_SHIM_H
#define BENCH_H

#include <stdint.h>
#include <x86intrin.h>
#include "gate_img.h"

extern uint32_t pc_census_scratch[];      /* N6：0x341E0000 起 128 KB */
extern uint8_t pc_npuram3[];              /* N6：npuRAM3 448 KB（ROI 金字塔） */
extern uint8_t pc_npuram6[];

#define CENSUS_SCRATCH (pc_census_scratch)
#define NPURAM3 (pc_npuram3)
#define NPURAM6 (pc_npuram6)
#define NPURAM3_SZ (448u * 1024u)
#define NPURAM6_SZ (448u * 1024u)

/* orbroi.c 只用 cyc() 記分項週期數（不影響計算）；PC 上換成 TSC 的低 32 位元 */
static inline uint32_t cyc(void) { return (uint32_t)__rdtsc(); }

#endif
