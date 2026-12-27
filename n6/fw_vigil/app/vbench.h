/* VIGIL 閘門量測（scripts/n6/vigil_bench.py 驅動）。記憶體：
 *   NPURAM3 0x34200000  NPU 輸入 80×80×6（37.5 KB，--no-inputs-allocation）
 *   npuRAM5             網路 activation（stedgeai 配置，0x342E0000 起 62.5 KB）
 *   NPURAM6 0x34350000  Statues 的 160×160 緩衝與暫存
 * 其他（影格緩衝、命令、結果）同 n6/fw/app/bench.h。 */
#ifndef VBENCH_H
#define VBENCH_H

#include "bench.h"

#define MODE_VIGIL 7
#define MODE_VGATELOOP 14     /* VIGIL 閘門長迴圈（P10，2026-12-24；說明見 vbench.c） */

int vigil_npu_init(void);
void run_vigil(const bench_cmd_t *cmd, bench_res_t *res, uint8_t *out);
void run_vgateloop(const bench_cmd_t *cmd, bench_res_t *res, uint8_t *out);

#endif
