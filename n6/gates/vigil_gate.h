/* VIGIL 閘門（Khan et al., IEEE IoT-J 2026）的 CPU 部分。卷積段＋全域平均池化跑 NPU（stedgeai 編譯的 int8 網路）。
 * 和 PC 版（gate_sim/esl/vigil.py）逐位元相同的部分：
 *   vigil_down80  320×320×3 影格每 4×4 整數平均 (和 + 8) >> 4 → 80×80×3（= block4）
 *   vigil_pack    NPU 輸入 80×80×6（channel-last）：目前幀 RGB、|目前 − 前一幀| RGB
 * vigil_head：z = w·feat + b，feat = (q − zp)·scale（NPU 輸出 int8 反量化）；決策 z + w_age·a ≥ L 在呼叫端做。 */
#ifndef VIGIL_GATE_H
#define VIGIL_GATE_H

#include <stdint.h>

#define VIGIL_G 80
#define VIGIL_IN_BYTES (VIGIL_G * VIGIL_G * 6)
#define VIGIL_SMALL_BYTES (VIGIL_G * VIGIL_G * 3)
#define VIGIL_FEAT 64

void vigil_down80(const uint8_t *img, uint8_t *out80);
void vigil_pack(const uint8_t *cur80, const uint8_t *prev80, uint8_t *in);
float vigil_head(const int8_t *q, float scale, int zp, const float *w, float b);

#endif
