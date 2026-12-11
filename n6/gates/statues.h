/* Statues 式閘門（ISLPED'24）：亮度 2×2 平均降成 160×160，和前一幀相減，差 > pix 的像素做 4 連通標記，
 * 最大區域像素數 > area → 觸發。和 PC 快取（gate_sim/esl/cache.py statues_maxarea）逐位元相同。
 */
#ifndef STATUES_H
#define STATUES_H

#include "gate_img.h"

#define STATUES_S (GATE_W / 2)    /* 160 */
#define STATUES_N (STATUES_S * STATUES_S)

void statues_y160(const uint8_t *img, uint8_t out[STATUES_N]);

/* 最大 4 連通區域的像素數。stop_above > 0：一找到 > stop_above 的區域就回傳（決策用，結果 > stop_above 時不一定是最大值）。
 * mask：STATUES_N bytes 暫存；stack：STATUES_N 個 uint16 暫存。 */
int statues_maxarea(const uint8_t *prev, const uint8_t *cur, int pix, int stop_above, uint8_t *mask, uint16_t *stack);

#endif
