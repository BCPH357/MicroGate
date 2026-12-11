/* 16×16 粗略差分（frame_diff、D*、C+D* 沒臉時用）。和 PC 版（gate_sim/esl/cache.py block_mean、
 * gate_sim/methods/common.py DiffMemo）逐位元相同：
 *   small[i][j] = 20×20 區塊亮度和 s 的 (s + 200) / 400（整數）
 *   變化格 = |small_t − small_k| > pix；比例 = 變化格數 / 參與格數 > g → 觸發（k = 上一次呼叫的幀）
 * 比例門檻預先換成整數：觸發 ⇔ 變化格數 ≥ diff16_thr_count(n, g)（用和 Python 相同的 double 除法求出）。
 */
#ifndef DIFF16_H
#define DIFF16_H

#include "gate_img.h"

#define DIFF16_G 16
#define DIFF16_CELL (GATE_W / DIFF16_G)   /* 20 */

void diff16_small(const uint8_t *img, uint8_t out[DIFF16_G * DIFF16_G]);

/* mask = NULL：全部 256 格；否則只算 mask[i] != 0 的格子 */
int diff16_count(const uint8_t *cur, const uint8_t *ref, const uint8_t *mask, int pix);

/* 最小的 c 使 (double)c / n > g；沒有則回傳 n + 1 */
int diff16_thr_count(int n, double g);

/* 框外遮罩（O+D*、census B 用）：框往外擴 expand 倍之後的外面 = 1。回傳參與格數。 */
int diff16_outside_mask(const gate_box_t *boxes, int nbox, float expand, uint8_t mask[DIFF16_G * DIFF16_G]);

#endif
