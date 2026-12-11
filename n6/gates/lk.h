/* 金字塔 Lucas-Kanade（orb_ncc 的追蹤核心），照 OpenCV 4.x calcOpticalFlowPyrLK（lkpyramid.cpp）移植：
 *   金字塔  pyrDown（5×5 [1 4 6 4 1]² / 256，BORDER_REFLECT_101），每層外圍補 win px（REFLECT_101）
 *   梯度    calcSharrDeriv（3×3 Scharr，BORDER_REFLECT_101），外圍補 win px 的 0
 *   追蹤    視窗 win×win、雙線性內插權重 14 bit 定點、每層最多 max_count 次迭代，
 *           停止條件 |Δ|² ≤ eps²，或來回振盪（|Δ + Δ_prev| < 0.01）時退半步；minEig < 1e-4 或出界 → 失敗
 * 和 OpenCV 的差別：OpenCV 用 SIMD 時 A11/A12/A22、b1/b2 的 float 累加順序不同，所以座標可能差在 float 捨入範圍內；
 * 決策（status）與迭代次數用 P4 的對照測試檢查。只處理亮度 Y8（RGB → 亮度是另一個核心）。
 */
#ifndef LK_H
#define LK_H

#include <stddef.h>
#include <stdint.h>

#define LK_MAXLEV 4

typedef struct {
    int nlev, win;
    int w[LK_MAXLEV], h[LK_MAXLEV], stride[LK_MAXLEV];
    uint8_t *img[LK_MAXLEV];     /* 指向內部 (0,0)；外圍 win px */
    int16_t *deriv[LK_MAXLEV];   /* 指向內部 (0,0)，每像素 (dx, dy)；外圍 win px 為 0；沒配置 = NULL */
} lk_pyr_t;

size_t lk_pyr_bytes(int w, int h, int nlev, int win, int with_deriv);
void lk_pyr_init(lk_pyr_t *p, void *mem, int w, int h, int nlev, int win, int with_deriv);
void lk_pyr_build(lk_pyr_t *p, const uint8_t *y8, int ystride);
void lk_pyr_deriv(lk_pyr_t *p);

/* 單獨的核心（給成本量測用） */
void lk_pyrdown(const uint8_t *src, int sw, int sh, int sstride, uint8_t *dst, int dw, int dh, int dstride);
void lk_scharr(const uint8_t *src, int w, int h, int sstride, int16_t *dst, int dstride);

/* p0、p1：npts × (x, y)，第 0 層座標。iters：npts × nlev（第 l 層算了幾次位移），可為 NULL。
 * 回傳 status = 1 的點數。 */
int lk_track(const lk_pyr_t *prev, const lk_pyr_t *next, int npts, const float *p0, float *p1, uint8_t *status, int max_count,
             double eps, uint8_t *iters);

#endif
