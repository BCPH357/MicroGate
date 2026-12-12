/* 呼叫策略（E4 重播用的方法：每幀都跑 + 有閘門的 5 個）。每幀的決策和 gate_sim/esl/engine.py 逐幀相同：
 *   every        每幀呼叫
 *   fixed        fixed_skip(N)：距上次呼叫滿 N 幀
 *   fixed_E      fixed_skip_E(N, Ne)：上次呼叫有臉用 N、沒臉用 Ne
 *   fdiff_T      frame_diff_T(g, pix, N)：滿 N 幀，或 16×16 差分（和上次呼叫那一幀比）比例 > g
 *   cdstar       C+D*(K, r, d, band, N, Ne, g, pix)：上次呼叫有臉 → 滿 N 幀或任一張臉 census 失效點 ≥ ceil(r·ke)；
 *                沒臉 → 滿 Ne 幀或 16×16 差分（和上次呼叫那一幀比）比例 > g
 *   census_A     census A(K, r, d, band, N, Ne)：有臉和 cdstar 相同；沒臉 → 只在滿 Ne 幀時呼叫（不跑差分、不存參考縮圖）
 * 用法（每幀）：r = policy_step(p, img)；r != 0 → 跑偵測器 → policy_keyframe(p, img, boxes, n)。
 * 原因碼同 PC：1 INIT、2 VERIFY（census）、3 TIMEOUT、4 EMPTY（fixed_E 沒臉逾時）、5 DIFF。
 */
#ifndef POLICY_H
#define POLICY_H

#include "census.h"
#include "diff16.h"

#define POL_MAXFACE 16

enum { POL_EVERY = 0, POL_FIXED, POL_FIXED_E, POL_FDIFF_T, POL_CDSTAR, POL_CENSUS_A };
enum { R_NONE = 0, R_INIT = 1, R_VERIFY = 2, R_TIMEOUT = 3, R_EMPTY = 4, R_DIFF = 5 };

typedef struct {
    int kind, N, Ne;
    int K, band, d;
    double r;
    float min_dist;
    int pix;
    double g;
} policy_cfg_t;

typedef struct {
    policy_cfg_t c;
    int t, t_next, k;                 /* t = 目前這一幀；k = 上一次呼叫的幀 */
    int nface;                        /* 上一次呼叫的偵測框數 */
    census_face_t face[POL_MAXFACE];
    int face_M[POL_MAXFACE];          /* ceil(r·ke)；ke = 挑到的點數 */
    uint8_t small_ref[DIFF16_G * DIFF16_G], small_cur[DIFF16_G * DIFF16_G];
    int small_cur_t;                  /* small_cur 是哪一幀算的（-1 = 沒有） */
    int thr_full;                     /* 全畫面 256 格的觸發格數 */
    uint32_t *scratch;                /* census 挑點暫存（CENSUS_MAX_BAND 個 uint32） */
    int err;                          /* 帶狀區域超過暫存上限的次數 */
    /* 工作量統計（E2／E4 用） */
    uint32_t n_census_pts, n_diff;
} policy_t;

void policy_init(policy_t *p, const policy_cfg_t *c, uint32_t *scratch);
int policy_step(policy_t *p, const uint8_t *img);
void policy_keyframe(policy_t *p, const uint8_t *img, const gate_box_t *boxes, int n);

#endif
