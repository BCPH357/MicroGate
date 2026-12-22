#ifndef ORBROI_H
#define ORBROI_H
#include <stddef.h>
#include "gate_img.h"

#define ORB_MAXFACE 4

typedef struct {
    uint32_t luma_px, pyr_px, fast_px, resize_px, kps, lk_pts, lk_iters, ncc_px, ncc_n;
    uint32_t cyc_luma, cyc_pyr, cyc_lk, cyc_ncc;      /* 追蹤幀的分項週期數 */
} orb_work_t;

/* E2 用：記下第一張臉正向 LK 的輸入輸出（主機用 PC 版 DLL 重算比對） */
typedef struct {
    int32_t rx, ry, rw, rh, n;
    float p0[80], p1[80];
    uint8_t st[40], it[120];
} orb_capture_t;
extern orb_capture_t *g_orb_cap;

size_t orbroi_mem_bytes(void);
int orbroi_nface(void);                                  /* 目前關鍵幀的臉數（0 = 追蹤幀不做事） */
void orbroi_keyframe(const uint8_t *img, const gate_box_t *boxes, int n, orb_work_t *w);
float orbroi_track(const uint8_t *img, orb_work_t *w);   /* 回傳各臉 NCC 的最小值（-1 = 追蹤失敗） */

#endif
