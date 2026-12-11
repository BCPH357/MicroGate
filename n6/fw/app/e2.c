/* E2：閘門單項測試（計畫書第 4 節）。一段片段逐幀；每個量測前 D-cache 整個 clean+invalidate（冷快取；I-cache 保持），
 * 記錄 DWT 週期數與 PMU 的 L1 D-cache refill 次數（× 32 B = 實際從記憶體讀進快取的量）。
 *   args[0] 片段；args[1] 最多幾幀；args[2] census band；args[3] census d；args[4] min_dist×1000；
 *   args[5] 16×16 差分 pix；args[6] Statues pix；args[7] 每幾幀重設 orb_ncc 關鍵幀
 *   payload：kalman 參數 10 個 double（80 B）；每幀臉數 u8[T]；每幀框 float[T][4][4]（PC 每幀偵測，正規化 xyxy）
 * 項目：census 取點（關鍵幀）／比對（K = 8, 12, 20, 32），16×16 差分，Statues，kalman，orb_ncc 的單位核心
 *（亮度、pyrDown、Scharr、FAST、Harris、IC 方向、雙線性縮小、NCC）與 ROI 追蹤幀（orbroi.c）。 */
#include <string.h>
#include "bench.h"
#include "census.h"
#include "diff16.h"
#include "statues.h"
#include "kalman.h"
#include "lk.h"
#include "orb_kernels.h"
#include "orbroi.h"

#define NK 4
static const int KS[NK] = {8, 12, 20, 32};

typedef struct {
    uint16_t frame, nface;
    uint32_t sel_cyc[NK], sel_ref[NK], sel_pts[NK];
    uint32_t ver_cyc[NK], ver_ref[NK], ver_fail[NK];
    uint32_t d16_cyc, d16_ref, d16_cnt;
    uint32_t st_cyc, st_ref, st_area, st_y160_cyc;
    uint32_t kf_step_cyc, kf_upd_cyc, kf_r;
    uint32_t luma_cyc, luma_ref, pyr_cyc, pyr_ref, sch_cyc, sch_ref, fast_cyc, fast_ref, fast_n;
    uint32_t harris_cyc, angle_cyc, nkp, rs_cyc, rs_ref, ncc_cyc, ncc_px, dot_cyc;
    uint32_t trk_cyc, trk_luma, trk_pyr, trk_lk, trk_ncc, trk_iters, trk_pts, trk_pyrpx, trk_nccpx, key;
} e2_rec_t;

#define MEAS_BEGIN() do { dcache_cold(); pmu_reset(); _c0 = cyc(); } while (0)
#define MEAS_END(cv, rv) do { uint32_t _c1 = cyc(); (cv) = _c1 - _c0; (rv) = pmu_refill(); } while (0)

void run_e2(const bench_cmd_t *cmd, bench_res_t *res, uint8_t *out)
{
    static census_face_t face[NK][4], prevf[NK][4];
    static int nprev;
    static kf_t kf;
    static fast_kp_t kp[2048];
    static int umax[20];
    static float patch[24 * 24], tmpl[24 * 24];
    clip_t cl;
    if (clip_get(cmd->args[0], &cl) != 0) { res->status = 0xE201; return; }
    int nf = (cmd->args[1] > 0 && cmd->args[1] < (int)cl.n_frames) ? cmd->args[1] : (int)cl.n_frames;
    int band = cmd->args[2], d = cmd->args[3];
    float min_dist = (float)cmd->args[4] / 1000.f;
    int pix16 = cmd->args[5], pixst = cmd->args[6], rekey = cmd->args[7] > 0 ? cmd->args[7] : 30;
    const uint8_t *pl = BENCH_IN + sizeof(bench_cmd_t);
    double kp_[10];
    memcpy(kp_, pl, sizeof(kp_));
    const uint8_t *nbox = pl + 80;
    const float *boxes = (const float *)(pl + 80 + ((cl.n_frames + 3u) & ~3u));

    /* 緩衝：orb ROI 追蹤的兩個金字塔在 NPURAM3／NPURAM6 前 328 KB（orbroi.c）；這裡的暫存放在結果區後段（結果 < 128 KB）
     * 和 NPURAM3 後段，彼此不重疊。 */
    uint8_t *scr = BENCH_OUT + 0x20000u;
    uint8_t *y160a = scr, *y160b = scr + STATUES_N, *smask = scr + 2 * STATUES_N;
    uint16_t *sstack = (uint16_t *)(scr + 3 * STATUES_N);
    uint8_t *yfull = scr + 5 * STATUES_N;
    uint8_t *ydown = yfull + 320 * 320;
    int16_t *deriv = (int16_t *)(NPURAM3 + 336u * 1024u);
    static uint8_t s16cur[256], s16ref[256];
    uint8_t *st_prev = y160a, *st_cur = y160b;

    e2_rec_t *rec = (e2_rec_t *)out;
    static orb_capture_t caps[12];
    int ncap = 0;
    kf_init(&kf, kp_[0], kp_[1], kp_[2], kp_[3], kp_[4], kp_[5], kp_[6], kp_[7], (int)kp_[8], (int)kp_[9]);
    orb_umax(18, umax);
    frame_prepare_pad();
    nprev = 0;
    uint32_t _c0;
    for (int k = 0; k < nf; k++) {
        e2_rec_t *r = &rec[k];
        memset(r, 0, sizeof(*r));
        r->frame = (uint16_t)k;
        int n = nbox[k] > 4 ? 4 : nbox[k];
        r->nface = (uint16_t)n;
        gate_box_t bx[4];
        for (int i = 0; i < n; i++) {
            const float *b = boxes + ((size_t)k * 4 + i) * 4;
            bx[i].x1 = b[0]; bx[i].y1 = b[1]; bx[i].x2 = b[2]; bx[i].y2 = b[3];
        }
        frame_load(&cl, k);
        const uint8_t *img = FRAMEBUF;

        /* census：比對（上一幀的模板）→ 取點（這一幀的框） */
        for (int j = 0; j < NK; j++) {
            if (nprev) {
                uint32_t fails = 0;
                MEAS_BEGIN();
                for (int i = 0; i < nprev; i++)
                    fails += (uint32_t)census_fails(img, &prevf[j][i], prevf[j][i].n, d, 0);
                MEAS_END(r->ver_cyc[j], r->ver_ref[j]);
                r->ver_fail[j] = fails;
            }
            uint32_t pts = 0;
            MEAS_BEGIN();
            for (int i = 0; i < n; i++) {
                int m = census_select(img, &bx[i], KS[j], band, min_dist, CENSUS_SCRATCH, &face[j][i]);
                if (m < 0) { res->err++; face[j][i].n = 0; } else pts += (uint32_t)m;
            }
            MEAS_END(r->sel_cyc[j], r->sel_ref[j]);
            r->sel_pts[j] = pts;
        }
        memcpy(prevf, face, sizeof(face));
        nprev = n;

        /* 16×16 差分（和上一幀比；第 0 幀和自己比） */
        MEAS_BEGIN();
        diff16_small(img, s16cur);
        int cnt = diff16_count(s16cur, k ? s16ref : s16cur, NULL, pix16);
        MEAS_END(r->d16_cyc, r->d16_ref);
        r->d16_cnt = (uint32_t)cnt;
        memcpy(s16ref, s16cur, 256);

        /* Statues：降採樣＋前後幀差＋最大 4 連通區域（不提早結束，上限） */
        MEAS_BEGIN();
        statues_y160(img, st_cur);
        uint32_t cy = cyc();
        int area = statues_maxarea(k ? st_prev : st_cur, st_cur, pixst, 0, smask, sstack);
        MEAS_END(r->st_cyc, r->st_ref);
        r->st_y160_cyc = cy - _c0;
        r->st_area = (uint32_t)area;
        uint8_t *tt = st_prev; st_prev = st_cur; st_cur = tt;

        /* kalman：每幀預測＋用這一幀的框更新（不讀影像） */
        MEAS_BEGIN();
        r->kf_r = (uint32_t)kf_step(&kf);
        uint32_t ck = cyc();
        kf_update(&kf, bx, n);
        { uint32_t _c1 = cyc(); r->kf_step_cyc = ck - _c0; r->kf_upd_cyc = _c1 - ck; }

        /* orb_ncc 單位核心 */
        MEAS_BEGIN();
        for (int y = 0; y < 320; y++)
            for (int x = 0; x < 320; x++)
                yfull[y * 320 + x] = (uint8_t)gate_luma(img, y, x);
        MEAS_END(r->luma_cyc, r->luma_ref);
        MEAS_BEGIN();
        lk_pyrdown(yfull, 320, 320, 320, ydown, 160, 160, 160);
        MEAS_END(r->pyr_cyc, r->pyr_ref);
        MEAS_BEGIN();
        lk_scharr(ydown, 160, 160, 160, deriv, 160);
        MEAS_END(r->sch_cyc, r->sch_ref);
        static int16_t fscr[3 * 320];
        MEAS_BEGIN();
        int nk = fast9_detect(yfull, 320, 320, 320, 0, 0, 320, 320, 10, kp, 2048, fscr);
        MEAS_END(r->fast_cyc, r->fast_ref);
        r->fast_n = (uint32_t)nk;
        int nh = 0;
        volatile float sink = 0;
        MEAS_BEGIN();
        for (int i = 0; i < nk && nh < 40; i++)
            if (kp[i].x >= 19 && kp[i].y >= 19 && kp[i].x < 301 && kp[i].y < 301) {
                sink += orb_harris(yfull, 320, kp[i].x, kp[i].y, 7, 0.04f);
                nh++;
            }
        { uint32_t _c1 = cyc(); r->harris_cyc = _c1 - _c0; }
        MEAS_BEGIN();
        for (int i = 0, m = 0; i < nk && m < nh; i++)
            if (kp[i].x >= 19 && kp[i].y >= 19 && kp[i].x < 301 && kp[i].y < 301) {
                sink += orb_ic_angle(yfull, 320, kp[i].x, kp[i].y, 18, umax);
                m++;
            }
        { uint32_t _c1 = cyc(); r->angle_cyc = _c1 - _c0; }
        r->nkp = (uint32_t)nh;
        MEAS_BEGIN();
        resize_bilinear(yfull, 320, 320, 320, ydown, 267, 267, 267);
        MEAS_END(r->rs_cyc, r->rs_ref);
        if (n > 0) {
            int x1 = (int)(bx[0].x1 * 320.f + 0.5f), y1 = (int)(bx[0].y1 * 320.f + 0.5f);
            int x2 = (int)(bx[0].x2 * 320.f + 0.5f), y2 = (int)(bx[0].y2 * 320.f + 0.5f);
            uint32_t dummy;
            MEAS_BEGIN();
            int ok = ncc_patch(yfull, 320, x1, y1, x2, y2, 24, patch);
            MEAS_END(r->ncc_cyc, dummy);
            (void)dummy;
            r->ncc_px = ok ? (uint32_t)((x2 - x1) * (y2 - y1)) : 0;
            if (k == 0) memcpy(tmpl, patch, sizeof(patch));
            MEAS_BEGIN();
            sink += ncc_dot(patch, tmpl, 24 * 24);
            { uint32_t _c1 = cyc(); r->dot_cyc = _c1 - _c0; }
        }
        (void)sink;

        /* orb_ncc ROI 追蹤（PC 框當關鍵幀，每 rekey 幀重設） */
        orb_work_t w;
        if (k % rekey == 0) {
            g_orb_cap = NULL;
            orbroi_keyframe(img, bx, n, &w);
            r->key = 1;
        } else {
            g_orb_cap = (ncap < 12 && (k % rekey) == 1) ? &caps[ncap] : NULL;
            MEAS_BEGIN();
            orbroi_track(img, &w);
            { uint32_t _c1 = cyc(); r->trk_cyc = _c1 - _c0; }
            if (g_orb_cap) { caps[ncap].n = caps[ncap].n; ncap++; }
            r->trk_luma = w.cyc_luma; r->trk_pyr = w.cyc_pyr; r->trk_lk = w.cyc_lk; r->trk_ncc = w.cyc_ncc;
            r->trk_iters = w.lk_iters; r->trk_pts = w.lk_pts; r->trk_pyrpx = w.pyr_px; r->trk_nccpx = w.ncc_px;
        }
        now64();
    }
    g_orb_cap = NULL;
    uint8_t *p = out + (size_t)nf * sizeof(e2_rec_t);
    memcpy(p, caps, sizeof(orb_capture_t) * (size_t)ncap);
    p += sizeof(orb_capture_t) * (size_t)ncap;
    res->n_rec = nf;
    res->rec_bytes = sizeof(e2_rec_t);
    res->info[0] = ncap;
    res->info[1] = sizeof(orb_capture_t);
    res->info[2] = sizeof(census_face_t);
    res->info[3] = sizeof(kf_t);
    res->info[4] = (uint32_t)orbroi_mem_bytes();
    res->info[5] = (uint32_t)lk_pyr_bytes(320, 320, 3, 23, 1);
    res->info[6] = (uint32_t)lk_pyr_bytes(320, 320, 3, 23, 0);
    if ((size_t)(p - out) > 0x20000u - sizeof(bench_res_t)) res->status = 0xE2FF;
    res->bytes = (uint32_t)(p - out);
    if (res->status == 0) res->status = 1;
}
