/* PC 對照測試用的進入點（ctypes 呼叫）。同一份閘門原始碼編兩次：
 *   gates_y8.dll   -DGATE_Y8：輸入是快取的亮度 y320（逐位元對照 Python 的決策）
 *   gates_rgb.dll  板上同款：輸入是 letterbox RGB888（對照 RGB → 亮度與重播片段）
 */
#include <stdlib.h>
#include <string.h>

#include "../gates/census.h"
#include "../gates/diff16.h"
#include "../gates/kalman.h"
#include "../gates/lk.h"
#include "../gates/orb_kernels.h"
#include "../gates/policy.h"
#include "../gates/statues.h"
#include "../gates/vigil_gate.h"

#ifdef _WIN32
#define API __declspec(dllexport)
#else
#define API
#endif

#define FRAME_BYTES (GATE_W * GATE_H * GATE_BPP)

API int host_bpp(void) { return GATE_BPP; }

API void host_luma(const uint8_t *img, uint8_t *y)
{
    for (int r = 0; r < GATE_H; r++)
        for (int c = 0; c < GATE_W; c++)
            y[r * GATE_W + c] = (uint8_t)gate_luma(img, r, c);
}

API void host_small16(const uint8_t *frames, int T, uint8_t *out)
{
    for (int t = 0; t < T; t++)
        diff16_small(frames + (size_t)t * FRAME_BYTES, out + (size_t)t * 256);
}

/* 每幀 Statues 最大區域（第 0 幀 = 0），out [T × npix] */
API void host_statues(const uint8_t *frames, int T, const int *pix, int npix, int32_t *out)
{
    uint8_t *a = malloc(STATUES_N), *b = malloc(STATUES_N), *mask = malloc(STATUES_N);
    uint16_t *stack = malloc(sizeof(uint16_t) * STATUES_N);
    for (int t = 0; t < T; t++) {
        statues_y160(frames + (size_t)t * FRAME_BYTES, b);
        for (int i = 0; i < npix; i++)
            out[t * npix + i] = t == 0 ? 0 : statues_maxarea(a, b, pix[i], 0, mask, stack);
        uint8_t *tmp = a;
        a = b;
        b = tmp;
    }
    free(a);
    free(b);
    free(mask);
    free(stack);
}

API int host_census_select(const uint8_t *img, const float *box, int K, int band, float min_dist, int16_t *ys, int16_t *xs,
                           uint32_t *codes)
{
    static uint32_t scratch[CENSUS_MAX_BAND];
    census_face_t f;
    gate_box_t b = {box[0], box[1], box[2], box[3]};
    int n = census_select(img, &b, K, band, min_dist, scratch, &f);
    for (int i = 0; i < f.n; i++) {
        ys[i] = f.y[i];
        xs[i] = f.x[i];
        codes[i] = f.code[i];
    }
    return n;
}

API int host_band_count(const float *box, int band)
{
    gate_box_t b = {box[0], box[1], box[2], box[3]};
    return census_band_count(&b, band);
}

/* 跑一整段：frames [T × 影格]、boxes [T × M × 4]（正規化）、nbox [T]。輸出 called、reason [T]；回傳挑點暫存溢位次數。
 * 統計 stats[0] = census 比對點數、stats[1] = 16×16 差分次數。 */
API int host_run_policy(const policy_cfg_t *c, const uint8_t *frames, int T, const float *boxes, int M, const int32_t *nbox,
                        uint8_t *called, uint8_t *reason, uint32_t *stats)
{
    static uint32_t scratch[CENSUS_MAX_BAND];
    static policy_t p;
    gate_box_t bx[POL_MAXFACE];
    policy_init(&p, c, scratch);
    for (int t = 0; t < T; t++) {
        const uint8_t *img = frames + (size_t)t * FRAME_BYTES;
        int r = policy_step(&p, img);
        called[t] = r != 0;
        reason[t] = (uint8_t)r;
        if (r) {
            int n = nbox[t] < POL_MAXFACE ? nbox[t] : POL_MAXFACE;
            for (int i = 0; i < n; i++) {
                const float *b = boxes + ((size_t)t * M + i) * 4;
                bx[i].x1 = b[0];
                bx[i].y1 = b[1];
                bx[i].x2 = b[2];
                bx[i].y2 = b[3];
            }
            policy_keyframe(&p, img, bx, nbox[t]);
        }
    }
    if (stats) {
        stats[0] = p.n_census_pts;
        stats[1] = p.n_diff;
    }
    return p.err;
}

API void host_run_kalman(const double *prm, int T, const float *boxes, int M, const int32_t *nbox, uint8_t *called,
                         uint8_t *reason)
{
    static kf_t kf;
    gate_box_t bx[KF_MAXT];
    kf_init(&kf, prm[0], prm[1], prm[2], prm[3], prm[4], prm[5], prm[6], prm[7], (int)prm[8], (int)prm[9]);
    for (int t = 0; t < T; t++) {
        int r = kf_step(&kf);
        called[t] = r != 0;
        reason[t] = (uint8_t)r;
        if (r) {
            int n = nbox[t] < KF_MAXT ? nbox[t] : KF_MAXT;
            for (int i = 0; i < n; i++) {
                const float *b = boxes + ((size_t)t * M + i) * 4;
                bx[i].x1 = b[0];
                bx[i].y1 = b[1];
                bx[i].x2 = b[2];
                bx[i].y2 = b[3];
            }
            kf_update(&kf, bx, n);
        }
    }
}

/* LK：prev、next 都是 Y8（w×h，stride = w）。 */
API int host_lk(const uint8_t *prev, const uint8_t *next, int w, int h, int npts, const float *p0, float *p1, uint8_t *status,
                uint8_t *iters, int win, int nlev, int max_count, double eps)
{
    size_t a = lk_pyr_bytes(w, h, nlev, win, 1), b = lk_pyr_bytes(w, h, nlev, win, 0);
    void *ma = malloc(a), *mb = malloc(b);
    lk_pyr_t P, N;
    lk_pyr_init(&P, ma, w, h, nlev, win, 1);
    lk_pyr_init(&N, mb, w, h, nlev, win, 0);
    lk_pyr_build(&P, prev, w);
    lk_pyr_deriv(&P);
    lk_pyr_build(&N, next, w);
    int ok = lk_track(&P, &N, npts, p0, p1, status, max_count, eps, iters);
    free(ma);
    free(mb);
    return ok;
}

API void host_pyrdown(const uint8_t *src, int sw, int sh, uint8_t *dst, int dw, int dh)
{
    lk_pyrdown(src, sw, sh, sw, dst, dw, dh, dw);
}

API void host_scharr(const uint8_t *src, int w, int h, int16_t *dst) { lk_scharr(src, w, h, w, dst, w); }

API int host_fast(const uint8_t *img, int w, int h, int thr, int16_t *xy, int max)
{
    fast_kp_t *kp = malloc(sizeof(fast_kp_t) * (size_t)max);
    int16_t *scr = malloc(sizeof(int16_t) * 3 * (size_t)(w + 4));
    int n = fast9_detect(img, w, h, w, 0, 0, w, h, thr, kp, max, scr);
    for (int i = 0; i < n; i++) {
        xy[3 * i] = kp[i].x;
        xy[3 * i + 1] = kp[i].y;
        xy[3 * i + 2] = kp[i].score;
    }
    free(kp);
    free(scr);
    return n;
}

API int host_policy_cfg_size(void) { return (int)sizeof(policy_cfg_t); }

/* VIGIL 閘門的 CPU 部分（tests/test_vigil.py） */
API void host_vigil_down80(const uint8_t *img, uint8_t *out80) { vigil_down80(img, out80); }
API void host_vigil_pack(const uint8_t *cur80, const uint8_t *prev80, uint8_t *in) { vigil_pack(cur80, prev80, in); }
