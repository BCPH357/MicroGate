/* E1：偵測器分段時間（計畫書第 3 節）。flash 上目前資料集的 3 段片段，逐幀：
 *   搬影格（另記）→ 階段 a（快取同步）→ 階段 b（NPU 推論）→ 階段 c（後處理）
 * 每幀一筆紀錄（含解碼後的框，給 PC 端核對解碼）；前 RAW_PER_CLIP 幀另外存 int8 原始輸出。
 * args[0] = 片段位元遮罩（0 = 全部）；args[1] = 每段最多幾幀（0 = 全部）；args[2] = 1 時做 CPU letterbox 參考量測。 */
#include <string.h>
#include "bench.h"

#define RAW_PER_CLIP 6

typedef struct {
    uint16_t clip, frame;
    uint32_t t_load, t_a, t_b, t_c;
    int32_t n_cand, rc;
    dets_t d;                    /* 4 + 10×16 + 10×4 = 204 B */
} e1_rec_t;

typedef struct {
    uint32_t src_w, src_h, dst_w, dst_h, reps;
    uint32_t cyc_min, cyc_max;
    uint64_t cyc_sum;
} lb_rec_t;

/* CPU letterbox 參考：RGB888 雙線性縮放（定點 11 bit，和 OpenCV INTER_LINEAR 8U 同一類算法）＋置中補邊 114。
 * 只當「沒有 DCMIPP 時 CPU 要付的成本」參考，不用在其他實驗。 */
static void lb_resize_rgb(const uint8_t *src, int sw, int sh, uint8_t *dst, int dw, int dh, int left, int top)
{
    static int16_t xo[640];
    static int16_t xw[640];
    const int S = 11, ONE = 1 << S;
    for (int x = 0; x < dw; x++) {
        float fx = ((float)x + 0.5f) * ((float)sw / (float)dw) - 0.5f;
        int ix = (int)fx;
        if (fx < 0) { fx = 0; ix = 0; }
        if (ix >= sw - 1) { ix = sw - 2; fx = (float)(sw - 1); }
        xo[x] = (int16_t)ix;
        xw[x] = (int16_t)((fx - (float)ix) * ONE + 0.5f);
    }
    for (int y = 0; y < dh; y++) {
        float fy = ((float)y + 0.5f) * ((float)sh / (float)dh) - 0.5f;
        int iy = (int)fy;
        if (fy < 0) { fy = 0; iy = 0; }
        if (iy >= sh - 1) { iy = sh - 2; fy = (float)(sh - 1); }
        int wy = (int)((fy - (float)iy) * ONE + 0.5f);
        const uint8_t *r0 = src + (size_t)iy * sw * 3, *r1 = r0 + (size_t)sw * 3;
        uint8_t *o = dst + ((size_t)(top + y) * 320 + left) * 3;
        for (int x = 0; x < dw; x++) {
            int a = xw[x], ix3 = xo[x] * 3;
            for (int ch = 0; ch < 3; ch++) {
                int t0 = r0[ix3 + ch] * (ONE - a) + r0[ix3 + 3 + ch] * a;
                int t1 = r1[ix3 + ch] * (ONE - a) + r1[ix3 + 3 + ch] * a;
                o[x * 3 + ch] = (uint8_t)((t0 * (ONE - wy) + t1 * wy + (1 << (2 * S - 1))) >> (2 * S));
            }
        }
    }
}

static void lb_bench(lb_rec_t *r, int sw, int sh, int dw, int dh, int reps)
{
    uint8_t *src = PSRAM_BASE;
    for (int i = 0; i < sw * sh * 3; i++)
        src[i] = (uint8_t)(i * 2654435761u >> 24);
    SCB_CleanDCache();
    int top = (320 - dh) / 2, left = (320 - dw) / 2;
    r->src_w = sw; r->src_h = sh; r->dst_w = dw; r->dst_h = dh; r->reps = reps;
    r->cyc_min = 0xFFFFFFFFu; r->cyc_max = 0; r->cyc_sum = 0;
    for (int k = 0; k < reps; k++) {
        dcache_cold();
        uint32_t t0 = cyc();
        memset(FRAMEBUF, 114, (size_t)top * 320 * 3);
        memset(FRAMEBUF + (size_t)(top + dh) * 320 * 3, 114, (size_t)(320 - top - dh) * 320 * 3);
        if (dw < 320)
            for (int y = 0; y < dh; y++) {
                memset(FRAMEBUF + (size_t)(top + y) * 960, 114, (size_t)left * 3);
                memset(FRAMEBUF + ((size_t)(top + y) * 320 + left + dw) * 3, 114, (size_t)(320 - left - dw) * 3);
            }
        lb_resize_rgb(src, sw, sh, FRAMEBUF, dw, dh, left, top);
        SCB_CleanDCache_by_Addr(FRAMEBUF, FRAME_BYTES);
        uint32_t dt = cyc() - t0;
        if (dt < r->cyc_min) r->cyc_min = dt;
        if (dt > r->cyc_max) r->cyc_max = dt;
        r->cyc_sum += dt;
    }
}

void run_e1(const bench_cmd_t *cmd, bench_res_t *res, uint8_t *out)
{
    int nclip = clips_count();
    if (nclip <= 0) { res->status = 0xE100; return; }
    uint32_t mask = cmd->args[0] ? (uint32_t)cmd->args[0] : 0xFFFFFFFFu;
    int maxf = cmd->args[1];
    e1_rec_t *rec = (e1_rec_t *)out;
    int nr = 0;
    /* 先算記錄區大小，原始輸出接在後面 */
    int total = 0;
    for (int c = 0; c < nclip; c++) {
        clip_t cl; clip_get(c, &cl);
        if (mask & (1u << c)) total += (maxf && maxf < (int)cl.n_frames) ? maxf : (int)cl.n_frames;
    }
    int8_t *raw = (int8_t *)(out + (size_t)total * sizeof(e1_rec_t));
    int nraw = 0;
    for (int c = 0; c < nclip; c++) {
        if (!(mask & (1u << c))) continue;
        clip_t cl; clip_get(c, &cl);
        frame_prepare_pad();
        int nf = (maxf && maxf < (int)cl.n_frames) ? maxf : (int)cl.n_frames;
        for (int k = 0; k < nf; k++) {
            e1_rec_t *r = &rec[nr++];
            memset(r, 0, sizeof(*r));
            r->clip = (uint16_t)c; r->frame = (uint16_t)k;
            uint32_t t0 = cyc();
            frame_load(&cl, k);
            uint32_t t1 = cyc();
            npu_stage_a();
            uint32_t t2 = cyc();
            r->rc = npu_stage_b();
            uint32_t t3 = cyc();
            npu_stage_c(&r->d);
            uint32_t t4 = cyc();
            r->t_load = t1 - t0; r->t_a = t2 - t1; r->t_b = t3 - t2; r->t_c = t4 - t3;
            r->n_cand = post_decode(npu_output(), &r->d);   /* 再解一次只為了記候選數（結果相同） */
            if (k < RAW_PER_CLIP) {
                memcpy(raw + (size_t)nraw * 10500, npu_output(), 10500);
                nraw++;
            }
            now64();
        }
    }
    uint8_t *p = (uint8_t *)(((uintptr_t)(raw + (size_t)nraw * 10500) + 7u) & ~(uintptr_t)7u);
    int nlb = 0;
    if (cmd->args[2]) {
        lb_rec_t *lb = (lb_rec_t *)p;
        lb_bench(&lb[0], 352, 288, 320, 262, 20);
        lb_bench(&lb[1], 1280, 720, 320, 180, 20);
        lb_bench(&lb[2], 640, 480, 320, 240, 20);
        nlb = 3;
        p += 3 * sizeof(lb_rec_t);
    }
    res->n_rec = nr;
    res->rec_bytes = sizeof(e1_rec_t);
    res->info[0] = nraw;
    res->info[1] = nlb;
    res->info[2] = sizeof(lb_rec_t);
    res->info[3] = sizeof(dets_t);
    res->bytes = (uint32_t)(p - out);
    res->status = 1;
}
