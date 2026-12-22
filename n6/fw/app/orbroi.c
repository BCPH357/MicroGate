/* orb_ncc 在板上的 ROI 實作（E2 單項、E4 重播共用；計畫書 4.3、6.4）。PC 版：gate_sim/methods/orb_ncc.py。
 *   關鍵幀（呼叫偵測器之後）：ROI = 所有偵測框的外接框往外擴 24 px（上限 160×160，置中裁切）；ROI 轉亮度 → LK 金字塔
 *     （3 層、視窗 23，含 Scharr 梯度）；每張臉：ORB-lite 取點（3 層 1/1.2 縮放的 FAST-9 門檻 10 + Harris 排序取前 40 個
 *     + IC 方向）、NCC 模板（24×24）。不算 rBRIEF 描述子（PC 版只用關鍵點位置）。
 *   追蹤幀：ROI 轉亮度 → 金字塔＋梯度 → 每張臉 LK 正向（前一幀→這一幀）＋反向，來回誤差 < 2.5 px 的點留下，
 *     框依中位數位移與尺度更新 → NCC（框縮到 24×24、和模板內積）。
 * 和 PC 的差別（論文寫明）：只在 ROI 上建金字塔（PC/OpenCV 是整張）；ROI 在兩次呼叫之間固定；ORB 用 FAST＋Harris＋IC 方向的
 * 最小核心。呼叫時機照 PC 的序列，所以這裡的追蹤結果不影響決策，只代表追蹤幀的實際工作量。 */
#include <string.h>
#include "bench.h"
#include "lk.h"
#include "orb_kernels.h"
#include "orbroi.h"

#define ROI_MAX 160
#define WIN 23
#define NLEV 3
#define NFEAT 40
#define NCC_S 24
#define MARGIN 24

typedef struct {
    int n;
    float pts[NFEAT * 2];
    float box[4];                 /* ROI 座標（px） */
    float tmpl[NCC_S * NCC_S];
    int tmpl_ok;
} trk_t;

static struct {
    int rx, ry, rw, rh, nface;
    lk_pyr_t pa, pb;
    lk_pyr_t *prev, *cur;
    trk_t tr[ORB_MAXFACE];
} S;

orb_capture_t *g_orb_cap;
static uint8_t *Y8 = (uint8_t *)CENSUS_SCRATCH;                 /* 160×160 亮度 ROI */
static uint8_t *LV = (uint8_t *)CENSUS_SCRATCH + 32768;         /* ORB 縮放層 */
static int16_t *FSCR = (int16_t *)((uint8_t *)CENSUS_SCRATCH + 65536);

static void roi_luma(const uint8_t *img)
{
    for (int y = 0; y < S.rh; y++)
        for (int x = 0; x < S.rw; x++)
            Y8[y * S.rw + x] = (uint8_t)gate_luma(img, S.ry + y, S.rx + x);
}

static void build(lk_pyr_t *p, orb_work_t *w)
{
    lk_pyr_build(p, Y8, S.rw);
    lk_pyr_deriv(p);
    w->pyr_px += (uint32_t)(S.rw * S.rh);
}

static int clampi(int v, int lo, int hi) { return v < lo ? lo : (v > hi ? hi : v); }

/* ORB-lite：box（ROI 座標）內 3 層 FAST，Harris 排序取前 NFEAT 個，IC 方向 */
static int orb_lite(const float *box, float *pts, orb_work_t *w)
{
    static fast_kp_t kp[512];
    static float hs[512];
    static float px[512 * 2];
    static int umax[20];
    static int umax_ok;
    if (!umax_ok) { orb_umax(18, umax); umax_ok = 1; }
    int nk = 0;
    float scale = 1.0f;
    for (int lv = 0; lv < 3 && nk < 512; lv++) {
        const uint8_t *img = Y8;
        int iw = S.rw, ih = S.rh;
        if (lv > 0) {
            iw = (int)((float)S.rw / scale + 0.5f);
            ih = (int)((float)S.rh / scale + 0.5f);
            resize_bilinear(Y8, S.rw, S.rh, S.rw, LV, iw, ih, iw);
            w->resize_px += (uint32_t)(iw * ih);
            img = LV;
        }
        int x0 = clampi((int)(box[0] / scale), 0, iw), y0 = clampi((int)(box[1] / scale), 0, ih);
        int x1 = clampi((int)(box[2] / scale) + 1, 0, iw), y1 = clampi((int)(box[3] / scale) + 1, 0, ih);
        if (x1 - x0 > 8 && y1 - y0 > 8) {
            int m = fast9_detect(img, iw, ih, iw, x0, y0, x1, y1, 10, kp + nk, 512 - nk, FSCR);
            w->fast_px += (uint32_t)((x1 - x0) * (y1 - y0));
            for (int i = nk; i < nk + m; i++) {
                int kx = kp[i].x, ky = kp[i].y;
                hs[i] = (kx >= 4 && ky >= 4 && kx < iw - 4 && ky < ih - 4) ? orb_harris(img, iw, kx, ky, 7, 0.04f) : -1e30f;
                if (kx >= 19 && ky >= 19 && kx < iw - 19 && ky < ih - 19)
                    (void)orb_ic_angle(img, iw, kx, ky, 18, umax);
                px[2 * i] = (float)kx * scale;
                px[2 * i + 1] = (float)ky * scale;
            }
            w->kps += (uint32_t)m;
            nk += m;
        }
        scale *= 1.2f;
    }
    /* 取 Harris 分數最高的 NFEAT 個（部分選擇） */
    int n = nk < NFEAT ? nk : NFEAT;
    for (int i = 0; i < n; i++) {
        int b = i;
        for (int j = i + 1; j < nk; j++)
            if (hs[j] > hs[b]) b = j;
        float th = hs[i]; hs[i] = hs[b]; hs[b] = th;
        float tx = px[2 * i], ty = px[2 * i + 1];
        px[2 * i] = px[2 * b]; px[2 * i + 1] = px[2 * b + 1];
        px[2 * b] = tx; px[2 * b + 1] = ty;
        pts[2 * i] = px[2 * i];
        pts[2 * i + 1] = px[2 * i + 1];
    }
    return n;
}

static int ncc_box(const float *box, float *out, orb_work_t *w)
{
    int x1 = clampi((int)(box[0] + 0.5f), 0, S.rw), y1 = clampi((int)(box[1] + 0.5f), 0, S.rh);
    int x2 = clampi((int)(box[2] + 0.5f), 0, S.rw), y2 = clampi((int)(box[3] + 0.5f), 0, S.rh);
    w->ncc_px += (uint32_t)((x2 - x1) * (y2 - y1));
    return ncc_patch(Y8, S.rw, x1, y1, x2, y2, NCC_S, out);
}

size_t orbroi_mem_bytes(void) { return lk_pyr_bytes(ROI_MAX, ROI_MAX, NLEV, WIN, 1); }
int orbroi_nface(void) { return S.nface; }

void orbroi_keyframe(const uint8_t *img, const gate_box_t *boxes, int n, orb_work_t *w)
{
    memset(w, 0, sizeof(*w));
    if (n > ORB_MAXFACE) n = ORB_MAXFACE;
    S.nface = n;
    if (n == 0) return;
    float bx1 = 1e9f, by1 = 1e9f, bx2 = -1e9f, by2 = -1e9f;
    for (int i = 0; i < n; i++) {
        if (boxes[i].x1 * 320.f < bx1) bx1 = boxes[i].x1 * 320.f;
        if (boxes[i].y1 * 320.f < by1) by1 = boxes[i].y1 * 320.f;
        if (boxes[i].x2 * 320.f > bx2) bx2 = boxes[i].x2 * 320.f;
        if (boxes[i].y2 * 320.f > by2) by2 = boxes[i].y2 * 320.f;
    }
    int x0 = (int)bx1 - MARGIN, y0 = (int)by1 - MARGIN, x1 = (int)bx2 + MARGIN, y1 = (int)by2 + MARGIN;
    if (x1 - x0 > ROI_MAX) { int c = (x0 + x1) / 2; x0 = c - ROI_MAX / 2; x1 = x0 + ROI_MAX; }
    if (y1 - y0 > ROI_MAX) { int c = (y0 + y1) / 2; y0 = c - ROI_MAX / 2; y1 = y0 + ROI_MAX; }
    x0 = clampi(x0, 0, 320); y0 = clampi(y0, 0, 320); x1 = clampi(x1, 0, 320); y1 = clampi(y1, 0, 320);
    S.rx = x0; S.ry = y0; S.rw = x1 - x0; S.rh = y1 - y0;
    if (S.rw < 32 || S.rh < 32) { S.nface = 0; return; }
    lk_pyr_init(&S.pa, NPURAM3, S.rw, S.rh, NLEV, WIN, 1);
    lk_pyr_init(&S.pb, NPURAM6, S.rw, S.rh, NLEV, WIN, 1);
    S.prev = &S.pa;
    S.cur = &S.pb;
    roi_luma(img);
    w->luma_px = (uint32_t)(S.rw * S.rh);
    build(S.prev, w);
    for (int i = 0; i < n; i++) {
        trk_t *t = &S.tr[i];
        t->box[0] = boxes[i].x1 * 320.f - (float)S.rx; t->box[1] = boxes[i].y1 * 320.f - (float)S.ry;
        t->box[2] = boxes[i].x2 * 320.f - (float)S.rx; t->box[3] = boxes[i].y2 * 320.f - (float)S.ry;
        t->n = orb_lite(t->box, t->pts, w);
        t->tmpl_ok = ncc_box(t->box, t->tmpl, w);
    }
}

static float median(float *v, int n)
{
    for (int i = 1; i < n; i++) {
        float x = v[i];
        int j = i - 1;
        while (j >= 0 && v[j] > x) { v[j + 1] = v[j]; j--; }
        v[j + 1] = x;
    }
    return n ? (n & 1 ? v[n / 2] : 0.5f * (v[n / 2 - 1] + v[n / 2])) : 0.f;
}

float orbroi_track(const uint8_t *img, orb_work_t *w)
{
    static float p1[NFEAT * 2], p0r[NFEAT * 2], dx[NFEAT], dy[NFEAT], ratio[NFEAT * NFEAT / 2];
    static uint8_t st1[NFEAT], st2[NFEAT], it[NFEAT * NLEV];
    static float patch[NCC_S * NCC_S];
    memset(w, 0, sizeof(*w));
    if (S.nface == 0) return -1.f;
    uint32_t c0 = cyc();
    roi_luma(img);
    uint32_t c1 = cyc();
    w->luma_px = (uint32_t)(S.rw * S.rh);
    build(S.cur, w);
    uint32_t c2 = cyc();
    w->cyc_luma = c1 - c0;
    w->cyc_pyr = c2 - c1;
    float worst = 2.f;
    for (int f = 0; f < S.nface; f++) {
        trk_t *t = &S.tr[f];
        if (t->n < 4) { worst = -1.f; continue; }
        uint32_t l0 = cyc();
        lk_track(S.prev, S.cur, t->n, t->pts, p1, st1, 20, 0.03, it);
        uint32_t l1 = cyc();
        for (int i = 0; i < t->n * NLEV; i++) w->lk_iters += it[i];
        if (g_orb_cap && f == 0) {
            orb_capture_t *cp = g_orb_cap;
            cp->rx = S.rx; cp->ry = S.ry; cp->rw = S.rw; cp->rh = S.rh; cp->n = t->n;
            memcpy(cp->p0, t->pts, sizeof(float) * 2 * (size_t)t->n);
            memcpy(cp->p1, p1, sizeof(float) * 2 * (size_t)t->n);
            memcpy(cp->st, st1, (size_t)t->n);
            memcpy(cp->it, it, (size_t)t->n * NLEV);
        }
        uint32_t l2 = cyc();
        lk_track(S.cur, S.prev, t->n, p1, p0r, st2, 20, 0.03, it);
        uint32_t l3 = cyc();
        w->cyc_lk += (l1 - l0) + (l3 - l2);
        for (int i = 0; i < t->n * NLEV; i++) w->lk_iters += it[i];
        w->lk_pts += (uint32_t)(2 * t->n);
        int g = 0;
        float a[NFEAT * 2], b[NFEAT * 2];
        for (int i = 0; i < t->n; i++) {
            float ex = t->pts[2 * i] - p0r[2 * i], ey = t->pts[2 * i + 1] - p0r[2 * i + 1];
            if (st1[i] && st2[i] && ex * ex + ey * ey < 2.5f * 2.5f) {
                a[2 * g] = t->pts[2 * i]; a[2 * g + 1] = t->pts[2 * i + 1];
                b[2 * g] = p1[2 * i]; b[2 * g + 1] = p1[2 * i + 1];
                dx[g] = b[2 * g] - a[2 * g]; dy[g] = b[2 * g + 1] - a[2 * g + 1];
                g++;
            }
        }
        memcpy(t->pts, b, sizeof(float) * 2 * (size_t)g);
        t->n = g;
        if (g < 4) { worst = -1.f; continue; }
        float mx = median(dx, g), my = median(dy, g), s = 1.f;
        int nr = 0;
        for (int i = 0; i < g; i++)
            for (int j = i + 1; j < g; j++) {
                float ax = a[2 * i] - a[2 * j], ay = a[2 * i + 1] - a[2 * j + 1];
                float bx_ = b[2 * i] - b[2 * j], by_ = b[2 * i + 1] - b[2 * j + 1];
                float da = ax * ax + ay * ay;
                if (da > 1.f) ratio[nr++] = __builtin_sqrtf((bx_ * bx_ + by_ * by_) / da);
            }
        if (nr) s = median(ratio, nr);
        float cx = 0.5f * (t->box[0] + t->box[2]) + mx, cy = 0.5f * (t->box[1] + t->box[3]) + my;
        float bw = (t->box[2] - t->box[0]) * s, bh = (t->box[3] - t->box[1]) * s;
        t->box[0] = cx - bw / 2; t->box[1] = cy - bh / 2; t->box[2] = cx + bw / 2; t->box[3] = cy + bh / 2;
        float ncc = -1.f;
        uint32_t n0 = cyc();
        if (ncc_box(t->box, patch, w) && t->tmpl_ok)
            ncc = ncc_dot(patch, t->tmpl, NCC_S * NCC_S);
        w->cyc_ncc += cyc() - n0;
        w->ncc_n++;
        if (ncc < worst) worst = ncc;
    }
    lk_pyr_t *tmp = S.prev; S.prev = S.cur; S.cur = tmp;
    return worst;
}
