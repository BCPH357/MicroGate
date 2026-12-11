#include "orb_kernels.h"

#include <math.h>
#include <string.h>

static const int OFF16[16][2] = {{0, 3},  {1, 3},   {2, 2},   {3, 1},   {3, 0},  {3, -1}, {2, -2}, {1, -3},
                                 {0, -3}, {-1, -3}, {-2, -2}, {-3, -1}, {-3, 0}, {-3, 1}, {-2, 2}, {-1, 3}};

static int corner_score16(const uint8_t *p, const int *pixel, int threshold)
{
    int v = p[0];
    int d[25];
    for (int k = 0; k < 25; k++)
        d[k] = v - p[pixel[k]];
    int a0 = threshold;
    for (int k = 0; k < 16; k += 2) {
        int a = d[k + 1] < d[k + 2] ? d[k + 1] : d[k + 2];
        a = a < d[k + 3] ? a : d[k + 3];
        if (a <= a0)
            continue;
        for (int m = 4; m <= 8; m++)
            a = a < d[k + m] ? a : d[k + m];
        int t = a < d[k] ? a : d[k];
        a0 = a0 > t ? a0 : t;
        t = a < d[k + 9] ? a : d[k + 9];
        a0 = a0 > t ? a0 : t;
    }
    int b0 = -a0;
    for (int k = 0; k < 16; k += 2) {
        int b = d[k + 1] > d[k + 2] ? d[k + 1] : d[k + 2];
        for (int m = 3; m <= 5; m++)
            b = b > d[k + m] ? b : d[k + m];
        if (b >= b0)
            continue;
        for (int m = 6; m <= 8; m++)
            b = b > d[k + m] ? b : d[k + m];
        int t = b > d[k] ? b : d[k];
        b0 = b0 < t ? b0 : t;
        t = b > d[k + 9] ? b : d[k + 9];
        b0 = b0 < t ? b0 : t;
    }
    return -b0 - 1;
}

/* 是否角點：16 點圓上有連續 9 點都 > v + t，或都 < v − t */
static int is_corner(const uint8_t *p, const int *pixel, int t)
{
    int v = p[0], hi = v + t, lo = v - t;
    int run_b = 0, run_d = 0;
    for (int k = 0; k < 25; k++) {
        int x = p[pixel[k]];
        if (x > hi) {
            if (++run_b >= 9)
                return 1;
            run_d = 0;
        } else if (x < lo) {
            if (++run_d >= 9)
                return 1;
            run_b = 0;
        } else {
            run_b = run_d = 0;
        }
    }
    return 0;
}

int fast9_detect(const uint8_t *img, int w, int h, int stride, int x0, int y0, int x1, int y1, int thr, fast_kp_t *out,
                 int max, int16_t *scratch)
{
    int pixel[25];
    for (int k = 0; k < 16; k++)
        pixel[k] = OFF16[k][0] + OFF16[k][1] * stride;
    for (int k = 16; k < 25; k++)
        pixel[k] = pixel[k - 16];
    if (x0 < 3) x0 = 3;
    if (y0 < 3) y0 = 3;
    if (x1 > w - 3) x1 = w - 3;
    if (y1 > h - 3) y1 = h - 3;
    if (x1 <= x0 || y1 <= y0)
        return 0;
    /* 分數算到外擴 1 px（非極大值抑制要看鄰居），範圍外的分數 = 0 */
    int sx0 = x0 - 1 < 3 ? 3 : x0 - 1, sx1 = x1 + 1 > w - 3 ? w - 3 : x1 + 1;
    int sy0 = y0 - 1 < 3 ? 3 : y0 - 1, sy1 = y1 + 1 > h - 3 ? h - 3 : y1 + 1;
    int W = sx1 - sx0 + 2;
    int16_t *rows[3] = {scratch, scratch + W, scratch + 2 * W};
    int n = 0;
    memset(scratch, 0, sizeof(int16_t) * 3 * (size_t)W);
    for (int y = sy0; y <= sy1; y++) {
        /* rows[2] = 第 y 列的分數（y < sy1） */
        int16_t *r = rows[2];
        memset(r, 0, sizeof(int16_t) * (size_t)W);
        if (y < sy1)
            for (int x = sx0; x < sx1; x++) {
                const uint8_t *p = img + (size_t)y * stride + x;
                if (is_corner(p, pixel, thr))
                    r[x - sx0 + 1] = (int16_t)corner_score16(p, pixel, thr);
            }
        /* rows[1] = 第 y-1 列：做非極大值抑制 */
        int yc = y - 1;
        if (yc >= y0 && yc < y1) {
            int16_t *pr = rows[0], *cr = rows[1], *nr = rows[2];
            for (int x = x0; x < x1; x++) {
                int j = x - sx0 + 1;
                int s = cr[j];
                if (s > 0 && s > cr[j - 1] && s > cr[j + 1] && s > pr[j - 1] && s > pr[j] && s > pr[j + 1] && s > nr[j - 1] &&
                    s > nr[j] && s > nr[j + 1]) {
                    if (n < max) {
                        out[n].x = (int16_t)x;
                        out[n].y = (int16_t)yc;
                        out[n].score = (int16_t)s;
                    }
                    n++;
                }
            }
        }
        int16_t *t = rows[0];
        rows[0] = rows[1];
        rows[1] = rows[2];
        rows[2] = t;
    }
    return n < max ? n : max;
}

float orb_harris(const uint8_t *img, int stride, int x0, int y0, int block, float k)
{
    int r = block / 2;
    float scale = 1.f / ((1 << 2) * block * 255.f);
    scale = scale * scale * scale;
    int a = 0, b = 0, c = 0;
    for (int i = 0; i < block; i++)
        for (int j = 0; j < block; j++) {
            const uint8_t *p = img + (size_t)(y0 - r + i) * stride + (x0 - r + j);
            int Ix = (p[1] - p[-1]) * 2 + (p[-stride + 1] - p[-stride - 1]) + (p[stride + 1] - p[stride - 1]);
            int Iy = (p[stride] - p[-stride]) * 2 + (p[stride - 1] - p[-stride - 1]) + (p[stride + 1] - p[-stride + 1]);
            a += Ix * Ix;
            b += Iy * Iy;
            c += Ix * Iy;
        }
    return ((float)a * b - (float)c * c - k * ((float)a + b) * ((float)a + b)) * scale;
}

void orb_umax(int half_k, int *umax)
{
    int vmax = (int)floorf(half_k * sqrtf(2.f) / 2 + 1);
    int vmin = (int)ceilf(half_k * sqrtf(2.f) / 2);
    for (int v = 0; v <= vmax; ++v)
        umax[v] = (int)lrint(sqrt((double)half_k * half_k - v * v));
    for (int v = half_k, v0 = 0; v >= vmin; --v) {
        while (umax[v0] == umax[v0 + 1])
            ++v0;
        umax[v] = v0;
        ++v0;
    }
}

float orb_ic_angle(const uint8_t *img, int stride, int x, int y, int half_k, const int *umax)
{
    const uint8_t *c = img + (size_t)y * stride + x;
    int m01 = 0, m10 = 0;
    for (int u = -half_k; u <= half_k; ++u)
        m10 += u * c[u];
    for (int v = 1; v <= half_k; ++v) {
        int vs = 0, d = umax[v];
        for (int u = -d; u <= d; ++u) {
            int vp = c[u + v * stride], vm = c[u - v * stride];
            vs += vp - vm;
            m10 += u * (vp + vm);
        }
        m01 += v * vs;
    }
    return atan2f((float)m01, (float)m10);
}

void resize_bilinear(const uint8_t *src, int sw, int sh, int sstride, uint8_t *dst, int dw, int dh, int dstride)
{
    const int B = 11, ONE = 1 << B;
    for (int y = 0; y < dh; y++) {
        float fy = (y + 0.5f) * sh / dh - 0.5f;
        int iy = (int)floorf(fy);
        int wy = (int)lrintf((fy - iy) * ONE);
        if (iy < 0) { iy = 0; wy = 0; }
        if (iy >= sh - 1) { iy = sh - 1; wy = 0; }
        const uint8_t *r0 = src + (size_t)iy * sstride, *r1 = src + (size_t)(iy + (iy < sh - 1)) * sstride;
        for (int x = 0; x < dw; x++) {
            float fx = (x + 0.5f) * sw / dw - 0.5f;
            int ix = (int)floorf(fx);
            int wx = (int)lrintf((fx - ix) * ONE);
            if (ix < 0) { ix = 0; wx = 0; }
            if (ix >= sw - 1) { ix = sw - 1; wx = 0; }
            int ix1 = ix + (ix < sw - 1);
            int top = r0[ix] * (ONE - wx) + r0[ix1] * wx, bot = r1[ix] * (ONE - wx) + r1[ix1] * wx;
            dst[(size_t)y * dstride + x] = (uint8_t)((top * (ONE - wy) + bot * wy + (1 << (2 * B - 1))) >> (2 * B));
        }
    }
}

int ncc_patch(const uint8_t *img, int stride, int x1, int y1, int x2, int y2, int S, float *out)
{
    int bw = x2 - x1, bh = y2 - y1;
    if (bw < 2 || bh < 2)
        return 0;
    /* 區域平均：每個來源像素歸到它中心所在的輸出格 */
    static uint32_t acc[64 * 64];
    static uint16_t cnt[64 * 64];
    if (S > 64)
        return 0;
    memset(acc, 0, sizeof(uint32_t) * (size_t)(S * S));
    memset(cnt, 0, sizeof(uint16_t) * (size_t)(S * S));
    for (int y = 0; y < bh; y++) {
        int oy = (int)(((2 * y + 1) * S) / (2 * bh));
        const uint8_t *r = img + (size_t)(y1 + y) * stride + x1;
        for (int x = 0; x < bw; x++) {
            int ox = (int)(((2 * x + 1) * S) / (2 * bw));
            acc[oy * S + ox] += r[x];
            cnt[oy * S + ox]++;
        }
    }
    float mean = 0;
    for (int i = 0; i < S * S; i++) {
        out[i] = cnt[i] ? (float)acc[i] / cnt[i] : 0.f;
        mean += out[i];
    }
    mean /= (float)(S * S);
    float nrm = 0;
    for (int i = 0; i < S * S; i++) {
        out[i] -= mean;
        nrm += out[i] * out[i];
    }
    nrm = sqrtf(nrm);
    if (nrm < 1e-6f)
        return 0;
    for (int i = 0; i < S * S; i++)
        out[i] /= nrm;
    return 1;
}

float ncc_dot(const float *a, const float *b, int n)
{
    float s = 0;
    for (int i = 0; i < n; i++)
        s += a[i] * b[i];
    return s;
}
