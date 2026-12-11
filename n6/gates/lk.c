#include "lk.h"

#include <float.h>
#include <math.h>
#include <string.h>

#define W_BITS 14
#define W_BITS1 14
#define DESCALE(x, n) (((x) + (1 << ((n)-1))) >> (n))

static inline int refl101(int i, int n)
{
    if (n == 1)
        return 0;
    while (i < 0 || i >= n)
        i = i < 0 ? -i : 2 * n - 2 - i;
    return i;
}

static size_t img_bytes(int w, int h, int b) { return (size_t)(w + 2 * b) * (size_t)(h + 2 * b); }
static size_t der_bytes(int w, int h, int b) { return (size_t)(w + 2 * b) * (size_t)(h + 2 * b) * 2 * sizeof(int16_t); }

size_t lk_pyr_bytes(int w, int h, int nlev, int win, int with_deriv)
{
    size_t s = 0;
    for (int l = 0; l < nlev; l++) {
        s += (img_bytes(w, h, win) + 7) & ~(size_t)7;
        if (with_deriv)
            s += der_bytes(w, h, win);
        w = (w + 1) / 2;
        h = (h + 1) / 2;
    }
    return s;
}

void lk_pyr_init(lk_pyr_t *p, void *mem, int w, int h, int nlev, int win, int with_deriv)
{
    uint8_t *m = (uint8_t *)mem;
    p->nlev = nlev;
    p->win = win;
    for (int l = 0; l < nlev; l++) {
        int st = w + 2 * win;
        p->w[l] = w;
        p->h[l] = h;
        p->stride[l] = st;
        p->img[l] = m + (size_t)win * st + win;
        m += (img_bytes(w, h, win) + 7) & ~(size_t)7;
        if (with_deriv) {
            memset(m, 0, der_bytes(w, h, win));
            p->deriv[l] = (int16_t *)m + ((size_t)win * st + win) * 2;
            m += der_bytes(w, h, win);
        } else {
            p->deriv[l] = NULL;
        }
        w = (w + 1) / 2;
        h = (h + 1) / 2;
    }
}

static void border_reflect101(uint8_t *img, int w, int h, int stride, int b)
{
    for (int y = 0; y < h; y++) {
        uint8_t *r = img + (size_t)y * stride;
        for (int i = 1; i <= b; i++) {
            r[-i] = r[refl101(-i, w)];
            r[w - 1 + i] = r[refl101(w - 1 + i, w)];
        }
    }
    for (int i = 1; i <= b; i++) {
        memcpy(img - (size_t)i * stride - b, img + (size_t)refl101(-i, h) * stride - b, (size_t)(w + 2 * b));
        memcpy(img + (size_t)(h - 1 + i) * stride - b, img + (size_t)refl101(h - 1 + i, h) * stride - b, (size_t)(w + 2 * b));
    }
}

void lk_pyrdown(const uint8_t *src, int sw, int sh, int sstride, uint8_t *dst, int dw, int dh, int dstride)
{
    static const int k[5] = {1, 4, 6, 4, 1};
    for (int y = 0; y < dh; y++)
        for (int x = 0; x < dw; x++) {
            int s = 0;
            for (int i = 0; i < 5; i++) {
                const uint8_t *row = src + (size_t)refl101(2 * y + i - 2, sh) * sstride;
                int rs = 0;
                for (int j = 0; j < 5; j++)
                    rs += k[j] * row[refl101(2 * x + j - 2, sw)];
                s += k[i] * rs;
            }
            dst[(size_t)y * dstride + x] = (uint8_t)((s + 128) >> 8);
        }
}

void lk_scharr(const uint8_t *src, int w, int h, int sstride, int16_t *dst, int dstride)
{
    /* calcSharrDeriv：先直向 [3 10 3]（給 dx）與 [-1 0 1]（給 dy），再橫向；邊界 REFLECT_101 */
    for (int y = 0; y < h; y++) {
        const uint8_t *s0 = src + (size_t)refl101(y - 1, h) * sstride;
        const uint8_t *s1 = src + (size_t)y * sstride;
        const uint8_t *s2 = src + (size_t)refl101(y + 1, h) * sstride;
        int16_t *d = dst + (size_t)y * dstride * 2;
        for (int x = 0; x < w; x++) {
            int xl = refl101(x - 1, w), xr = refl101(x + 1, w);
            int t0r = (s0[xr] + s2[xr]) * 3 + s1[xr] * 10, t0l = (s0[xl] + s2[xl]) * 3 + s1[xl] * 10;
            int t1l = s2[xl] - s0[xl], t1c = s2[x] - s0[x], t1r = s2[xr] - s0[xr];
            d[2 * x] = (int16_t)(t0r - t0l);
            d[2 * x + 1] = (int16_t)((t1r + t1l) * 3 + t1c * 10);
        }
    }
}

void lk_pyr_build(lk_pyr_t *p, const uint8_t *y8, int ystride)
{
    for (int y = 0; y < p->h[0]; y++)
        memcpy(p->img[0] + (size_t)y * p->stride[0], y8 + (size_t)y * ystride, (size_t)p->w[0]);
    border_reflect101(p->img[0], p->w[0], p->h[0], p->stride[0], p->win);
    for (int l = 1; l < p->nlev; l++) {
        lk_pyrdown(p->img[l - 1], p->w[l - 1], p->h[l - 1], p->stride[l - 1], p->img[l], p->w[l], p->h[l], p->stride[l]);
        border_reflect101(p->img[l], p->w[l], p->h[l], p->stride[l], p->win);
    }
}

void lk_pyr_deriv(lk_pyr_t *p)
{
    for (int l = 0; l < p->nlev; l++)
        if (p->deriv[l])
            lk_scharr(p->img[l], p->w[l], p->h[l], p->stride[l], p->deriv[l], p->stride[l]);
}

int lk_track(const lk_pyr_t *prev, const lk_pyr_t *next, int npts, const float *p0, float *p1, uint8_t *status, int max_count,
             double eps, uint8_t *iters)
{
    const int win = prev->win, maxLevel = prev->nlev - 1;
    const float halfWin = (float)((win - 1) * 0.5f);
    const float FLT_SCALE = 1.f / (1 << 20);
    const float minEigThreshold = 1e-4f;
    double eps2 = eps * eps;
    if (max_count > 100)
        max_count = 100;
    static int16_t Iwin[64 * 64], dIwin[64 * 64 * 2];   /* 視窗 ≤ 64；放靜態區，不佔板上的堆疊 */
    for (int i = 0; i < npts; i++)
        status[i] = 1;
    if (iters)
        memset(iters, 0, (size_t)npts * (size_t)prev->nlev);
    for (int level = maxLevel; level >= 0; level--) {
        const uint8_t *I = prev->img[level], *J = next->img[level];
        const int16_t *dI = prev->deriv[level];
        const int cols = prev->w[level], rows = prev->h[level];
        const int stepI = prev->stride[level], stepJ = next->stride[level], dstep = prev->stride[level] * 2;
        for (int pt = 0; pt < npts; pt++) {
            float px = p0[2 * pt] * (float)(1. / (1 << level)), py = p0[2 * pt + 1] * (float)(1. / (1 << level));
            float nx, ny;
            if (level == maxLevel) {
                nx = px;
                ny = py;
            } else {
                nx = p1[2 * pt] * 2.f;
                ny = p1[2 * pt + 1] * 2.f;
            }
            p1[2 * pt] = nx;
            p1[2 * pt + 1] = ny;
            px -= halfWin;
            py -= halfWin;
            int ipx = (int)floorf(px), ipy = (int)floorf(py);
            if (ipx < -win || ipx >= cols || ipy < -win || ipy >= rows) {
                if (level == 0)
                    status[pt] = 0;
                continue;
            }
            float a = px - ipx, b = py - ipy;
            int iw00 = (int)lrintf((1.f - a) * (1.f - b) * (1 << W_BITS));
            int iw01 = (int)lrintf(a * (1.f - b) * (1 << W_BITS));
            int iw10 = (int)lrintf((1.f - a) * b * (1 << W_BITS));
            int iw11 = (1 << W_BITS) - iw00 - iw01 - iw10;
            float iA11 = 0, iA12 = 0, iA22 = 0;
            for (int y = 0; y < win; y++) {
                const uint8_t *src = I + (ptrdiff_t)(y + ipy) * stepI + ipx;
                const int16_t *dsrc = dI + (ptrdiff_t)(y + ipy) * dstep + ipx * 2;
                int16_t *Ip = Iwin + y * win;
                int16_t *dIp = dIwin + y * win * 2;
                for (int x = 0; x < win; x++, dsrc += 2) {
                    int ival = DESCALE(src[x] * iw00 + src[x + 1] * iw01 + src[x + stepI] * iw10 + src[x + stepI + 1] * iw11,
                                       W_BITS1 - 5);
                    int ixval = DESCALE(dsrc[0] * iw00 + dsrc[2] * iw01 + dsrc[dstep] * iw10 + dsrc[dstep + 2] * iw11, W_BITS1);
                    int iyval = DESCALE(dsrc[1] * iw00 + dsrc[3] * iw01 + dsrc[dstep + 1] * iw10 + dsrc[dstep + 3] * iw11, W_BITS1);
                    Ip[x] = (int16_t)ival;
                    dIp[2 * x] = (int16_t)ixval;
                    dIp[2 * x + 1] = (int16_t)iyval;
                    iA11 += (float)(ixval * ixval);
                    iA12 += (float)(ixval * iyval);
                    iA22 += (float)(iyval * iyval);
                }
            }
            float A11 = iA11 * FLT_SCALE, A12 = iA12 * FLT_SCALE, A22 = iA22 * FLT_SCALE;
            float D = A11 * A22 - A12 * A12;
            float minEig = (A22 + A11 - sqrtf((A11 - A22) * (A11 - A22) + 4.f * A12 * A12)) / (2 * win * win);
            if (minEig < minEigThreshold || D < FLT_EPSILON) {
                if (level == 0)
                    status[pt] = 0;
                continue;
            }
            D = 1.f / D;
            nx -= halfWin;
            ny -= halfWin;
            float pdx = 0, pdy = 0;
            for (int j = 0; j < max_count; j++) {
                int inx = (int)floorf(nx), iny = (int)floorf(ny);
                if (inx < -win || inx >= cols || iny < -win || iny >= rows) {
                    if (level == 0)
                        status[pt] = 0;
                    break;
                }
                a = nx - inx;
                b = ny - iny;
                iw00 = (int)lrintf((1.f - a) * (1.f - b) * (1 << W_BITS));
                iw01 = (int)lrintf(a * (1.f - b) * (1 << W_BITS));
                iw10 = (int)lrintf((1.f - a) * b * (1 << W_BITS));
                iw11 = (1 << W_BITS) - iw00 - iw01 - iw10;
                float ib1 = 0, ib2 = 0;
                for (int y = 0; y < win; y++) {
                    const uint8_t *Jp = J + (ptrdiff_t)(y + iny) * stepJ + inx;
                    const int16_t *Ip = Iwin + y * win;
                    const int16_t *dIp = dIwin + y * win * 2;
                    for (int x = 0; x < win; x++) {
                        int diff = DESCALE(Jp[x] * iw00 + Jp[x + 1] * iw01 + Jp[x + stepJ] * iw10 + Jp[x + stepJ + 1] * iw11,
                                           W_BITS1 - 5) - Ip[x];
                        ib1 += (float)(diff * dIp[2 * x]);
                        ib2 += (float)(diff * dIp[2 * x + 1]);
                    }
                }
                float b1 = ib1 * FLT_SCALE, b2 = ib2 * FLT_SCALE;
                float dx = (float)((A12 * b2 - A22 * b1) * D);
                float dy = (float)((A12 * b1 - A11 * b2) * D);
                nx += dx;
                ny += dy;
                p1[2 * pt] = nx + halfWin;
                p1[2 * pt + 1] = ny + halfWin;
                if (iters)
                    iters[pt * prev->nlev + level] = (uint8_t)(j + 1);
                if ((double)dx * dx + (double)dy * dy <= eps2)
                    break;
                if (j > 0 && fabsf(dx + pdx) < 0.01 && fabsf(dy + pdy) < 0.01) {
                    p1[2 * pt] -= dx * 0.5f;
                    p1[2 * pt + 1] -= dy * 0.5f;
                    break;
                }
                pdx = dx;
                pdy = dy;
            }
        }
    }
    int ok = 0;
    for (int i = 0; i < npts; i++)
        ok += status[i];
    return ok;
}
