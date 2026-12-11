#include "census.h"

#include <math.h>

#define MARGIN 2   /* census 5×5 窗不出界 */

typedef struct {
    int x1, y1, x2, y2;            /* 框（px，已四捨六入五成雙） */
    int ox1, oy1, ox2, oy2;        /* 外框（含影像邊界 2 px 限制） */
    int ix1, iy1, ix2, iy2;        /* 內框（要扣掉的區域，半開區間 [ix1, ix2)） */
    int has_inner, empty;
} band_t;

static int round_px(float v, int scale)
{
    return (int)nearbyint((double)v * (double)scale);   /* = Python int(round(float64(v) * 320)) */
}

static void band_of(const gate_box_t *box, int band, band_t *b)
{
    b->x1 = round_px(box->x1, GATE_W);
    b->y1 = round_px(box->y1, GATE_H);
    b->x2 = round_px(box->x2, GATE_W);
    b->y2 = round_px(box->y2, GATE_H);
    int ox1 = b->x1 - band < 0 ? 0 : b->x1 - band;
    int oy1 = b->y1 - band < 0 ? 0 : b->y1 - band;
    int ox2 = b->x2 + band > GATE_W - 1 ? GATE_W - 1 : b->x2 + band;
    int oy2 = b->y2 + band > GATE_H - 1 ? GATE_H - 1 : b->y2 + band;
    b->empty = (ox2 < ox1 || oy2 < oy1);
    /* 影像邊 2 px 不能放點 */
    b->ox1 = ox1 < MARGIN ? MARGIN : ox1;
    b->oy1 = oy1 < MARGIN ? MARGIN : oy1;
    b->ox2 = ox2 > GATE_W - 1 - MARGIN ? GATE_W - 1 - MARGIN : ox2;
    b->oy2 = oy2 > GATE_H - 1 - MARGIN ? GATE_H - 1 - MARGIN : oy2;
    int ix1 = b->x1 + band + 1, iy1 = b->y1 + band + 1, ix2 = b->x2 - band - 1, iy2 = b->y2 - band - 1;
    b->has_inner = (ix2 >= ix1 && iy2 >= iy1);
    /* Python：m[max(iy1,0):max(iy2+1,0), max(ix1,0):max(ix2+1,0)] = False */
    b->ix1 = ix1 < 0 ? 0 : ix1;
    b->iy1 = iy1 < 0 ? 0 : iy1;
    b->ix2 = ix2 + 1 < 0 ? 0 : ix2 + 1;
    b->iy2 = iy2 + 1 < 0 ? 0 : iy2 + 1;
}

static inline int in_inner(const band_t *b, int y, int x)
{
    return b->has_inner && y >= b->iy1 && y < b->iy2 && x >= b->ix1 && x < b->ix2;
}

int census_band_count(const gate_box_t *box, int band)
{
    band_t b;
    band_of(box, band, &b);
    if (b.empty)
        return 0;
    int n = 0;
    for (int y = b.oy1; y <= b.oy2; y++)
        for (int x = b.ox1; x <= b.ox2; x++)
            n += !in_inner(&b, y, x);
    return n;
}

static inline int sobel_l1(const uint8_t *img, int y, int x)
{
    int a = gate_luma(img, y - 1, x - 1), bb = gate_luma(img, y - 1, x), c = gate_luma(img, y - 1, x + 1);
    int d = gate_luma(img, y, x - 1), f = gate_luma(img, y, x + 1);
    int g = gate_luma(img, y + 1, x - 1), h = gate_luma(img, y + 1, x), i = gate_luma(img, y + 1, x + 1);
    int gx = (c + 2 * f + i) - (a + 2 * d + g);
    int gy = (g + 2 * h + i) - (a + 2 * bb + c);
    return (gx < 0 ? -gx : gx) + (gy < 0 ? -gy : gy);
}

/* 最小堆積（key 越小越先）：key = (2047 − 梯度) << 17 | (y·320 + x) → 梯度大的先，同分依列、再依行 */
static void sift_down(uint32_t *h, int n, int i)
{
    uint32_t v = h[i];
    for (;;) {
        int c = 2 * i + 1;
        if (c >= n)
            break;
        if (c + 1 < n && h[c + 1] < h[c])
            c++;
        if (h[c] >= v)
            break;
        h[i] = h[c];
        i = c;
    }
    h[i] = v;
}

uint32_t census_code(const uint8_t *img, int y, int x)
{
    int c = gate_luma(img, y, x);
    uint32_t code = 0;
    int bit = 0;
    for (int dy = -2; dy <= 2; dy++)
        for (int dx = -2; dx <= 2; dx++) {
            if (dy == 0 && dx == 0)
                continue;
            if (gate_luma(img, y + dy, x + dx) > c)
                code |= 1u << bit;
            bit++;
        }
    return code;
}

int census_select(const uint8_t *img, const gate_box_t *box, int K, int band, float min_dist, uint32_t *scratch,
                  census_face_t *face)
{
    band_t b;
    face->n = 0;
    if (K > CENSUS_KMAX)
        K = CENSUS_KMAX;
    band_of(box, band, &b);
    if (b.empty || K <= 0)
        return 0;
    int n = 0;
    for (int y = b.oy1; y <= b.oy2; y++)
        for (int x = b.ox1; x <= b.ox2; x++) {
            if (in_inner(&b, y, x))
                continue;
            if (n >= CENSUS_MAX_BAND)
                return -1;
            scratch[n++] = ((uint32_t)(2047 - sobel_l1(img, y, x)) << 17) | (uint32_t)(y * GATE_W + x);
        }
    for (int i = n / 2 - 1; i >= 0; i--)
        sift_down(scratch, n, i);
    double md2 = (double)min_dist * (double)min_dist;
    while (n > 0 && face->n < K) {
        uint32_t key = scratch[0];
        scratch[0] = scratch[--n];
        sift_down(scratch, n, 0);
        int idx = (int)(key & 0x1FFFFu);
        int y = idx / GATE_W, x = idx % GATE_W;
        int ok = 1;
        for (int j = 0; j < face->n; j++) {
            int dy = face->y[j] - y, dx = face->x[j] - x;
            if ((double)(dy * dy + dx * dx) < md2) {
                ok = 0;
                break;
            }
        }
        if (ok) {
            face->y[face->n] = (int16_t)y;
            face->x[face->n] = (int16_t)x;
            face->code[face->n] = census_code(img, y, x);
            face->n++;
        }
    }
    return face->n;
}

int census_fails(const uint8_t *img, const census_face_t *face, int ke, int d, int stop_at)
{
    int fails = 0;
    for (int j = 0; j < ke; j++) {
        if (gate_popcount32(census_code(img, face->y[j], face->x[j]) ^ face->code[j]) > d) {
            fails++;
            if (stop_at > 0 && fails >= stop_at)
                break;
        }
    }
    return fails;
}

int census_min_fails(double r, int ke)
{
    return (int)ceil(r * (double)ke);
}
