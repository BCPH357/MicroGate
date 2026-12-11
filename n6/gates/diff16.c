#include "diff16.h"

void diff16_small(const uint8_t *img, uint8_t out[DIFF16_G * DIFF16_G])
{
    for (int by = 0; by < DIFF16_G; by++)
        for (int bx = 0; bx < DIFF16_G; bx++) {
            uint32_t s = 0;
            for (int y = by * DIFF16_CELL; y < (by + 1) * DIFF16_CELL; y++)
                for (int x = bx * DIFF16_CELL; x < (bx + 1) * DIFF16_CELL; x++)
                    s += (uint32_t)gate_luma(img, y, x);
            out[by * DIFF16_G + bx] = (uint8_t)((s + DIFF16_CELL * DIFF16_CELL / 2) / (DIFF16_CELL * DIFF16_CELL));
        }
}

int diff16_count(const uint8_t *cur, const uint8_t *ref, const uint8_t *mask, int pix)
{
    int n = 0;
    for (int i = 0; i < DIFF16_G * DIFF16_G; i++) {
        if (mask && !mask[i])
            continue;
        int d = (int)cur[i] - (int)ref[i];
        n += (d < 0 ? -d : d) > pix;
    }
    return n;
}

int diff16_thr_count(int n, double g)
{
    for (int c = 0; c <= n; c++)
        if ((double)c / (double)n > g)
            return c;
    return n + 1;
}

int diff16_outside_mask(const gate_box_t *boxes, int nbox, float expand, uint8_t mask[DIFF16_G * DIFF16_G])
{
    for (int i = 0; i < DIFF16_G * DIFF16_G; i++)
        mask[i] = 1;
    for (int b = 0; b < nbox; b++) {
        /* NumPy 2（NEP 50）：float32 × Python float → float32；比較時升成 float64 */
        float ex = (boxes[b].x2 - boxes[b].x1) * expand, ey = (boxes[b].y2 - boxes[b].y1) * expand;
        double lx = (double)(boxes[b].x1 - ex), hx = (double)(boxes[b].x2 + ex);
        double ly = (double)(boxes[b].y1 - ey), hy = (double)(boxes[b].y2 + ey);
        for (int i = 0; i < DIFF16_G; i++) {
            double cy = (i + 0.5) / DIFF16_G;
            if (!(cy >= ly && cy <= hy))
                continue;
            for (int j = 0; j < DIFF16_G; j++) {
                double cx = (j + 0.5) / DIFF16_G;
                if (cx >= lx && cx <= hx)
                    mask[i * DIFF16_G + j] = 0;
            }
        }
    }
    int n = 0;
    for (int i = 0; i < DIFF16_G * DIFF16_G; i++)
        n += mask[i];
    return n;
}
