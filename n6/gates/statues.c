#include "statues.h"

void statues_y160(const uint8_t *img, uint8_t out[STATUES_N])
{
    for (int y = 0; y < STATUES_S; y++)
        for (int x = 0; x < STATUES_S; x++) {
            int s = gate_luma(img, 2 * y, 2 * x) + gate_luma(img, 2 * y, 2 * x + 1) + gate_luma(img, 2 * y + 1, 2 * x) +
                    gate_luma(img, 2 * y + 1, 2 * x + 1);
            out[y * STATUES_S + x] = (uint8_t)((s + 2) >> 2);
        }
}

int statues_maxarea(const uint8_t *prev, const uint8_t *cur, int pix, int stop_above, uint8_t *mask, uint16_t *stack)
{
    for (int i = 0; i < STATUES_N; i++) {
        int d = (int)cur[i] - (int)prev[i];
        mask[i] = (d < 0 ? -d : d) > pix;
    }
    int best = 0;
    for (int i = 0; i < STATUES_N; i++) {
        if (!mask[i])
            continue;
        int sp = 0, area = 0;
        mask[i] = 0;
        stack[sp++] = (uint16_t)i;
        while (sp) {
            int p = stack[--sp];
            area++;
            int y = p / STATUES_S, x = p % STATUES_S;
            if (x > 0 && mask[p - 1]) { mask[p - 1] = 0; stack[sp++] = (uint16_t)(p - 1); }
            if (x < STATUES_S - 1 && mask[p + 1]) { mask[p + 1] = 0; stack[sp++] = (uint16_t)(p + 1); }
            if (y > 0 && mask[p - STATUES_S]) { mask[p - STATUES_S] = 0; stack[sp++] = (uint16_t)(p - STATUES_S); }
            if (y < STATUES_S - 1 && mask[p + STATUES_S]) { mask[p + STATUES_S] = 0; stack[sp++] = (uint16_t)(p + STATUES_S); }
        }
        if (area > best) {
            best = area;
            if (stop_above > 0 && best > stop_above)
                return best;
        }
    }
    return best;
}
