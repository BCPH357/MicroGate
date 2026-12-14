/* VIGIL 閘門的 CPU 部分（見 vigil_gate.h）。純量 C，和其他閘門相同的編譯旗標。 */
#include "vigil_gate.h"

#define W320 320

void vigil_down80(const uint8_t *img, uint8_t *out80)
{
    for (int by = 0; by < VIGIL_G; by++) {
        const uint8_t *r0 = img + (by * 4) * W320 * 3;
        uint8_t *o = out80 + by * VIGIL_G * 3;
        for (int bx = 0; bx < VIGIL_G; bx++) {
            uint32_t s0 = 0, s1 = 0, s2 = 0;
            for (int dy = 0; dy < 4; dy++) {
                const uint8_t *p = r0 + dy * W320 * 3 + bx * 12;
                s0 += (uint32_t)p[0] + p[3] + p[6] + p[9];
                s1 += (uint32_t)p[1] + p[4] + p[7] + p[10];
                s2 += (uint32_t)p[2] + p[5] + p[8] + p[11];
            }
            o[bx * 3 + 0] = (uint8_t)((s0 + 8u) >> 4);
            o[bx * 3 + 1] = (uint8_t)((s1 + 8u) >> 4);
            o[bx * 3 + 2] = (uint8_t)((s2 + 8u) >> 4);
        }
    }
}

void vigil_pack(const uint8_t *cur80, const uint8_t *prev80, uint8_t *in)
{
    for (int i = 0; i < VIGIL_G * VIGIL_G; i++) {
        const uint8_t *c = cur80 + i * 3, *p = prev80 + i * 3;
        uint8_t *o = in + i * 6;
        o[0] = c[0];
        o[1] = c[1];
        o[2] = c[2];
        o[3] = (uint8_t)(c[0] > p[0] ? c[0] - p[0] : p[0] - c[0]);
        o[4] = (uint8_t)(c[1] > p[1] ? c[1] - p[1] : p[1] - c[1]);
        o[5] = (uint8_t)(c[2] > p[2] ? c[2] - p[2] : p[2] - c[2]);
    }
}

float vigil_head(const int8_t *q, float scale, int zp, const float *w, float b)
{
    float z = b;
    for (int i = 0; i < VIGIL_FEAT; i++)
        z += w[i] * ((float)((int)q[i] - zp) * scale);
    return z;
}
