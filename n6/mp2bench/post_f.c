/* 偵測器後處理（MP2 版）：和 n6/fw/app/post.c 逐行相同的算法，只少了第一步的反量化。
 * MP2 的 ONNX Runtime 模型（逐張量 QDQ）最後一個 DequantizeLinear 在圖裡（NPU 上）已經算過，輸出直接是 float32 [5, 2100]；
 * 使用者要求「已在圖裡算的運算不要在 C 再算一次」，所以這裡直接讀 float。
 *   分數 ≥ 0.5 的錨點；框 = cx ± w/2、cy ± h/2（float32）
 *   NMS：分數由大到小（同分依錨點序號，穩定排序），IoU（double）≤ 0.5 才保留，最多 10 個；座標裁到 [0, 1]。 */
#include "post_f.h"

#define NA 2100
#define MAXC 512

static double iou_d(const double *a, const double *b)
{
    double x1 = a[0] > b[0] ? a[0] : b[0], y1 = a[1] > b[1] ? a[1] : b[1];
    double x2 = a[2] < b[2] ? a[2] : b[2], y2 = a[3] < b[3] ? a[3] : b[3];
    double iw = x2 - x1, ih = y2 - y1;
    double inter = (iw > 0 ? iw : 0) * (ih > 0 ? ih : 0);
    double wa = a[2] - a[0], ha = a[3] - a[1], wb = b[2] - b[0], hb = b[3] - b[1];
    double area_a = (wa > 0 ? wa : 0) * (ha > 0 ? ha : 0), area_b = (wb > 0 ? wb : 0) * (hb > 0 ? hb : 0);
    double uni = area_a + area_b - inter;
    return uni > 0 ? inter / (uni > 1e-12 ? uni : 1e-12) : 0.0;
}

int post_decode_f(const float *v, dets_t *d)
{
    static double bx[MAXC][4];
    static float sc[MAXC];
    static int16_t ord[MAXC];
    static uint8_t alive[MAXC];
    int nc = 0;
    const float *vs = v + 4 * NA;
    for (int a = 0; a < NA && nc < MAXC; a++) {
        float s = vs[a];
        if (!(s >= 0.5f))
            continue;
        float cx = v[a], cy = v[NA + a];
        float w = v[2 * NA + a], h = v[3 * NA + a];
        float hw = w / 2.0f, hh = h / 2.0f;
        bx[nc][0] = (double)(cx - hw);
        bx[nc][1] = (double)(cy - hh);
        bx[nc][2] = (double)(cx + hw);
        bx[nc][3] = (double)(cy + hh);
        sc[nc] = s;
        ord[nc] = (int16_t)nc;
        nc++;
    }
    /* 穩定插入排序：分數大的在前，同分保持錨點順序 */
    for (int i = 1; i < nc; i++) {
        int16_t o = ord[i];
        int j = i - 1;
        while (j >= 0 && sc[ord[j]] < sc[o]) {
            ord[j + 1] = ord[j];
            j--;
        }
        ord[j + 1] = o;
    }
    for (int i = 0; i < nc; i++)
        alive[i] = 1;
    int n = 0;
    for (int ii = 0; ii < nc && n < 10; ii++) {
        if (!alive[ii])
            continue;
        int i = ord[ii];
        double c[4];
        for (int k = 0; k < 4; k++)
            c[k] = bx[i][k] < 0.0 ? 0.0 : (bx[i][k] > 1.0 ? 1.0 : bx[i][k]);
        d->box[n].x1 = (float)c[0];
        d->box[n].y1 = (float)c[1];
        d->box[n].x2 = (float)c[2];
        d->box[n].y2 = (float)c[3];
        d->score[n] = sc[i];
        n++;
        for (int jj = ii + 1; jj < nc; jj++)
            if (alive[jj] && !(iou_d(bx[i], bx[ord[jj]]) <= 0.5))
                alive[jj] = 0;
    }
    d->n = n;
    return nc;
}
