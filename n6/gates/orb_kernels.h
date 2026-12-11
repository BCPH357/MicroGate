/* ORB 與 NCC 的最小核心（不移植完整 ORB／NCC，只量單位成本；計畫書 4.3）。
 *   fast9_detect   FAST-9/16（門檻 t、3×3 非極大值抑制），照 OpenCV FAST_t<16> 與 cornerScore<16>；
 *                  P4 用 cv2.FAST 對照角點位置（額外的完整性檢查，計畫沒要求）。
 *   orb_harris     ORB 的 Harris 分數（blockSize 7、k 0.04），每個關鍵點一次。
 *   orb_ic_angle   ORB 的方向（強度質心，patch 半徑 patchSize/2），每個關鍵點一次。
 *   resize_bilinear 金字塔層的雙線性縮小（定點 11 bit，近似 OpenCV INTER_LINEAR_EXACT），每個輸出像素一次。
 *   ncc_patch / ncc_dot  NCC：框內區塊縮到 S×S（區域平均）、減平均、正規化；和模板做內積。
 * 全部只處理亮度 Y8。
 */
#ifndef ORB_KERNELS_H
#define ORB_KERNELS_H

#include <stdint.h>

typedef struct {
    int16_t x, y;
    int16_t score;
} fast_kp_t;

/* 在 [x0, x1) × [y0, y1) 內偵測（自動避開影像邊 3 px）。scratch：3 × w 個 int16（分數列）。回傳角點數（≤ max）。 */
int fast9_detect(const uint8_t *img, int w, int h, int stride, int x0, int y0, int x1, int y1, int thr, fast_kp_t *out,
                 int max, int16_t *scratch);

float orb_harris(const uint8_t *img, int stride, int x, int y, int block, float k);

/* umax：half_k + 2 個 int（orb_umax 產生） */
void orb_umax(int half_k, int *umax);
float orb_ic_angle(const uint8_t *img, int stride, int x, int y, int half_k, const int *umax);

void resize_bilinear(const uint8_t *src, int sw, int sh, int sstride, uint8_t *dst, int dw, int dh, int dstride);

/* 框 [x1, x2) × [y1, y2)（px）縮到 S×S，減平均、除以範數；回傳 0 = 失敗（框太小或沒有變化） */
int ncc_patch(const uint8_t *img, int stride, int x1, int y1, int x2, int y2, int S, float *out);
float ncc_dot(const float *a, const float *b, int n);

#endif
