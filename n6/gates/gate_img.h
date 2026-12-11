/* 閘門共用：影像存取。
 *
 * 影格 = letterbox 320×320，和送進偵測器的那張相同。
 *   板上（預設）：RGB888 交錯（R,G,B），每像素 3 B；讀點時才換算亮度。
 *   PC 對照測試（-DGATE_Y8）：直接給亮度 Y8（= 快取 y320.npy），每像素 1 B。
 * 亮度 = OpenCV cv2.COLOR_RGB2GRAY 的定點公式：(9798 R + 19235 G + 3735 B + 16384) >> 15。
 *   在這台 PC 的 OpenCV 4.14.0 上對全部 2^24 種 RGB 逐一比對過，完全相同（P4 報告）。
 * 所有閘門只用純量整數／浮點運算；板上用 -O2 -mcpu=cortex-m55+nomve+nodsp 編譯（不用 Helium、不用 DSP 打包指令）。
 */
#ifndef GATE_IMG_H
#define GATE_IMG_H

#include <stdint.h>

#define GATE_W 320
#define GATE_H 320

#ifdef GATE_Y8
#define GATE_BPP 1
static inline int gate_luma(const uint8_t *img, int y, int x) { return img[y * GATE_W + x]; }
#else
#define GATE_BPP 3
static inline int gate_luma(const uint8_t *img, int y, int x)
{
    const uint8_t *p = img + (y * GATE_W + x) * 3;
    return (p[0] * 9798 + p[1] * 19235 + p[2] * 3735 + 16384) >> 15;
}
#endif

/* 位元計數（SWAR，純整數運算；不用 popcount 指令或函式庫） */
static inline int gate_popcount32(uint32_t v)
{
    v = v - ((v >> 1) & 0x55555555u);
    v = (v & 0x33333333u) + ((v >> 2) & 0x33333333u);
    v = (v + (v >> 4)) & 0x0F0F0F0Fu;
    return (int)((v * 0x01010101u) >> 24);
}

/* 偵測框：letterbox 320 輸入上的正規化座標 [x1, y1, x2, y2]（float32，和 PC 快取相同） */
typedef struct {
    float x1, y1, x2, y2;
} gate_box_t;

#endif
