/* 重播片段（P5 的 flash 映像，燒在 0x70100000，記憶體映射讀取）。
 * 搬影格用 CPU（逐列 memcpy 到預填 114 的緩衝區中間），搬完 clean + invalidate 影格區域：之後閘門與 NPU 看到的快取狀態
 * 和「DMA／DCMIPP 剛寫入」相同（計畫書 0.3）。搬影格的時間另外記錄、各方法相同。 */
#include <string.h>
#include "bench.h"
#include "mcu_cache.h"

typedef struct __attribute__((packed)) {
    char magic[8];
    uint32_t version, n_clips;
    uint16_t fw, fh;
    uint8_t pad;
} img_hdr_t;

typedef struct __attribute__((packed)) {
    char name[24];
    uint32_t fps, n_frames;
    uint16_t act_w, act_h, left, top;
    uint32_t frame_bytes, data_offset;
} img_clip_t;

int clips_count(void)
{
    const img_hdr_t *h = (const img_hdr_t *)CLIPS_BASE;
    if (memcmp(h->magic, "N6CLIPS", 7) != 0 || h->version != 1 || h->fw != 320 || h->fh != 320 || h->pad != 114)
        return -1;
    return (int)h->n_clips;
}

int clip_get(int i, clip_t *c)
{
    if (i < 0 || i >= clips_count())
        return -1;
    const img_clip_t *e = (const img_clip_t *)(CLIPS_BASE + 32u + 64u * (uint32_t)i);
    memcpy(c->name, e->name, 24);
    c->fps_milli = e->fps;
    c->n_frames = e->n_frames;
    c->act_w = e->act_w;
    c->act_h = e->act_h;
    c->left = e->left;
    c->top = e->top;
    c->frame_bytes = e->frame_bytes;
    c->data_offset = e->data_offset;
    return 0;
}

void frame_prepare_pad(void)
{
    memset(FRAMEBUF, 114, FRAME_BYTES);
    mcu_cache_clean_invalidate_range((uint32_t)FRAMEBUF, (uint32_t)FRAMEBUF + FRAME_BYTES);
}

void frame_load(const clip_t *c, int k)
{
    const uint8_t *src = (const uint8_t *)(CLIPS_BASE + c->data_offset + (uint32_t)k * c->frame_bytes);
    uint32_t row = (uint32_t)c->act_w * 3u;
    if (c->act_w == 320 && c->left == 0) {
        memcpy(FRAMEBUF + (uint32_t)c->top * 320u * 3u, src, c->frame_bytes);
    } else {
        for (uint32_t y = 0; y < c->act_h; y++)
            memcpy(FRAMEBUF + ((c->top + y) * 320u + c->left) * 3u, src + y * row, row);
    }
    mcu_cache_clean_invalidate_range((uint32_t)FRAMEBUF, (uint32_t)FRAMEBUF + FRAME_BYTES);
}
