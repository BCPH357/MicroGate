/* VIGIL 閘門板上量測。一段重播片段逐幀：
 *   影格搬進緩衝（不計時，和 E2 相同：CPU 複製後 clean+invalidate，模擬 DMA 剛寫入）
 *   D-cache 整個 clean+invalidate（冷快取，和 E2 相同），然後一條龍、中間不清快取：
 *     down   vigil_down80：320×320×3 → 80×80×3（每 4×4 整數平均）
 *     pack   vigil_pack：NPU 輸入 80×80×6（目前幀、和前一幀的差）
 *     sa     輸入範圍 D-cache clean+invalidate、輸出範圍 invalidate、NPU cache invalidate（和偵測器的階段 a 相同）
 *     npu    stai_vigil_run（ASYNC）＋ WFE，直到完成（卷積段＋全域平均池化）
 *     head   輸出 invalidate、反量化、線性層（z = w·feat + b）
 *   「硬體免費縮圖」情境的對照量測（各自冷快取）：
 *     d16cmp 16×16 差分只做比對（兩張 16×16 縮圖已經在記憶體裡）
 *     stpost Statues 去掉 160×160 縮圖之後的部分（前後幀相減＋4 連通標記，不提早結束）
 *   不計時：80×80 縮圖的 FNV-1a 雜湊（和 PC 的 rgb80 快取比對是否逐位元相同）、NPU 輸出 64 個 int8。
 * args[0] 片段、args[1] 最多幾幀、args[2] 16×16 差分 pix、args[3] Statues pix
 * payload：w[64] float、b float（線性層；年齡項在 PC 端加） */
#include <string.h>
#include "vbench.h"
#include "diff16.h"
#include "statues.h"
#include "vigil_gate.h"
#include "ll_aton.h"
#include "ll_aton_runtime.h"
#include "ll_aton_osal.h"
#include "mcu_cache.h"
#include "npu_cache.h"
#include "stai.h"
#include "stai_vigil.h"

STAI_NETWORK_CONTEXT_DECLARE(vnet, STAI_VIGIL_CONTEXT_SIZE)

#define VIN ((uint8_t *)NPURAM3)
static int8_t *vout;
static const float OUT_SCALE[] = STAI_VIGIL_OUT_1_SCALES;
static const int16_t OUT_ZP[] = STAI_VIGIL_OUT_1_OFFSETS;

int vigil_npu_init(void)
{
    npu_cache_invalidate();
    mcu_cache_clean_invalidate();
    uint32_t t = ATON_CLKCTRL_CTRL_GET(0);
    t = ATON_CLKCTRL_CTRL_SET_CLR(t, 1);
    ATON_CLKCTRL_CTRL_SET(0, t);
    if (stai_runtime_init() != STAI_SUCCESS)
        return -1;
    if (stai_vigil_init(vnet) != STAI_SUCCESS)
        return -2;
    stai_ptr in = (stai_ptr)VIN;
    if (stai_vigil_set_inputs(vnet, &in, 1) != STAI_SUCCESS)
        return -3;
    stai_ptr outs[1];
    stai_size n = 1;
    if (stai_vigil_get_outputs(vnet, outs, &n) != STAI_SUCCESS || n != 1)
        return -4;
    vout = (int8_t *)outs[0];
    return 0;
}

typedef struct {
    uint32_t frame;
    uint32_t down_cyc, down_ref, pack_cyc, sa_cyc, npu_cyc, head_cyc, chain_ref;
    uint32_t d16cmp_cyc, stpost_cyc, st_area, d16_cnt;
    uint32_t hash80, rc;
    float z;
    int8_t q[64];
    uint32_t pad[1];
} vrec_t;                          /* 128 B */

static uint32_t fnv1a(const uint8_t *p, uint32_t n)
{
    uint32_t h = 2166136261u;
    for (uint32_t i = 0; i < n; i++) {
        h ^= p[i];
        h *= 16777619u;
    }
    return h;
}

void run_vigil(const bench_cmd_t *cmd, bench_res_t *res, uint8_t *out)
{
    static uint8_t cur80[VIGIL_SMALL_BYTES], prev80[VIGIL_SMALL_BYTES];
    static uint8_t s16cur[256], s16ref[256];
    static float w[64];
    clip_t cl;
    if (clip_get(cmd->args[0], &cl) != 0) { res->status = 0xE701; return; }
    int nf = (cmd->args[1] > 0 && cmd->args[1] < (int)cl.n_frames) ? cmd->args[1] : (int)cl.n_frames;
    int pix16 = cmd->args[2], pixst = cmd->args[3];
    const uint8_t *pl = BENCH_IN + sizeof(bench_cmd_t);
    memcpy(w, pl, sizeof(w));
    float b;
    memcpy(&b, pl + sizeof(w), sizeof(b));
    if ((uint32_t)nf * sizeof(vrec_t) > BENCH_OUT_SZ - 0x1000u) { res->status = 0xE702; return; }

    uint8_t *y160a = NPURAM6, *y160b = NPURAM6 + STATUES_N, *smask = NPURAM6 + 2 * STATUES_N;
    uint16_t *sstack = (uint16_t *)(NPURAM6 + 3 * STATUES_N);
    uint8_t *st_prev = y160a, *st_cur = y160b;
    vrec_t *rec = (vrec_t *)out;
    frame_prepare_pad();
    for (int k = 0; k < nf; k++) {
        vrec_t *r = &rec[k];
        memset(r, 0, sizeof(*r));
        r->frame = (uint32_t)k;
        frame_load(&cl, k);

        /* VIGIL 一條龍（冷快取開始） */
        dcache_cold();
        pmu_reset();
        uint32_t c0 = cyc();
        vigil_down80(FRAMEBUF, cur80);
        uint32_t c1 = cyc();
        r->down_ref = pmu_refill();
        vigil_pack(cur80, k ? prev80 : cur80, VIN);
        uint32_t c2 = cyc();
        mcu_cache_clean_invalidate_range((uint32_t)VIN, (uint32_t)VIN + VIGIL_IN_BYTES);
        mcu_cache_invalidate_range((uint32_t)vout, (uint32_t)vout + 64u);
        npu_cache_invalidate();
        uint32_t c3 = cyc();
        stai_ext_vigil_new_inference(vnet);
        stai_return_code rc = stai_vigil_run(vnet, STAI_MODE_ASYNC);
        do {
            if (rc == STAI_RUNNING_WFE)
                LL_ATON_OSAL_WFE();
            rc = stai_ext_vigil_run_continue(vnet);
        } while (rc != STAI_DONE && rc != STAI_SUCCESS);
        uint32_t c4 = cyc();
        mcu_cache_invalidate_range((uint32_t)vout, (uint32_t)vout + 64u);
        float z = vigil_head(vout, OUT_SCALE[0], OUT_ZP[0], w, b);
        uint32_t c5 = cyc();
        r->chain_ref = pmu_refill();
        r->down_cyc = c1 - c0;
        r->pack_cyc = c2 - c1;
        r->sa_cyc = c3 - c2;
        r->npu_cyc = c4 - c3;
        r->head_cyc = c5 - c4;
        r->rc = (uint32_t)rc;
        r->z = z;
        memcpy(r->q, vout, 64);
        r->hash80 = fnv1a(cur80, VIGIL_SMALL_BYTES);
        memcpy(prev80, cur80, VIGIL_SMALL_BYTES);

        /* 16×16 差分：只量比對 */
        diff16_small(FRAMEBUF, s16cur);
        dcache_cold();
        c0 = cyc();
        int cnt = diff16_count(s16cur, k ? s16ref : s16cur, NULL, pix16);
        r->d16cmp_cyc = cyc() - c0;
        r->d16_cnt = (uint32_t)cnt;
        memcpy(s16ref, s16cur, 256);

        /* Statues：只量縮圖之後的部分 */
        statues_y160(FRAMEBUF, st_cur);
        dcache_cold();
        c0 = cyc();
        int area = statues_maxarea(k ? st_prev : st_cur, st_cur, pixst, 0, smask, sstack);
        r->stpost_cyc = cyc() - c0;
        r->st_area = (uint32_t)area;
        uint8_t *tt = st_prev; st_prev = st_cur; st_cur = tt;
    }
    res->n_rec = (uint32_t)nf;
    res->rec_bytes = sizeof(vrec_t);
    res->bytes = (uint32_t)nf * sizeof(vrec_t);
    res->info[0] = cl.n_frames;
    res->info[1] = (uint32_t)(OUT_ZP[0]);
    memcpy(&res->info[2], &OUT_SCALE[0], 4);
    res->status = 1;
}
