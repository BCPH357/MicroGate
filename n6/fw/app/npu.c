/* 偵測器（YOLOv8n-Face 320 INT8，部署版編譯）。初始化與每次推論的步驟照 ST NPU_Validation（ai_wrapper_ATON_ST_AI.c）：
 *   階段 a：輸入範圍 D-cache clean+invalidate、輸出範圍 invalidate、NPU cache invalidate
 *   階段 b：stai_network_run（ASYNC）＋ WFE 迴圈，直到 STAI_DONE
 *   階段 c：輸出 int8 [5, 2100] 反量化、解碼、NMS（post.c）
 * 輸入緩衝由應用程式提供（--no-inputs-allocation）：直接指向 FRAMEBUF，NPU 讀 AXISRAM2 裡的 RGB888 影格。 */
#include <string.h>
#include "bench.h"
#include "ll_aton.h"
#include "ll_aton_runtime.h"
#include "ll_aton_osal.h"
#include "mcu_cache.h"
#include "npu_cache.h"
#include "stai.h"
#include "stai_network.h"

STAI_NETWORK_CONTEXT_DECLARE(network, STAI_NETWORK_CONTEXT_SIZE)

static int8_t *out_ptr;
static const uint32_t OUT_BYTES = 5u * 2100u;

int npu_init(void)
{
    npu_cache_invalidate();
    mcu_cache_clean_invalidate();
    uint32_t t = ATON_CLKCTRL_CTRL_GET(0);
    t = ATON_CLKCTRL_CTRL_SET_CLR(t, 1);
    ATON_CLKCTRL_CTRL_SET(0, t);
    if (stai_runtime_init() != STAI_SUCCESS)
        return -1;
    if (stai_network_init(network) != STAI_SUCCESS)
        return -2;
    stai_ptr in = (stai_ptr)FRAMEBUF;
    if (stai_network_set_inputs(network, &in, 1) != STAI_SUCCESS)
        return -3;
    stai_ptr outs[1];
    stai_size n = 1;
    if (stai_network_get_outputs(network, outs, &n) != STAI_SUCCESS || n != 1)
        return -4;
    out_ptr = (int8_t *)outs[0];
    return 0;
}

const int8_t *npu_output(void) { return out_ptr; }

void npu_stage_a(void)
{
    mcu_cache_clean_invalidate_range((uint32_t)FRAMEBUF, (uint32_t)FRAMEBUF + FRAME_BYTES);
    mcu_cache_invalidate_range((uint32_t)out_ptr, (uint32_t)out_ptr + OUT_BYTES);
    npu_cache_invalidate();
}

int npu_stage_b(void)
{
    stai_ext_network_new_inference(network);
    stai_return_code rc = stai_network_run(network, STAI_MODE_ASYNC);
    do {
        if (rc == STAI_RUNNING_WFE)
            LL_ATON_OSAL_WFE();
        rc = stai_ext_network_run_continue(network);
    } while (rc != STAI_DONE && rc != STAI_SUCCESS);
    return rc == STAI_DONE ? 0 : -1;
}

void npu_stage_c(dets_t *d)
{
    mcu_cache_invalidate_range((uint32_t)out_ptr, (uint32_t)out_ptr + OUT_BYTES);
    post_decode(out_ptr, d);
}
