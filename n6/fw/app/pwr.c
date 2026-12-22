/* P10 前置（計畫書 4.6.0）：GPIO 階段標記、TIM2 每幀喚醒、HPDMA 搬影格，以及自我測試（MODE_PWRTEST）。說明見 pwr.h。 */
#include <string.h>
#include "bench.h"
#include "pwr.h"
#include "mcu_cache.h"

/* ---------------- GPIO 階段標記 ---------------- */
#define PH_PIN0 GPIO_PIN_9    /* D3 */
#define PH_PIN1 GPIO_PIN_10   /* D5 */
#define PH_PIN2 GPIO_PIN_13   /* D6 */
#define PH_PINS (PH_PIN0 | PH_PIN1 | PH_PIN2)

uint32_t g_ph_bsrr[8];

void pwr_gpio_init(void)
{
    __HAL_RCC_GPIOE_CLK_ENABLE();
    __HAL_RCC_GPIOE_CLK_SLEEP_ENABLE();
    for (uint32_t c = 0; c < 8; c++) {
        uint32_t set = ((c & 1u) ? PH_PIN0 : 0u) | ((c & 2u) ? PH_PIN1 : 0u) | ((c & 4u) ? PH_PIN2 : 0u);
        g_ph_bsrr[c] = set | ((PH_PINS & ~set) << 16);
    }
    PH_PORT->BSRR = (uint32_t)PH_PINS << 16;   /* 先拉低，再設成輸出，避免設定時出現假的碼 */
    GPIO_InitTypeDef g;
    memset(&g, 0, sizeof(g));
    g.Pin = PH_PINS;
    g.Mode = GPIO_MODE_OUTPUT_PP;
    g.Pull = GPIO_NOPULL;
    g.Speed = GPIO_SPEED_FREQ_LOW;
    HAL_GPIO_Init(PH_PORT, &g);
    phase(PH_IDLE);
}

/* 周邊狀態（2026-12-22 使用者定：LCD 和背光全程關閉、相機模組拔掉）。韌體從不初始化 LTDC、DCMIPP、CSI；
 * LCD 的兩支控制腳重置後是高阻抗、狀態看板上的上下拉（UM3300 沒寫），所以主動拉低：
 * PQ3 = LCD_ON/OFF、PQ6 = LCD_BL_CTRL（UM3300 Table 16／24；ST 範例 DCMIPP_ContinuousMode 拉高 = LCD 開、背光 100%） */
void periph_off(void)
{
    __HAL_RCC_GPIOQ_CLK_ENABLE();
    GPIOQ->BSRR = (uint32_t)(GPIO_PIN_3 | GPIO_PIN_6) << 16;   /* 先寫低，再設成輸出，避免設定瞬間拉高 */
    GPIO_InitTypeDef g;
    memset(&g, 0, sizeof(g));
    g.Pin = GPIO_PIN_3 | GPIO_PIN_6;
    g.Mode = GPIO_MODE_OUTPUT_PP;
    g.Pull = GPIO_NOPULL;
    g.Speed = GPIO_SPEED_FREQ_LOW;
    HAL_GPIO_Init(GPIOQ, &g);
}

uint32_t pwr_gpio_read(void)
{
    uint32_t idr = PH_PORT->IDR;
    return ((idr & PH_PIN0) ? 1u : 0u) | ((idr & PH_PIN1) ? 2u : 0u) | ((idr & PH_PIN2) ? 4u : 0u);
}

/* ---------------- TIM2 ---------------- */
#define TIM_TARGET_HZ 10000000u
static uint32_t g_tim_hz, g_timg_hz, tim_last;
static uint64_t tim_acc;
static volatile uint32_t tim_flag;

void tim_init(void)
{
    __HAL_RCC_TIM2_CLK_ENABLE();
    __HAL_RCC_TIM2_CLK_SLEEP_ENABLE();
    g_timg_hz = HAL_RCC_GetSysClockFreq() >> LL_RCC_GetTIMPrescaler();
    TIM2->CR1 = 0;
    TIM2->DIER = 0;
    TIM2->PSC = g_timg_hz / TIM_TARGET_HZ - 1u;
    TIM2->ARR = 0xFFFFFFFFu;
    TIM2->CNT = 0;
    TIM2->EGR = TIM_EGR_UG;
    TIM2->SR = 0;
    TIM2->CR1 = TIM_CR1_CEN;
    g_tim_hz = g_timg_hz / (TIM2->PSC + 1u);
    tim_last = TIM2->CNT;
    tim_acc = 0;
    NVIC_SetPriority(TIM2_IRQn, 5);
    NVIC_ClearPendingIRQ(TIM2_IRQn);
    NVIC_EnableIRQ(TIM2_IRQn);
}

uint32_t tim_hz(void) { return g_tim_hz; }

uint64_t tnow(void)
{
    uint32_t c = TIM2->CNT;
    tim_acc += (uint32_t)(c - tim_last);
    tim_last = c;
    return tim_acc;
}

void TIM2_IRQHandler(void)
{
    if (TIM2->SR & TIM_SR_CC1IF) {
        TIM2->SR = ~TIM_SR_CC1IF;
        tim_flag = 1;
    }
}

void tim_wait_until(uint64_t t)
{
    uint64_t n = tnow();
    if (t <= n)
        return;
    uint64_t d = t - n;
    if (d < 32u || d > 0x7FFFFFFFu) {         /* 太近（比較值可能來不及設）或超出範圍：忙等 */
        while (tnow() < t) {
        }
        return;
    }
    tim_flag = 0;
    TIM2->CCR1 = tim_last + (uint32_t)d;      /* tim_last 是 tnow() 剛讀到的 CNT */
    TIM2->SR = ~TIM_SR_CC1IF;
    TIM2->DIER |= TIM_DIER_CC1IE;
    __disable_irq();                          /* 檢查旗標和 WFI 之間不能被中斷插進來，不然會睡過頭 */
    while (!tim_flag) {
        __WFI();
        __enable_irq();
        __ISB();
        __disable_irq();
    }
    __enable_irq();
    TIM2->DIER &= ~TIM_DIER_CC1IE;
    while (tnow() < t) {
    }
}

/* ---------------- HPDMA1 channel 12 ---------------- */
static DMA_HandleTypeDef hdma;
static volatile uint32_t dma_done, dma_err_n;
static int dma_ok;

static void dma_cplt(DMA_HandleTypeDef *h) { (void)h; dma_done = 1; }
static void dma_fail(DMA_HandleTypeDef *h) { (void)h; dma_err_n++; dma_done = 1; }

void HPDMA1_Channel12_IRQHandler(void) { HAL_DMA_IRQHandler(&hdma); }

int dma_init(void)
{
    __HAL_RCC_HPDMA1_CLK_ENABLE();
    __HAL_RCC_HPDMA1_CLK_SLEEP_ENABLE();
    memset(&hdma, 0, sizeof(hdma));
    hdma.Instance = HPDMA1_Channel12;
    hdma.Init.Request = DMA_REQUEST_SW;
    hdma.Init.BlkHWRequest = DMA_BREQ_SINGLE_BURST;
    hdma.Init.Direction = DMA_MEMORY_TO_MEMORY;
    hdma.Init.SrcInc = DMA_SINC_INCREMENTED;
    hdma.Init.DestInc = DMA_DINC_INCREMENTED;
    hdma.Init.SrcDataWidth = DMA_SRC_DATAWIDTH_DOUBLEWORD;
    hdma.Init.DestDataWidth = DMA_DEST_DATAWIDTH_DOUBLEWORD;
    hdma.Init.Priority = DMA_HIGH_PRIORITY;
    hdma.Init.SrcBurstLength = 16;
    hdma.Init.DestBurstLength = 16;
    hdma.Init.TransferAllocatedPort = DMA_SRC_ALLOCATED_PORT0 | DMA_DEST_ALLOCATED_PORT0;
    hdma.Init.TransferEventMode = DMA_TCEM_REPEATED_BLOCK_TRANSFER;
    hdma.Init.Mode = DMA_NORMAL;
    if (HAL_DMA_Init(&hdma) != HAL_OK)
        return -1;
    if (HAL_DMA_ConfigChannelAttributes(&hdma, DMA_CHANNEL_PRIV | DMA_CHANNEL_SEC | DMA_CHANNEL_SRC_SEC |
                                                   DMA_CHANNEL_DEST_SEC) != HAL_OK)
        return -2;
    DMA_IsolationConfigTypeDef iso;
    iso.CidFiltering = DMA_ISOLATION_ON;
    iso.StaticCid = DMA_CHANNEL_STATIC_CID_1;
    if (HAL_DMA_SetIsolationAttributes(&hdma, &iso) != HAL_OK)
        return -3;
    hdma.XferCpltCallback = dma_cplt;
    hdma.XferErrorCallback = dma_fail;
    NVIC_SetPriority(HPDMA1_Channel12_IRQn, 5);
    NVIC_ClearPendingIRQ(HPDMA1_Channel12_IRQn);
    NVIC_EnableIRQ(HPDMA1_Channel12_IRQn);
    dma_ok = 1;
    return 0;
}

uint32_t dma_errors(void) { return dma_err_n; }

int dma_frame_load(const clip_t *c, int k)
{
    if (!dma_ok)
        return -1;
    uint32_t row = (uint32_t)c->act_w * 3u;
    uint32_t dst_off = ((uint32_t)c->top * 320u + c->left) * 3u;
    if ((row & 7u) || (c->data_offset & 7u) || (c->frame_bytes & 7u) || (dst_off & 7u) || c->act_h == 0 || c->act_h > 320)
        return -2;                            /* 雙字組傳輸需要 8 位元組對齊（P5 的片段都符合） */
    DMA_RepeatBlockConfTypeDef rb;
    rb.RepeatCount = c->act_h;
    rb.SrcAddrOffset = 0;
    rb.DestAddrOffset = 0;
    rb.BlkSrcAddrOffset = 0;
    rb.BlkDestAddrOffset = (int32_t)((320u - c->act_w) * 3u);
    if (HAL_DMAEx_ConfigRepeatBlock(&hdma, &rb) != HAL_OK)   /* BRC 傳完會倒數到 0，每幀都要重設 */
        return -3;
    uint32_t src = CLIPS_BASE + c->data_offset + (uint32_t)k * c->frame_bytes;
    dma_done = 0;
    uint32_t e0 = dma_err_n;
    if (HAL_DMA_Start_IT(&hdma, src, (uint32_t)FRAMEBUF + dst_off, row) != HAL_OK)
        return -4;
    __disable_irq();
    while (!dma_done) {
        __WFI();
        __enable_irq();
        __ISB();
        __disable_irq();
    }
    __enable_irq();
    mcu_cache_clean_invalidate_range((uint32_t)FRAMEBUF, (uint32_t)FRAMEBUF + FRAME_BYTES);
    return dma_err_n != e0 ? -5 : 0;
}

void pwr_begin(void) { HAL_SuspendTick(); }
void pwr_end(void) { HAL_ResumeTick(); }

void pwr_mark(uint8_t id)
{
    uint32_t us = g_tim_hz / 1000000u;
    uint64_t t = tnow();
    phase(PH_SYNC);
    t += (uint64_t)MARK_SYNC_US * us;
    tim_wait_until(t);
    for (int b = 7; b >= 0; b--) {
        phase(((id >> b) & 1u) ? 5u : 4u);
        t += (uint64_t)MARK_BIT_US * us;
        tim_wait_until(t);
    }
    phase(PH_SYNC);
    t += (uint64_t)MARK_SYNC_US * us;
    tim_wait_until(t);
    phase(PH_IDLE);
}

/* ---------------- 自我測試（MODE_PWRTEST；在除錯器下跑） ----------------
 * 1. TIM2 頻率：DWT 忙等 100 ms 期間的 TIM2 計數。
 * 2. WFI 期間 DWT 有沒有在數：tim_wait_until 100 ms，比較 DWT 與 TIM2 的差。
 * 3. GPIO：寫入 0–7，從 IDR 讀回。
 * 4. 時間槽：SysTick 暫停，50 個 40 ms 時間槽，記錄延遲。
 * 5. DMA：每段片段取第 0、中間、最後一幀，DMA 版和 CPU 複製版的整個影格緩衝逐位元組比對，並記錄兩者時間。 */
typedef struct {
    uint32_t tim_hz, timg_hz, tim_psc, tim_arr;
    uint32_t cal_cyc, cal_tick, wfi_cyc, wfi_tick;
    uint32_t gpio_rd[8];
    uint32_t pace_n, pace_late_max, pace_late_sum, pace_rsv;
    uint32_t dma_init_ok, n_dma, systick_ctrl_in, systick_ctrl_after;
} pwrtest_hdr_t;

typedef struct {
    uint16_t clip, frame;
    uint32_t mismatch, dma_tick, dma_cyc, cpu_cyc;
    int32_t rc;
} dmatest_rec_t;

void run_pwrtest(const bench_cmd_t *cmd, bench_res_t *res, uint8_t *out)
{
    (void)cmd;
    pwrtest_hdr_t *h = (pwrtest_hdr_t *)out;
    memset(h, 0, sizeof(*h));
    h->tim_hz = g_tim_hz;
    h->timg_hz = g_timg_hz;
    h->tim_psc = TIM2->PSC;
    h->tim_arr = TIM2->ARR;
    h->dma_init_ok = (uint32_t)dma_ok;

    uint32_t c0 = cyc();
    uint64_t t0 = tnow();
    while ((uint32_t)(cyc() - c0) < res->cpu_hz / 10u) {
    }
    h->cal_tick = (uint32_t)(tnow() - t0);
    h->cal_cyc = cyc() - c0;

    h->systick_ctrl_in = SysTick->CTRL;
    pwr_begin();
    h->systick_ctrl_after = SysTick->CTRL;
    c0 = cyc();
    t0 = tnow();
    tim_wait_until(t0 + g_tim_hz / 10u);
    h->wfi_tick = (uint32_t)(tnow() - t0);
    h->wfi_cyc = cyc() - c0;

    for (uint32_t c = 0; c < 8; c++) {
        phase(c);
        for (volatile int i = 0; i < 200; i++) {
        }
        h->gpio_rd[c] = pwr_gpio_read();
    }
    phase(PH_IDLE);

    uint64_t s0 = tnow() + g_tim_hz / 100u;
    uint64_t p = g_tim_hz / 25u;
    for (uint32_t k = 0; k < 50; k++) {
        uint64_t slot = s0 + k * p;
        phase(PH_IDLE);
        tim_wait_until(slot);
        uint32_t late = (uint32_t)(tnow() - slot);
        phase(PH_AUX);
        if (late > h->pace_late_max)
            h->pace_late_max = late;
        h->pace_late_sum += late;
        h->pace_n++;
    }
    phase(PH_IDLE);

    dmatest_rec_t *r = (dmatest_rec_t *)(out + sizeof(pwrtest_hdr_t));
    int n = 0, nc = clips_count();
    for (int ci = 0; ci < nc; ci++) {
        clip_t cl;
        if (clip_get(ci, &cl) != 0)
            continue;
        int ks[3] = {0, (int)cl.n_frames / 2, (int)cl.n_frames - 1};
        for (int j = 0; j < 3; j++) {
            dmatest_rec_t *e = &r[n++];
            memset(e, 0, sizeof(*e));
            e->clip = (uint16_t)ci;
            e->frame = (uint16_t)ks[j];
            frame_prepare_pad();
            phase(PH_DMA);
            uint64_t a = tnow();
            uint32_t ca = cyc();
            e->rc = dma_frame_load(&cl, ks[j]);
            e->dma_cyc = cyc() - ca;
            e->dma_tick = (uint32_t)(tnow() - a);
            phase(PH_AUX);
            memcpy(NPURAM3, FRAMEBUF, FRAME_BYTES);
            frame_prepare_pad();
            ca = cyc();
            frame_load(&cl, ks[j]);
            e->cpu_cyc = cyc() - ca;
            uint32_t mm = 0;
            for (uint32_t i = 0; i < FRAME_BYTES; i++)
                mm += FRAMEBUF[i] != NPURAM3[i];
            e->mismatch = mm;
        }
    }
    phase(PH_IDLE);
    pwr_end();
    h->n_dma = (uint32_t)n;
    res->n_rec = (uint32_t)n;
    res->rec_bytes = sizeof(dmatest_rec_t);
    res->bytes = (uint32_t)(sizeof(pwrtest_hdr_t) + (size_t)n * sizeof(dmatest_rec_t));
    res->info[0] = sizeof(pwrtest_hdr_t);
    res->err = dma_errors();
    res->status = 1;
}

/* ---------------- 持續負載（MODE_PWRHOLD，說明見 pwr.h） ---------------- */
void run_pwrhold(const bench_cmd_t *cmd, bench_res_t *res, uint8_t *out)
{
    (void)out;
    int kind = cmd->args[0];
    int sec = cmd->args[1];
    uint32_t code = (uint32_t)cmd->args[2] & 7u;
    clip_t cl;
    if (kind < 0 || kind > 3 || sec < 1 || sec > 600) { res->status = 0xB101; return; }
    if (kind != 0 && clip_get(cmd->args[3], &cl) != 0) { res->status = 0xB102; return; }
    uint64_t thz = tim_hz();
    uint32_t n_det = 0, n_frames = 0, npu_err = 0, dma_err = 0, late_max = 0;
    uint64_t late_sum = 0;
    dets_t d;
    if (kind != 0) {
        frame_prepare_pad();
        if (kind == 1 && dma_frame_load(&cl, 0) != 0)
            dma_err++;
    }
    pwr_begin();
    uint64_t t0 = tnow() + thz / 100u;
    uint64_t tend = t0 + (uint64_t)sec * thz;
    if (kind == 0) {
        phase(code);
        for (uint64_t t = t0; t < tend; t += thz / 100u) {   /* 每 10 ms 喚醒一次（now64() 每 < 5 s 要呼叫一次） */
            tim_wait_until(t);
            now64();
        }
    } else if (kind == 1) {
        tim_wait_until(t0);
        while (tnow() < tend) {
            phase(PH_DET);
            npu_stage_a();
            if (npu_stage_b() != 0) npu_err++;
            npu_stage_c(&d);
            phase(PH_AUX);
            n_det++;
            now64();
        }
    } else {
        for (uint32_t k = 0;; k++) {
            uint64_t tslot = t0 + (uint64_t)k * thz * 1000u / cl.fps_milli;
            if (tslot >= tend)
                break;
            phase(PH_IDLE);
            tim_wait_until(tslot);
            uint32_t late = (uint32_t)(tnow() - tslot);
            late_sum += late;
            if (late > late_max) late_max = late;
            phase(PH_DMA);
            if (dma_frame_load(&cl, (int)(k % cl.n_frames)) != 0)
                dma_err++;
            if (kind == 2) {                  /* 類型 3（E5 底線）：只照幀率搬影格，不處理 */
                phase(PH_DET);
                npu_stage_a();
                if (npu_stage_b() != 0) npu_err++;
                npu_stage_c(&d);
                n_det++;
            }
            phase(PH_AUX);
            n_frames++;
            now64();
        }
    }
    uint64_t t1 = tnow();
    phase(PH_IDLE);
    pwr_end();
    res->n_rec = 0;
    res->bytes = 0;
    res->info[0] = (uint32_t)kind;
    res->info[1] = (uint32_t)sec;
    res->info[2] = code;
    res->info[3] = n_det;
    res->info[4] = n_frames;
    res->info[5] = late_max;
    res->info[6] = n_frames ? (uint32_t)(late_sum / n_frames) : 0;
    res->info[7] = (uint32_t)(t1 - t0);
    res->info[8] = (uint32_t)thz;
    res->info[9] = dma_err;
    res->info[10] = npu_err;
    res->info[11] = kind ? cl.fps_milli : 0;
    res->err = npu_err + dma_err;
    res->status = 1;
}
