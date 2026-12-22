/* 閘門長迴圈（MODE_GATELOOP，計畫書 4.6.4；2026-12-22 定案的做法）。
 *
 * 每個週期：準備（碼 5；需要上一幀的閘門在這裡用還在緩衝裡的上一幀算模板／參考）→ DMA 搬這一幀（碼 1）
 *   → 關鍵幀等準備（碼 5）→ WFI（碼 0，idle_us）→ 閘門連續跑（碼 2，burst_us）→ 下一幀。
 * 閘門段裡每次呼叫前都 dcache_cold()（和 E2 的單次量測相同：冷 D-cache、I-cache 保持），所以閘門段 = 冷快取準備＋閘門交錯；
 * PC 端每次能量 = (碼 2 純樣本平均 − 同段碼 0 純樣本平均) × E2 的單次時間（gate_sim/esl/power.py 的 inseg_delta）。
 * 閘門 0「只做冷快取準備」：閘門段只重複 dcache_cold()，用來驗證準備和閘門的功率差不多。
 *
 *   args[0] 閘門：0 冷快取準備、1 census 比對、2 census 取點、3 16×16 差分、4 Statues、5 kalman、6 orb_ncc 追蹤幀
 *   args[1] 秒數（1–900）；args[2] 片段；args[3] 閘門段 µs（0 = 20000）；args[4] WFI µs（0 = 20000）
 *   args[5] census K；args[6] band；args[7] d；args[8] min_dist×1000；args[9] 16×16 差分 pix；args[10] Statues pix；
 *   args[11] orb_ncc 每幾幀重設關鍵幀（0 = 30）；args[12] 每段閘門固定呼叫幾次（0 = 依時間；orb_ncc 一律 1 次，追蹤一次約 26 ms）
 *   payload（閘門 1、2、5、6 需要；和 E2 相同）：kalman 參數 10 個 double；每幀臉數 u8[T]（補到 4 的倍數）；每幀框 float[T][4][4]
 * 不做的事：E2 的 PMU 計數、逐幀紀錄（量測期間結果區只放表頭）。
 * info：閘門、秒數、週期數、有閘門段的週期數、呼叫次數、閘門段總時間（TIM2 tick，低／高 32 位元）、
 *   閘門部分週期數（DWT，低／高）、冷快取部分週期數（DWT，低／高）、TIM2 頻率、DMA 錯誤、關鍵幀次數、處理的臉數、
 *   實際時長（tick）、閘門段 µs、WFI µs、census 取點失敗次數、片段幀數 */
#include <string.h>
#include "bench.h"
#include "pwr.h"
#include "census.h"
#include "diff16.h"
#include "statues.h"
#include "kalman.h"
#include "orbroi.h"

enum { GL_COLD = 0, GL_CENSUS_VER = 1, GL_CENSUS_SEL = 2, GL_DIFF16 = 3, GL_STATUES = 4, GL_KALMAN = 5, GL_ORB = 6 };

static void load_boxes(const uint8_t *nbox, const float *boxes, int k, gate_box_t *bx, int *n)
{
    int m = nbox ? (nbox[k] > 4 ? 4 : nbox[k]) : 0;
    for (int i = 0; i < m; i++) {
        const float *b = boxes + ((size_t)k * 4 + i) * 4;
        bx[i].x1 = b[0]; bx[i].y1 = b[1]; bx[i].x2 = b[2]; bx[i].y2 = b[3];
    }
    *n = m;
}

void run_gateloop(const bench_cmd_t *cmd, bench_res_t *res, uint8_t *out)
{
    (void)out;
    static census_face_t face[4], prevf[4];
    static kf_t kf;
    static uint8_t s16cur[256], s16ref[256];
    const int gate = cmd->args[0], sec = cmd->args[1];
    clip_t cl;
    if (gate < GL_COLD || gate > GL_ORB || sec < 1 || sec > 900) { res->status = 0xD101; return; }
    if (clip_get(cmd->args[2], &cl) != 0) { res->status = 0xD102; return; }
    const uint32_t burst_us = cmd->args[3] > 0 ? (uint32_t)cmd->args[3] : 20000u;
    const uint32_t idle_us = cmd->args[4] > 0 ? (uint32_t)cmd->args[4] : 20000u;
    const int K = cmd->args[5], band = cmd->args[6], d = cmd->args[7];
    const float min_dist = (float)cmd->args[8] / 1000.f;
    const int pix16 = cmd->args[9], pixst = cmd->args[10];
    const int rekey = cmd->args[11] > 0 ? cmd->args[11] : 30;
    const uint32_t fixed_calls = gate == GL_ORB ? 1u : (cmd->args[12] > 0 ? (uint32_t)cmd->args[12] : 0u);
    const int T = (int)cl.n_frames;
    const int need_boxes = gate == GL_CENSUS_VER || gate == GL_CENSUS_SEL || gate == GL_KALMAN || gate == GL_ORB;
    const uint8_t *nbox = NULL;
    const float *boxes = NULL;
    if (need_boxes) {
        uint32_t want = 80u + (((uint32_t)T + 3u) & ~3u) + (uint32_t)T * 64u;
        if (cmd->payload_bytes < want) { res->status = 0xD103; return; }
        const uint8_t *pl = BENCH_IN + sizeof(bench_cmd_t);
        double kp[10];
        memcpy(kp, pl, sizeof(kp));
        kf_init(&kf, kp[0], kp[1], kp[2], kp[3], kp[4], kp[5], kp[6], kp[7], (int)kp[8], (int)kp[9]);
        nbox = pl + 80;
        boxes = (const float *)(pl + 80 + (((uint32_t)T + 3u) & ~3u));
    }
    if ((gate == GL_CENSUS_VER || gate == GL_CENSUS_SEL) && (K < 1 || K > CENSUS_KMAX)) { res->status = 0xD104; return; }

    /* Statues 暫存：和 E2 相同的位置（結果區後段；這個模式不寫逐幀紀錄） */
    uint8_t *scr = BENCH_OUT + 0x20000u;
    uint8_t *st_prev = scr, *st_cur = scr + STATUES_N, *smask = scr + 2 * STATUES_N;
    uint16_t *sstack = (uint16_t *)(scr + 3 * STATUES_N);

    const uint64_t thz = tim_hz();
    const uint64_t burst_t = (uint64_t)burst_us * thz / 1000000u, idle_t = (uint64_t)idle_us * thz / 1000000u;
    uint32_t n_cyc = 0, n_burst = 0, n_calls = 0, dma_err = 0, n_key = 0, n_faces = 0, sel_fail = 0;
    uint64_t burst_ticks = 0, gate_cyc = 0, cold_cyc = 0;
    volatile uint32_t sink = 0;
    int nprev = 0;

    frame_prepare_pad();
    if (dma_frame_load(&cl, T - 1) != 0)      /* 第一個週期的「上一幀」 */
        dma_err++;
    int kprev = T - 1;
    pwr_begin();
    const uint64_t t0 = tnow();
    const uint64_t tend = t0 + (uint64_t)sec * thz;
    for (int k = 0; tnow() < tend; k = (k + 1) % T) {
        gate_box_t bx[4], bp[4];
        int n, np_;
        load_boxes(nbox, boxes, k, bx, &n);
        load_boxes(nbox, boxes, kprev, bp, &np_);

        /* 準備（上一幀還在緩衝裡） */
        phase(PH_AUX);
        const uint8_t *img = FRAMEBUF;
        if (gate == GL_CENSUS_VER) {
            nprev = 0;
            for (int i = 0; i < np_; i++) {
                if (census_select(img, &bp[i], K, band, min_dist, CENSUS_SCRATCH, &prevf[nprev]) < 0) sel_fail++;
                else nprev++;
            }
        } else if (gate == GL_DIFF16) {
            diff16_small(img, s16ref);
        } else if (gate == GL_STATUES) {
            statues_y160(img, st_prev);
        }
        phase(PH_DMA);
        if (dma_frame_load(&cl, k) != 0)
            dma_err++;
        phase(PH_AUX);
        int do_burst = 1;
        if (gate == GL_ORB) {
            if (k % rekey == 0) {             /* 關鍵幀（呼叫偵測器之後的處理）：不算進閘門段，這個週期不跑閘門 */
                orb_work_t w;
                orbroi_keyframe(img, bx, n, &w);
                n_key++;
                do_burst = 0;
            } else if (orbroi_nface() == 0) {
                do_burst = 0;
            }
        } else if (gate == GL_CENSUS_VER) {
            do_burst = nprev > 0;
        } else if (gate == GL_CENSUS_SEL) {
            do_burst = n > 0;
        }

        phase(PH_IDLE);
        tim_wait_until(tnow() + idle_t);

        if (do_burst) {
            phase(PH_GATE);
            const uint64_t tb = tnow();
            uint32_t calls = 0;
            for (;;) {
                uint32_t c0 = cyc();
                dcache_cold();
                uint32_t c1 = cyc();
                switch (gate) {
                case GL_CENSUS_VER:
                    for (int i = 0; i < nprev; i++) sink += (uint32_t)census_fails(img, &prevf[i], prevf[i].n, d, 0);
                    n_faces += (uint32_t)nprev;
                    break;
                case GL_CENSUS_SEL:
                    for (int i = 0; i < n; i++) {
                        int m = census_select(img, &bx[i], K, band, min_dist, CENSUS_SCRATCH, &face[i]);
                        if (m < 0) sel_fail++; else sink += (uint32_t)m;
                    }
                    n_faces += (uint32_t)n;
                    break;
                case GL_DIFF16:
                    diff16_small(img, s16cur);
                    sink += (uint32_t)diff16_count(s16cur, s16ref, NULL, pix16);
                    break;
                case GL_STATUES:
                    statues_y160(img, st_cur);
                    sink += (uint32_t)statues_maxarea(st_prev, st_cur, pixst, 0, smask, sstack);
                    break;
                case GL_KALMAN:                /* 每次 = E2 的一幀：預測＋用這一幀的框更新 */
                    sink += (uint32_t)kf_step(&kf);
                    kf_update(&kf, bx, n);
                    n_faces += (uint32_t)n;
                    break;
                case GL_ORB: {
                    orb_work_t w;
                    g_orb_cap = NULL;
                    float r = orbroi_track(img, &w);
                    sink += (uint32_t)(r > 0.f);
                    n_faces += (uint32_t)orbroi_nface();
                    break;
                }
                default:                       /* GL_COLD：只做冷快取準備 */
                    break;
                }
                uint32_t c2 = cyc();
                cold_cyc += (uint32_t)(c1 - c0);
                gate_cyc += (uint32_t)(c2 - c1);
                calls++;
                if (fixed_calls ? calls >= fixed_calls : (tnow() - tb) >= burst_t)
                    break;
            }
            burst_ticks += tnow() - tb;
            n_calls += calls;
            n_burst++;
        }
        n_cyc++;
        kprev = k;
        now64();
    }
    const uint64_t t1 = tnow();
    phase(PH_IDLE);
    pwr_end();
    (void)sink;
    res->n_rec = 0;
    res->bytes = 0;
    res->info[0] = (uint32_t)gate;
    res->info[1] = (uint32_t)sec;
    res->info[2] = n_cyc;
    res->info[3] = n_burst;
    res->info[4] = n_calls;
    res->info[5] = (uint32_t)burst_ticks;
    res->info[6] = (uint32_t)(burst_ticks >> 32);
    res->info[7] = (uint32_t)gate_cyc;
    res->info[8] = (uint32_t)(gate_cyc >> 32);
    res->info[9] = (uint32_t)cold_cyc;
    res->info[10] = (uint32_t)(cold_cyc >> 32);
    res->info[11] = (uint32_t)thz;
    res->info[12] = dma_err;
    res->info[13] = n_key;
    res->info[14] = n_faces;
    res->info[15] = (uint32_t)(t1 - t0);
    res->info[16] = burst_us;
    res->info[17] = idle_us;
    res->info[18] = sel_fail;
    res->info[19] = (uint32_t)T;
    res->err = dma_err + sel_fail;
    res->status = 1;
}
