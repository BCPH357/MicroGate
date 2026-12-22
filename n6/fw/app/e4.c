/* E4：端到端重播（計畫書 4.5）。一次跑一段片段、一個方法，重播 n_rep 次。
 *   args[0] 片段序號；args[1] 方法：0–5 = policy kind（every／fixed／fixed_E／fdiff_T／C+D*／census A），9 = orb_ncc；
 *   args[2] 重播次數；args[3] 1 = 依原生幀率排時間槽；args[4] 每段最多幾幀（0 = 全部）
 *   args[5] bit0 = P10 路徑（計畫書 4.6.0）：DMA 搬影格（CPU WFI 等傳完）、TIM2 比較中斷喚醒時間槽、量測期間暫停 SysTick、
 *           GPIO 階段標記。0 = P6–P9 原本的路徑（CPU 複製、SysTick 1 kHz 喚醒的 WFI），完全不變。
 *           bit1 = 功率量測（2026-12-22）：每幀紀錄都寫在同一格（覆蓋，不累積），每幀做的事不變，n_rep × 幀數不受結果區大小限制；
 *           呼叫次數、最大時間槽延遲另外記在 info[9..11]。
 *   payload：policy_cfg_t（48 B）；orb_ncc 另接每幀 PC 呼叫序列 called[T]、reason[T]（u8）
 * 每幀紀錄：原因、時間槽延遲、搬影格、閘門、NPU 三階段、關鍵幀處理，以及呼叫幀的偵測框；
 * P10 路徑另外用 TIM2（10 MHz）記錄時間槽延遲與搬影格時間（跨 WFI 的時間不能靠 DWT，見 pwr.h）。 */
#include <string.h>
#include "bench.h"
#include "policy.h"
#include "orbroi.h"
#include "pwr.h"

typedef struct {
    uint16_t frame;
    uint8_t rep, reason;
    uint32_t late, t_load, t_gate, t_a, t_b, t_c, t_key;
    uint32_t w_lk_iters, w_lk_pts, w_pyr_px;
    float ncc;
    dets_t d;                     /* 只在呼叫幀有內容 */
    uint32_t tim_late, tim_load;  /* P10 路徑：TIM2 tick；原本的路徑為 0 */
} e4_rec_t;

void run_e4(const bench_cmd_t *cmd, bench_res_t *res, uint8_t *out)
{
    static policy_t pol;
    clip_t cl;
    if (clip_get(cmd->args[0], &cl) != 0) { res->status = 0xE401; return; }
    int method = cmd->args[1], nrep = cmd->args[2] > 0 ? cmd->args[2] : 1, pace = cmd->args[3];
    int nf = (cmd->args[4] > 0 && cmd->args[4] < (int)cl.n_frames) ? cmd->args[4] : (int)cl.n_frames;
    int p10 = cmd->args[5] & 1, norec = (cmd->args[5] >> 1) & 1;
    const uint8_t *pl = BENCH_IN + sizeof(bench_cmd_t);
    policy_cfg_t pc;
    memcpy(&pc, pl, sizeof(pc));
    const uint8_t *pc_called = pl + 48, *pc_reason = pl + 48 + cl.n_frames;
    if (sizeof(policy_cfg_t) != 48) { res->status = 0xE402; return; }
    if (!norec && (size_t)nrep * (size_t)nf * sizeof(e4_rec_t) > BENCH_OUT_SZ - sizeof(bench_res_t)) { res->status = 0xE403; return; }

    e4_rec_t *rec = (e4_rec_t *)out;
    uint64_t period = (uint64_t)res->cpu_hz * 1000u / cl.fps_milli;
    uint64_t thz = tim_hz();
    int nr = 0, err = 0, dma_err = 0;
    uint32_t n_calls = 0, n_frames_run = 0, tim_late_max = 0;
    if (p10)
        pwr_begin();
    for (int rep = 0; rep < nrep; rep++) {
        frame_prepare_pad();
        if (method != 9)
            policy_init(&pol, &pc, CENSUS_SCRATCH);
        uint64_t t0 = now64() + (uint64_t)res->cpu_hz / 100u;   /* 10 ms 後開始第一個時間槽 */
        uint64_t tt0 = tnow() + thz / 100u;
        for (int k = 0; k < nf; k++) {
            e4_rec_t *r = norec ? &rec[0] : &rec[nr++];
            memset(r, 0, sizeof(*r));
            r->frame = (uint16_t)k;
            r->rep = (uint8_t)rep;
            uint32_t c0, c1;
            if (p10) {
                /* 時間槽 k = tt0 + k × (thz / fps)，每槽從 k 直接算，不累積捨入誤差 */
                uint64_t tslot = tt0 + (uint64_t)k * thz * 1000u / cl.fps_milli;
                phase(PH_IDLE);
                if (pace)
                    tim_wait_until(tslot);
                uint64_t ts = tnow();
                r->tim_late = pace ? (uint32_t)(ts - tslot) : 0;
                if (r->tim_late > tim_late_max) tim_late_max = r->tim_late;
                phase(PH_DMA);
                c0 = cyc();
                if (dma_frame_load(&cl, k) != 0)
                    dma_err++;
                c1 = cyc();
                r->tim_load = (uint32_t)(tnow() - ts);
                phase(PH_GATE);
            } else {
                uint64_t slot = t0 + (uint64_t)k * period;
                if (pace)
                    wait_until(slot);
                uint64_t st = now64();
                r->late = pace ? (uint32_t)(st - slot) : 0;
                c0 = cyc();
                frame_load(&cl, k);
                c1 = cyc();
            }
            int why;
            orb_work_t ow;
            memset(&ow, 0, sizeof(ow));
            if (method == 9) {
                why = pc_called[k] ? (pc_reason[k] ? pc_reason[k] : 1) : 0;
                if (!why)
                    r->ncc = orbroi_track(FRAMEBUF, &ow);
            } else {
                why = policy_step(&pol, FRAMEBUF);
            }
            uint32_t c2 = cyc();
            r->t_load = c1 - c0;
            r->t_gate = c2 - c1;
            r->reason = (uint8_t)why;
            r->w_lk_iters = ow.lk_iters;
            r->w_lk_pts = ow.lk_pts;
            r->w_pyr_px = ow.pyr_px;
            n_frames_run++;
            if (why) {
                n_calls++;
                if (p10)
                    phase(PH_DET);
                uint32_t a0 = cyc();
                npu_stage_a();
                uint32_t a1 = cyc();
                if (npu_stage_b() != 0) err++;
                uint32_t a2 = cyc();
                npu_stage_c(&r->d);
                uint32_t a3 = cyc();
                if (p10)
                    phase(PH_GATE);
                if (method == 9)
                    orbroi_keyframe(FRAMEBUF, r->d.box, r->d.n, &ow);
                else
                    policy_keyframe(&pol, FRAMEBUF, r->d.box, r->d.n);
                uint32_t a4 = cyc();
                r->t_a = a1 - a0; r->t_b = a2 - a1; r->t_c = a3 - a2; r->t_key = a4 - a3;
                r->w_pyr_px = ow.pyr_px;
            }
            if (p10)
                phase(PH_AUX);
            now64();
        }
    }
    if (p10) {
        phase(PH_IDLE);
        pwr_end();
    }
    if (norec)
        nr = 1;
    res->n_rec = nr;
    res->rec_bytes = sizeof(e4_rec_t);
    res->err = err + (method != 9 ? pol.err : 0) + dma_err;
    res->info[0] = (uint32_t)period;
    res->info[1] = nf;
    res->info[2] = method != 9 ? pol.n_census_pts : 0;
    res->info[3] = method != 9 ? pol.n_diff : 0;
    res->info[4] = (uint32_t)orbroi_mem_bytes();
    res->info[5] = sizeof(policy_t);
    res->info[6] = (uint32_t)thz;
    res->info[7] = (uint32_t)cmd->args[5];
    res->info[8] = (uint32_t)dma_err;
    res->info[9] = n_calls;
    res->info[10] = n_frames_run;
    res->info[11] = tim_late_max;
    res->bytes = (uint32_t)((size_t)nr * sizeof(e4_rec_t));
    res->status = 1;
}
