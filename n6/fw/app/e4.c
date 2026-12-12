/* E4：端到端重播（計畫書第 6 節）。一次跑一段片段、一個方法，重播 n_rep 次。
 *   args[0] 片段序號；args[1] 方法：0–5 = policy kind（every／fixed／fixed_E／fdiff_T／C+D*／census A），9 = orb_ncc；
 *   args[2] 重播次數；args[3] 1 = 依原生幀率排時間槽（處理完 WFI；SysTick 1 kHz 喚醒）；args[4] 每段最多幾幀（0 = 全部）
 *   payload：policy_cfg_t（48 B）；orb_ncc 另接每幀 PC 呼叫序列 called[T]、reason[T]（u8）
 * 每幀紀錄：原因、時間槽延遲、搬影格、閘門、NPU 三階段、關鍵幀處理，以及呼叫幀的偵測框。 */
#include <string.h>
#include "bench.h"
#include "policy.h"
#include "orbroi.h"

typedef struct {
    uint16_t frame;
    uint8_t rep, reason;
    uint32_t late, t_load, t_gate, t_a, t_b, t_c, t_key;
    uint32_t w_lk_iters, w_lk_pts, w_pyr_px;
    float ncc;
    dets_t d;                     /* 只在呼叫幀有內容 */
} e4_rec_t;

void run_e4(const bench_cmd_t *cmd, bench_res_t *res, uint8_t *out)
{
    static policy_t pol;
    clip_t cl;
    if (clip_get(cmd->args[0], &cl) != 0) { res->status = 0xE401; return; }
    int method = cmd->args[1], nrep = cmd->args[2] > 0 ? cmd->args[2] : 1, pace = cmd->args[3];
    int nf = (cmd->args[4] > 0 && cmd->args[4] < (int)cl.n_frames) ? cmd->args[4] : (int)cl.n_frames;
    const uint8_t *pl = BENCH_IN + sizeof(bench_cmd_t);
    policy_cfg_t pc;
    memcpy(&pc, pl, sizeof(pc));
    const uint8_t *pc_called = pl + 48, *pc_reason = pl + 48 + cl.n_frames;
    if (sizeof(policy_cfg_t) != 48) { res->status = 0xE402; return; }
    if ((size_t)nrep * (size_t)nf * sizeof(e4_rec_t) > BENCH_OUT_SZ - sizeof(bench_res_t)) { res->status = 0xE403; return; }

    e4_rec_t *rec = (e4_rec_t *)out;
    uint64_t period = (uint64_t)res->cpu_hz * 1000u / cl.fps_milli;
    int nr = 0, err = 0;
    for (int rep = 0; rep < nrep; rep++) {
        frame_prepare_pad();
        if (method != 9)
            policy_init(&pol, &pc, CENSUS_SCRATCH);
        uint64_t t0 = now64() + (uint64_t)res->cpu_hz / 100u;   /* 10 ms 後開始第一個時間槽 */
        for (int k = 0; k < nf; k++) {
            e4_rec_t *r = &rec[nr++];
            memset(r, 0, sizeof(*r));
            r->frame = (uint16_t)k;
            r->rep = (uint8_t)rep;
            uint64_t slot = t0 + (uint64_t)k * period;
            if (pace)
                wait_until(slot);
            uint64_t st = now64();
            r->late = pace ? (uint32_t)(st - slot) : 0;
            uint32_t c0 = cyc();
            frame_load(&cl, k);
            uint32_t c1 = cyc();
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
            if (why) {
                uint32_t a0 = cyc();
                npu_stage_a();
                uint32_t a1 = cyc();
                if (npu_stage_b() != 0) err++;
                uint32_t a2 = cyc();
                npu_stage_c(&r->d);
                uint32_t a3 = cyc();
                if (method == 9)
                    orbroi_keyframe(FRAMEBUF, r->d.box, r->d.n, &ow);
                else
                    policy_keyframe(&pol, FRAMEBUF, r->d.box, r->d.n);
                uint32_t a4 = cyc();
                r->t_a = a1 - a0; r->t_b = a2 - a1; r->t_c = a3 - a2; r->t_key = a4 - a3;
                r->w_pyr_px = ow.pyr_px;
            }
            now64();
        }
    }
    res->n_rec = nr;
    res->rec_bytes = sizeof(e4_rec_t);
    res->err = err + (method != 9 ? pol.err : 0);
    res->info[0] = (uint32_t)period;
    res->info[1] = nf;
    res->info[2] = method != 9 ? pol.n_census_pts : 0;
    res->info[3] = method != 9 ? pol.n_diff : 0;
    res->info[4] = (uint32_t)orbroi_mem_bytes();
    res->info[5] = sizeof(policy_t);
    res->bytes = (uint32_t)((size_t)nr * sizeof(e4_rec_t));
    res->status = 1;
}
