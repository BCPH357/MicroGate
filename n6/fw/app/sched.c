/* 量測排程（P10 A5，2026-12-22）：從 flash 開機時，FSBL 在 BENCH_IN 寫入 MODE_SCHED，量測韌體就照
 * BOOT_SCHED_FLASH 的排程依序跑（不需要除錯器）。每段：命令＋payload 複製到 BENCH_IN（和 gdb restore 的版面相同）
 * → 20 ms 碼 0 → pwr_mark(id) → 20 ms 碼 0 → 跑那個模式。全部跑完 pwr_mark(255)。排程表頭不對時 pwr_mark(254)，然後停在碼 6。
 * 除錯器模式也可以下 MODE_SCHED（用來在拔掉除錯器前先驗證排程），結果表頭會複製到 out 讀回。 */
#include <string.h>
#include "bench.h"
#include "pwr.h"
#include "boot_img.h"
#ifdef VIGIL_FW
#include "vbench.h"                    /* n6/fw_vigil：排程只派送 VIGIL 閘門長迴圈（2026-12-24） */
#endif

/* 標記前後各留 20 ms 碼 0：段的內容如果剛好是碼 7（例如碼 7 閒置），標記的 SYNC（也是碼 7）會和它連在一起，
 * ESP32 看不到中間不到 1 µs 的閒置，PC 端就解不出標記（2026-12-22 板上遇到）。 */
static void gap(void)
{
    phase(PH_IDLE);
    tim_wait_until(tnow() + (uint64_t)tim_hz() / 50u);
}

void run_sched(const bench_cmd_t *cmd, bench_res_t *res, uint8_t *out)
{
    (void)cmd;
    const uint8_t *base = (const uint8_t *)BOOT_SCHED_FLASH;
    sched_hdr_t h;
    memcpy(&h, base, sizeof(h));
    bench_res_t *log = (bench_res_t *)(BENCH_IN + SCHED_LOG_OFF);
    if (h.magic != SCHED_MAGIC || h.n == 0u || h.n > SCHED_MAX || h.total < sizeof(h) + h.n * sizeof(sched_ent_t) ||
        h.total > SCHED_AREA || boot_crc32(base + sizeof(h), h.total - sizeof(h)) != h.crc32) {
        res->status = 0xC001;
        gap();
        pwr_mark(254);
        phase(PH_RSV);
        return;
    }
    memset(log, 0, h.n * sizeof(bench_res_t));
    const sched_ent_t *ent = (const sched_ent_t *)(base + sizeof(h));
    uint32_t n_ok = 0;
    for (uint32_t i = 0; i < h.n; i++) {
        sched_ent_t e;
        memcpy(&e, &ent[i], sizeof(e));
        bench_res_t *r = &log[i];
        r->magic = RES_MAGIC;
        r->mode = e.mode;
        r->info[23] = e.id;
        if (e.payload_bytes > SCHED_LOG_OFF - sizeof(bench_cmd_t) || e.payload_off + e.payload_bytes > h.total) {
            r->status = 0xC002;
            continue;
        }
        memcpy(BENCH_IN, &e.magic, sizeof(bench_cmd_t));
        if (e.payload_bytes)
            memcpy(BENCH_IN + sizeof(bench_cmd_t), base + e.payload_off, e.payload_bytes);
        const bench_cmd_t *c = (const bench_cmd_t *)BENCH_IN;
        gap();
        pwr_mark((uint8_t)e.id);
        gap();
        switch (e.mode) {
#ifndef VIGIL_FW
        case MODE_PWRHOLD: run_pwrhold(c, r, out); break;
        case MODE_E4: run_e4(c, r, out); break;
        case MODE_GATELOOP: run_gateloop(c, r, out); break;
#else
        case MODE_VGATELOOP: run_vgateloop(c, r, out); break;
#endif
        default: r->status = 0xBAD2; break;
        }
        if (r->status == 1u)
            n_ok++;
    }
    gap();
    pwr_mark(255);
    phase(PH_IDLE);
    memcpy(out, log, h.n * sizeof(bench_res_t));
    res->bytes = h.n * sizeof(bench_res_t);
    res->n_rec = h.n;
    res->rec_bytes = sizeof(bench_res_t);
    res->info[0] = h.n;
    res->info[1] = n_ok;
    res->status = 1;
}
