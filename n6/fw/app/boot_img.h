/* 從 flash 開機（P10 A5，2026-12-22）：外部 NOR flash 開頭 1 MB 的配置，以及開機程式和量測韌體共用的表頭。
 *
 *   0x70000000  開機程式 FSBL（n6/fw/boot，帶 ST 簽章標頭；開機 ROM 載入到 0x34180400 執行）
 *   0x70040000  量測韌體映像：app_hdr_t ＋ bench.elf 的 AXISRAM1 內容（objcopy -O binary，從 0x34000000 起）
 *   0x700F0000  量測排程：sched_hdr_t ＋ n 個 sched_ent_t（scripts/n6/p10_boot.py 產生）
 *   0x70100000 起是重播片段（不動）。
 *
 * 開機流程：開機 ROM → FSBL（重設時脈、初始化 NOR、把映像複製到 0x34000000、檢查 CRC、在 BENCH_IN 寫入
 * MODE_SCHED 命令）→ 跳到量測韌體 → 量測韌體照平常初始化，讀到 MODE_SCHED 就照排程跑。
 * 除錯器模式（gdb 載入）完全不經過這裡，舊的 E1／E2／E4 路徑不變。 */
#ifndef BOOT_IMG_H
#define BOOT_IMG_H

#include <stdint.h>

#define BOOT_FSBL_FLASH  0x70000000u
#define BOOT_APP_FLASH   0x70040000u
#define BOOT_SCHED_FLASH 0x700F0000u
#define BOOT_APP_LOAD    0x34000000u
#define BOOT_APP_MAX     (BOOT_SCHED_FLASH - BOOT_APP_FLASH - 32u)

#define APP_MAGIC   0x5041364Eu   /* "N6AP" */
#define SCHED_MAGIC 0x4353364Eu   /* "N6SC" */
#define SCHED_MAX   128u                /* 2026-12-22 從 64 放寬：一個資料集的正式排程約 90 段 */

typedef struct {
    uint32_t magic, load, size, crc32;   /* crc32：zlib 的 CRC-32，算映像本體（不含表頭） */
    uint32_t build_unix, rsv[3];
} app_hdr_t;                             /* 32 B */

typedef struct {
    uint32_t magic, n, crc32, total;     /* total = 整個排程區的長度（含表頭）；crc32 算表頭之後的 total − 16 B（段＋payload） */
} sched_hdr_t;                           /* 16 B */

/* 排程的每一段：先 pwr_mark(id)，再跑 cmd（和 gdb 寫進 BENCH_IN 的命令格式相同）。payload（例如 E4 的 policy_cfg_t）
 * 放在排程區裡 BOOT_SCHED_FLASH + payload_off，長度 payload_bytes；執行前和 cmd 一起複製到 BENCH_IN，和 gdb restore 的版面相同 */
typedef struct {
    uint32_t id, payload_off, rsv[2];
    uint32_t magic, mode, n_args, payload_bytes;
    int32_t args[28];
} sched_ent_t;                           /* 144 B */

/* 排程每段的結果表頭（bench_res_t，128 B）放在 BENCH_IN + SCHED_LOG_OFF，拔掉除錯器跑完後可以再接上讀回 */
#define SCHED_LOG_OFF 0xC000u                 /* 128 段 × 128 B = 16 KB，在命令區最後；payload 最多到這裡 */
#define SCHED_AREA    0x10000u                /* 排程區（表頭＋段＋payload）大小上限 */

static inline uint32_t boot_crc32(const uint8_t *p, uint32_t n)
{
    uint32_t c = 0xFFFFFFFFu;
    for (uint32_t i = 0; i < n; i++) {
        c ^= p[i];
        for (int k = 0; k < 8; k++)
            c = (c >> 1) ^ (0xEDB88320u & (0u - (c & 1u)));
    }
    return ~c;
}

#endif
