/* PC 閘門單項量測：N6 E2（census／16×16 差分／Statues／kalman）、E2_vigil（VIGIL 的 CPU 部分）、E4（orb_ncc 追蹤幀與
 * 關鍵幀）的 PC 版。閘門程式碼和 N6 是同一份 C（n6/gates/ 的 .c、n6/fw/app/orbroi.c），只換計時與記憶體。
 *
 *   pc_bench.exe <in.bin> <out_prefix> <cold|warm> <reps> <cpu> <warmup_frames>
 *   → <out_prefix>_e2.csv（逐幀：census 比對／取點、差分、Statues、kalman、VIGIL 縮圖／組輸入／線性層）
 *     <out_prefix>_e4.csv（逐幀：orb_ncc 重播 N6 E4 的呼叫序列；追蹤幀／關鍵幀）
 *     <out_prefix>_meta.txt（TSC 頻率、計時開銷、實際核心頻率估計、CPU 核心類別）
 *
 * 輸入（gate_sim/esl/pccost.py prep 寫出，little endian）：
 *   hdr_t；nbox u8[T]；boxes f32[T][4][4]（E2：PC 每幀偵測框，≤ 4 張臉）；
 *   called u8[T]；e4n u8[T]；e4box f32[T][4][4]（E4 orb_ncc 的呼叫序列與 N6 偵測框）；frames u8[T][320*320*3]（letterbox）。
 * 計時：rdtscp（後接 lfence）只包住閘門本身，扣掉空計時的開銷（中位數）；TSC 頻率用 QueryPerformanceCounter 校正。
 * 冷快取（cold）：每個量測前寫一塊 64 MB 緩衝區（每 64 B 一次），把 L1／L2／L3（33 MB）的資料洗掉；
 *   對應 N6 E2 每個量測前的 D-cache clean+invalidate。
 * 熱快取（warm）：同一個量測先跑一次不計時，再計時；有狀態的 kalman、orb 追蹤先存狀態、跑完還原。
 * 量測順序和 E2 相同（census K = 8, 12, 20, 32：比對 → 取點；差分；Statues；kalman），VIGIL 照 E2_vigil
 *（冷快取一次，然後縮圖 → 組輸入 → 線性層）。 */
#include <windows.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "census.h"
#include "diff16.h"
#include "statues.h"
#include "kalman.h"
#include "lk.h"
#include "vigil_gate.h"
#include "../../fw/app/orbroi.c"   /* 直接編進來，熱快取量測時才能存／還原追蹤狀態 S */

uint32_t pc_census_scratch[32768 + 1024] __attribute__((aligned(64)));
uint8_t pc_npuram3[448 * 1024] __attribute__((aligned(64)));
uint8_t pc_npuram6[448 * 1024] __attribute__((aligned(64)));

#define FB (320 * 320 * 3)
#define NK 4
static const int KS[NK] = {8, 12, 20, 32};
#define FLUSH_BYTES ((size_t)64 << 20)

typedef struct {
    char magic[4];
    int32_t T, band, d, min_dist_milli, pix16, pixst, ver;
    double kprm[10];
} hdr_t;

static hdr_t H;
static uint8_t *nbox, *called, *e4n, *frames;
static float *boxes, *e4box;
static uint8_t *fbuf;
static double tsc_hz;
static uint64_t t_ovh;
static int cold;

static inline uint64_t tsc(void)
{
    unsigned a;
    uint64_t t = __rdtscp(&a);
    _mm_lfence();
    return t;
}

static double us(uint64_t ticks) { return (double)(ticks > t_ovh ? ticks - t_ovh : 0) / tsc_hz * 1e6; }

static void flush(void)
{
    volatile uint8_t *p = fbuf;
    for (size_t i = 0; i < FLUSH_BYTES; i += 64)
        p[i]++;
    _mm_mfence();
}

/* 冷快取：先洗快取；熱快取：先跑一次不計時。CODE 用大括號包起來（可含逗號）。 */
#define MEAS(dst, ...) do { if (cold) flush(); else { __VA_ARGS__; } uint64_t _a = tsc(); __VA_ARGS__; uint64_t _b = tsc(); \
                            (dst) = us(_b - _a); } while (0)

static void *xread(const char *path, size_t *n)
{
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "cannot open %s\n", path); exit(2); }
    fseek(f, 0, SEEK_END);
    *n = (size_t)ftell(f);
    fseek(f, 0, SEEK_SET);
    void *b = malloc(*n);
    if (fread(b, 1, *n, f) != *n) { fprintf(stderr, "short read\n"); exit(2); }
    fclose(f);
    return b;
}

static void read_input(const char *path)
{
    size_t n;
    uint8_t *b = xread(path, &n), *p = b;
    memcpy(&H, p, sizeof(H)); p += sizeof(H);
    if (memcmp(H.magic, "PCB1", 4) != 0 || H.ver != 1) { fprintf(stderr, "bad header\n"); exit(2); }
    size_t T = (size_t)H.T;
    size_t need = sizeof(H) + T + T * 64 + T + T + T * 64 + T * FB;
    if (n != need) { fprintf(stderr, "size %zu != %zu\n", n, need); exit(2); }
    nbox = malloc(T); memcpy(nbox, p, T); p += T;
    boxes = malloc(T * 64); memcpy(boxes, p, T * 64); p += T * 64;
    called = malloc(T); memcpy(called, p, T); p += T;
    e4n = malloc(T); memcpy(e4n, p, T); p += T;
    e4box = malloc(T * 64); memcpy(e4box, p, T * 64); p += T * 64;
    frames = _aligned_malloc(T * FB, 64);
    memcpy(frames, p, T * FB);
    free(b);
}

static void calibrate(void)
{
    LARGE_INTEGER f, a, c;
    QueryPerformanceFrequency(&f);
    QueryPerformanceCounter(&a);
    uint64_t t0 = __rdtsc();
    do QueryPerformanceCounter(&c); while ((double)(c.QuadPart - a.QuadPart) / (double)f.QuadPart < 0.5);
    uint64_t t1 = __rdtsc();
    tsc_hz = (double)(t1 - t0) / ((double)(c.QuadPart - a.QuadPart) / (double)f.QuadPart);
    enum { M = 20001 };
    static uint64_t d[M];
    for (int i = 0; i < M; i++) { uint64_t x = tsc(); uint64_t y = tsc(); d[i] = y - x; }
    for (int i = 1; i < M; i++) { uint64_t v = d[i]; int j = i - 1; while (j >= 0 && d[j] > v) { d[j + 1] = d[j]; j--; } d[j + 1] = v; }
    t_ovh = d[M / 2];
}

/* 實際核心頻率估計：10 道相依的 imul 一圈（imul 延遲 3 個週期 → 每圈 30 個週期）。
 * 不用 add 立即數：這代 Intel 核心會在重新命名階段把連續的 add 立即數合併掉，量不出週期。 */
static double est_ghz(void)
{
    LARGE_INTEGER f, a, b;
    QueryPerformanceFrequency(&f);
    uint64_t x = 1, m = 3;
    const uint64_t n = 10000000ull;
    QueryPerformanceCounter(&a);
    for (uint64_t i = 0; i < n; i++)
        __asm__ volatile("imul %1, %0\n\timul %1, %0\n\timul %1, %0\n\timul %1, %0\n\timul %1, %0\n\t"
                         "imul %1, %0\n\timul %1, %0\n\timul %1, %0\n\timul %1, %0\n\timul %1, %0" : "+r"(x) : "r"(m));
    QueryPerformanceCounter(&b);
    double s = (double)(b.QuadPart - a.QuadPart) / (double)f.QuadPart;
    return (double)n * 30.0 / s / 1e9;
}

static int efficiency_class(int cpu)
{
    ULONG len = 0;
    GetSystemCpuSetInformation(NULL, 0, &len, GetCurrentProcess(), 0);
    uint8_t *buf = malloc(len);
    int out = -1;
    if (GetSystemCpuSetInformation((PSYSTEM_CPU_SET_INFORMATION)buf, len, &len, GetCurrentProcess(), 0)) {
        for (ULONG off = 0; off < len;) {
            PSYSTEM_CPU_SET_INFORMATION s = (PSYSTEM_CPU_SET_INFORMATION)(buf + off);
            if (s->Type == CpuSetInformation && s->CpuSet.Group == 0 && s->CpuSet.LogicalProcessorIndex == cpu)
                out = s->CpuSet.EfficiencyClass;
            off += s->Size;
        }
    }
    free(buf);
    return out;
}

static void get_boxes(const float *src, int k, int n, gate_box_t *bx)
{
    for (int i = 0; i < n; i++) {
        const float *b = src + ((size_t)k * 4 + i) * 4;
        bx[i].x1 = b[0]; bx[i].y1 = b[1]; bx[i].x2 = b[2]; bx[i].y2 = b[3];
    }
}

/* ---------------------------------------------------------------- E2 + E2_vigil 一次 */
static void pass_e2(int rep, int nframes, FILE *out)
{
    static census_face_t face[NK][4], prevf[NK][4];
    static kf_t kf, kf_save;
    static uint8_t s16cur[256], s16ref[256];
    static uint8_t y160a[STATUES_N], y160b[STATUES_N], smask[STATUES_N];
    static uint16_t sstack[STATUES_N];
    static uint8_t cur80[VIGIL_SMALL_BYTES], prev80[VIGIL_SMALL_BYTES], vin[VIGIL_IN_BYTES];
    static int8_t vq[VIGIL_FEAT];
    static float vw[VIGIL_FEAT];
    const double *kp = H.kprm;
    int band = H.band, d = H.d, pix16 = H.pix16, pixst = H.pixst;
    float min_dist = (float)H.min_dist_milli / 1000.f;
    kf_init(&kf, kp[0], kp[1], kp[2], kp[3], kp[4], kp[5], kp[6], kp[7], (int)kp[8], (int)kp[9]);
    for (int i = 0; i < VIGIL_FEAT; i++) { vq[i] = (int8_t)(i - 32); vw[i] = 0.01f * (float)(i % 7); }
    memset(prevf, 0, sizeof(prevf));
    int nprev = 0;
    uint8_t *st_prev = y160a, *st_cur = y160b;
    volatile float vsink = 0;
    for (int k = 0; k < nframes; k++) {
        const uint8_t *img = frames + (size_t)k * FB;
        int n = nbox[k] > 4 ? 4 : nbox[k];
        gate_box_t bx[4];
        get_boxes(boxes, k, n, bx);
        double ver[NK] = {0}, sel[NK] = {0};
        uint32_t vfail[NK] = {0}, spts[NK] = {0};
        int serr = 0;
        for (int j = 0; j < NK; j++) {
            if (nprev) {
                uint32_t fails = 0;
                MEAS(ver[j], { fails = 0; for (int i = 0; i < nprev; i++) fails += (uint32_t)census_fails(img, &prevf[j][i], prevf[j][i].n, d, 0); });
                vfail[j] = fails;
            }
            uint32_t pts = 0;
            int e = 0;
            MEAS(sel[j], { pts = 0; e = 0; for (int i = 0; i < n; i++) { int m = census_select(img, &bx[i], KS[j], band, min_dist, CENSUS_SCRATCH, &face[j][i]);
                                                                      if (m < 0) { e++; face[j][i].n = 0; } else pts += (uint32_t)m; } });
            spts[j] = pts;
            serr += e;
        }
        memcpy(prevf, face, sizeof(face));
        int nprev_rec = nprev;
        nprev = n;

        double t16;
        int cnt = 0;
        MEAS(t16, { diff16_small(img, s16cur); cnt = diff16_count(s16cur, k ? s16ref : s16cur, NULL, pix16); });
        memcpy(s16ref, s16cur, 256);

        /* Statues：降採樣＋相減＋最大 4 連通（不提早結束）；另記降採樣那段 */
        double tst, tst160;
        int area = 0;
        if (cold) flush();
        else { statues_y160(img, st_cur); area = statues_maxarea(k ? st_prev : st_cur, st_cur, pixst, 0, smask, sstack); }
        {
            uint64_t a = tsc();
            statues_y160(img, st_cur);
            uint64_t b = tsc();
            area = statues_maxarea(k ? st_prev : st_cur, st_cur, pixst, 0, smask, sstack);
            uint64_t c = tsc();
            tst = us(c - a > t_ovh ? c - a - t_ovh : 0);   /* 中間多一次 tsc：多扣一次開銷 */
            tst160 = us(b - a);
        }
        uint8_t *tt = st_prev; st_prev = st_cur; st_cur = tt;

        /* kalman：預測＋用這一幀的框更新（不讀影像） */
        double tkf;
        int kr;
        if (cold) flush();
        else { kf_save = kf; (void)kf_step(&kf); kf_update(&kf, bx, n); kf = kf_save; }
        {
            uint64_t a = tsc();
            kr = kf_step(&kf);
            kf_update(&kf, bx, n);
            uint64_t b = tsc();
            tkf = us(b - a);
        }

        /* VIGIL 的 CPU 部分（E2_vigil：冷快取一次 → 縮圖 → 組輸入 → 線性層） */
        double tvd, tvp, tvh;
        if (cold) flush();
        else { vigil_down80(img, cur80); vigil_pack(cur80, k ? prev80 : cur80, vin); vsink += vigil_head(vq, 0.05f, -128, vw, 0.1f); }
        {
            uint64_t a = tsc();
            vigil_down80(img, cur80);
            uint64_t b = tsc();
            vigil_pack(cur80, k ? prev80 : cur80, vin);
            uint64_t c = tsc();
            vsink += vigil_head(vq, 0.05f, -128, vw, 0.1f);
            uint64_t e = tsc();
            tvd = us(b - a); tvp = us(c - b); tvh = us(e - c);
        }
        memcpy(prev80, cur80, sizeof(cur80));

        if (out) {
            fprintf(out, "%d,%d,%d,%d", rep, k, n, nprev_rec);
            for (int j = 0; j < NK; j++) fprintf(out, ",%.4f,%.4f,%u,%u", ver[j], sel[j], vfail[j], spts[j]);
            fprintf(out, ",%d,%.4f,%d,%.4f,%.4f,%d,%.4f,%d,%.4f,%.4f,%.4f\n", serr, t16, cnt, tst, tst160, area, tkf, kr, tvd, tvp, tvh);
        }
    }
    (void)vsink;
}

/* ---------------------------------------------------------------- E4 orb_ncc 重播一次 */
static void pass_e4(int rep, int nframes, FILE *out)
{
    orb_work_t w;
    __typeof__(S) save;
    S.nface = 0;
    int sn = -1;
    volatile float sink = 0;
    for (int k = 0; k < nframes; k++) {
        const uint8_t *img = frames + (size_t)k * FB;
        double t;
        int kind, n = 0;
        if (called[k]) {
            n = e4n[k] > 4 ? 4 : e4n[k];
            gate_box_t eb[4];
            get_boxes(e4box, k, n, eb);
            if (cold) flush(); else orbroi_keyframe(img, eb, n, &w);
            uint64_t a = tsc();
            orbroi_keyframe(img, eb, n, &w);
            uint64_t b = tsc();
            t = us(b - a);
            kind = 2;
            sn = e4n[k];
        } else {
            if (cold) flush(); else { save = S; sink += orbroi_track(img, &w); S = save; }
            uint64_t a = tsc();
            sink += orbroi_track(img, &w);
            uint64_t b = tsc();
            t = us(b - a);
            kind = 1;
        }
        if (out)
            fprintf(out, "%d,%d,%d,%d,%d,%.4f,%u,%u,%u\n", rep, k, kind, called[k] ? (int)e4n[k] : 0, sn, t, w.lk_iters, w.lk_pts, w.pyr_px);
    }
    (void)sink;
}

int main(int argc, char **argv)
{
    if (argc < 7) {
        fprintf(stderr, "usage: pc_bench <in.bin> <out_prefix> <cold|warm> <reps> <cpu> <warmup_frames>\n");
        return 1;
    }
    cold = strcmp(argv[3], "cold") == 0;
    int reps = atoi(argv[4]), cpu = atoi(argv[5]), wu = atoi(argv[6]);
    SetPriorityClass(GetCurrentProcess(), HIGH_PRIORITY_CLASS);
    if (!SetThreadAffinityMask(GetCurrentThread(), (DWORD_PTR)1 << cpu)) { fprintf(stderr, "affinity failed\n"); return 2; }
    SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST);
    read_input(argv[1]);
    fbuf = _aligned_malloc(FLUSH_BYTES, 64);
    memset(fbuf, 1, FLUSH_BYTES);
    calibrate();
    double g0 = est_ghz();
    char path[1024];
    snprintf(path, sizeof(path), "%s_e2.csv", argv[2]);
    FILE *o2 = fopen(path, "w");
    snprintf(path, sizeof(path), "%s_e4.csv", argv[2]);
    FILE *o4 = fopen(path, "w");
    if (!o2 || !o4) { fprintf(stderr, "cannot write outputs\n"); return 2; }
    fprintf(o2, "rep,frame,nface,nprev");
    for (int j = 0; j < NK; j++) fprintf(o2, ",ver_K%d,sel_K%d,ver_fail_K%d,sel_pts_K%d", KS[j], KS[j], KS[j], KS[j]);
    fprintf(o2, ",sel_err,d16,d16_cnt,st,st_y160,st_area,kf,kf_r,vigil_down,vigil_pack,vigil_head\n");
    fprintf(o4, "rep,frame,kind,n,sn,us,lk_iters,lk_pts,pyr_px\n");
    int T = H.T, nw = wu < T ? wu : T;
    pass_e2(-1, nw, NULL);                /* 暖機（不記錄） */
    pass_e4(-1, nw, NULL);
    for (int r = 0; r < reps; r++) {
        pass_e2(r, T, o2);
        pass_e4(r, T, o4);
    }
    fclose(o2);
    fclose(o4);
    double g1 = est_ghz();
    snprintf(path, sizeof(path), "%s_meta.txt", argv[2]);
    FILE *m = fopen(path, "w");
    fprintf(m, "mode=%s\nreps=%d\nwarmup_frames=%d\nT=%d\ncpu=%d\nefficiency_class=%d\ntsc_hz=%.0f\ntimer_overhead_ticks=%llu\n"
               "ghz_start=%.3f\nghz_end=%.3f\nflush_bytes=%zu\nband=%d\nd=%d\nmin_dist_milli=%d\npix16=%d\npixst=%d\n",
            argv[3], reps, nw, T, cpu, efficiency_class(cpu), tsc_hz, (unsigned long long)t_ovh, g0, g1, FLUSH_BYTES, H.band, H.d,
            H.min_dist_milli, H.pix16, H.pixst);
    fclose(m);
    printf("ok T=%d mode=%s ghz %.3f->%.3f tsc %.0f ovh %llu\n", T, argv[3], g0, g1, tsc_hz, (unsigned long long)t_ovh);
    return 0;
}
