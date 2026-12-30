/* MP2 第 2 步：端到端重播（N6 E4 的做法，計畫書 4.5；使用者 2026-12-30）。一次跑一段片段的全部方法，每個方法重播 reps 次。
 *
 * 每一幀（和 n6/fw/app/e4.c 的 P6–P9 路徑同一個順序）：
 *   1. 等時間槽：依原生幀率（clock_nanosleep 絕對時間；槽 k = t0 + k × 週期，處理超時就記下延遲，下一幀順延，不丟幀）
 *   2. 搬影格：CPU 複製到固定的影格緩衝區，再 dc civac 把整塊從快取清掉（模擬相機 DMA 寫進記憶體）；時間另記，不算在每幀時間
 *   3. 閘門：policy_step（每幀都跑／fixed／16×16 差分＋逾時／census A，n6/gates/policy.c）、Statues＋逾時、kalman（kf_step）、
 *      orb_ncc（呼叫時機照 PC 序列；非呼叫幀 orbroi_track）
 *   4. 呼叫幀：偵測器 D（設定輸入 HWC uint8 → NCHW float ÷ 255、OrtRun（VSINPU）、讀輸出、post_f.c），
 *      再做關鍵幀處理（policy_keyframe／kf_update／orbroi_keyframe；Statues 沒有）
 *   每幀時間 = 閘門 + D + 關鍵幀（和 gate_sim/esl/paper.py e4_check 的「實測」同一個定義）。
 * 每段開頭（每次重播）重置狀態，第一幀強制呼叫，和 PC「從頭開始」的模擬一致。
 * Statues 的最大區域照成本模型的定義不提早結束（stop_above = 0）；決策 = 最大區域 > area，和 PC engine 相同。
 *
 *   replay <model.onnx> <in.bin> <out_prefix> <cpu> <warmup>
 *   → <out_prefix>_frames.csv（逐幀）、<out_prefix>_jobs.csv（每個方法每次重播：溫度、頻率、呼叫數、最大延遲）
 * 輸入（gate_sim/esl/mp2_replay.py prep 寫出，little endian）：
 *   "MPR2", int32 T, fps_milli, n_jobs, reps, pace；job_t × n_jobs；每個 job 的 called u8[T]、reason u8[T]（orb_ncc 用）；
 *   frames u8[T][320*320*3]（letterbox 320，補邊 114）
 * 計時：clock_gettime(CLOCK_MONOTONIC_RAW)，扣掉空計時開銷（中位數）。 */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <errno.h>
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "onnxruntime_c_api.h"
#include "post_f.h"
#include "policy.h"
#include "statues.h"
#include "kalman.h"
#include "orbroi.h"

ORT_API_STATUS(OrtSessionOptionsAppendExecutionProvider_VSINPU, _In_ OrtSessionOptions* options);

uint32_t pc_census_scratch[32768 + 1024] __attribute__((aligned(64)));
uint8_t pc_npuram3[448 * 1024] __attribute__((aligned(64)));
uint8_t pc_npuram6[448 * 1024] __attribute__((aligned(64)));

#define FB (320 * 320 * 3)
#define HW (320 * 320)
#define NOUT (5 * 2100)
#define M_STATUES 7
#define M_KALMAN 8
#define M_ORB 9

typedef struct {
    int32_t method, cfg_id, N, Ne, K, band, d, pix, area, pad;
    double r, g, min_dist;
    double kprm[10];
} job_t;

static const OrtApi *A;
static OrtSession *sess;
static OrtValue *vin, *vout;
static float *xin, *yout;
static double ovh_ns;
static uint8_t *framebuf;

static void chk(OrtStatus *s, const char *what)
{
    if (s) {
        fprintf(stderr, "ORT error at %s: %s\n", what, A->GetErrorMessage(s));
        exit(3);
    }
}

static inline double now_ns(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC_RAW, &t);
    return (double)t.tv_sec * 1e9 + (double)t.tv_nsec;
}

static inline int64_t mono_ns(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (int64_t)t.tv_sec * 1000000000LL + t.tv_nsec;
}

static void sleep_until(int64_t ns)
{
    struct timespec t = {.tv_sec = ns / 1000000000LL, .tv_nsec = ns % 1000000000LL};
    while (clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &t, NULL) == EINTR)
        ;
}

static int cmpd(const void *a, const void *b)
{
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static void calibrate(void)
{
    enum { M = 20001 };
    static double d[M];
    for (int i = 0; i < M; i++) { double x = now_ns(); double y = now_ns(); d[i] = y - x; }
    qsort(d, M, sizeof(double), cmpd);
    ovh_ns = d[M / 2];
}

static double us(double a, double b) { double v = b - a - ovh_ns; return (v > 0 ? v : 0) / 1e3; }

/* 搬影格：CPU 複製後 clean+invalidate 到 PoC（Linux arm64 允許 EL0 執行 dc civac），快取裡沒有這一幀 */
static void frame_load(const uint8_t *src)
{
    memcpy(framebuf, src, FB);
    __asm__ volatile("dsb sy" ::: "memory");
    for (uintptr_t a = (uintptr_t)framebuf; a < (uintptr_t)framebuf + FB; a += 64)
        __asm__ volatile("dc civac, %0" ::"r"(a) : "memory");
    __asm__ volatile("dsb sy" ::: "memory");
}

static int read_int(const char *path)
{
    FILE *f = fopen(path, "r");
    if (!f) return -1;
    int v = -1;
    if (fscanf(f, "%d", &v) != 1) v = -1;
    fclose(f);
    return v;
}

static void env_snapshot(int cpu, int *khz, int *t0, int *t1)
{
    char p[128];
    snprintf(p, sizeof(p), "/sys/devices/system/cpu/cpu%d/cpufreq/scaling_cur_freq", cpu);
    *khz = read_int(p);
    *t0 = read_int("/sys/class/thermal/thermal_zone0/temp");
    *t1 = read_int("/sys/class/thermal/thermal_zone1/temp");
}

/* 偵測器 D：a 設定輸入、b 推論、c 讀輸出、d 後處理 */
static void detect(const uint8_t *img, dets_t *d, double *ta, double *tb, double *tc, double *td, int *ncand)
{
    double a = now_ns();
    for (int c = 0; c < 3; c++) {
        float *dst = xin + (size_t)c * HW;
        const uint8_t *s = img + c;
        for (int i = 0; i < HW; i++)
            dst[i] = (float)s[3 * i] / 255.0f;
    }
    double b = now_ns();
    const char *in_names[1] = {"images"}, *out_names[1] = {"output0"};
    chk(A->Run(sess, NULL, in_names, (const OrtValue *const *)&vin, 1, out_names, 1, &vout), "run");
    double c2 = now_ns();
    float *y;
    chk(A->GetTensorMutableData(vout, (void **)&y), "getdata");
    double e = now_ns();
    *ncand = post_decode_f(y, d);
    double g = now_ns();
    if (y != yout) { fprintf(stderr, "output not in preallocated buffer\n"); exit(4); }
    *ta = us(a, b); *tb = us(b, c2); *tc = us(c2, e); *td = us(e, g);
}

int main(int argc, char **argv)
{
    if (argc < 6) {
        fprintf(stderr, "usage: replay <model.onnx> <in.bin> <out_prefix> <cpu> <warmup>\n");
        return 1;
    }
    int cpu = atoi(argv[4]), wu = atoi(argv[5]);
    cpu_set_t cs;
    CPU_ZERO(&cs);
    CPU_SET(cpu, &cs);
    if (sched_setaffinity(0, sizeof(cs), &cs)) { perror("affinity"); return 2; }

    FILE *f = fopen(argv[2], "rb");
    if (!f) { perror("in.bin"); return 2; }
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    uint8_t *buf = malloc((size_t)n);
    if (!buf || fread(buf, 1, (size_t)n, f) != (size_t)n) { fprintf(stderr, "short read\n"); return 2; }
    fclose(f);
    if (memcmp(buf, "MPR2", 4) != 0) { fprintf(stderr, "bad header\n"); return 2; }
    int32_t hd[5];
    memcpy(hd, buf + 4, sizeof(hd));
    int T = hd[0], fps_milli = hd[1], nj = hd[2], reps = hd[3], pace = hd[4];
    const job_t *jobs = (const job_t *)(buf + 24);
    const uint8_t *seqs = buf + 24 + (size_t)nj * sizeof(job_t);
    const uint8_t *frames = seqs + (size_t)nj * 2 * T;
    if (sizeof(job_t) != 144 || frames + (size_t)T * FB != buf + n) { fprintf(stderr, "size mismatch\n"); return 2; }

    A = OrtGetApiBase()->GetApi(ORT_API_VERSION);
    OrtEnv *env;
    chk(A->CreateEnv(ORT_LOGGING_LEVEL_WARNING, "replay", &env), "env");
    OrtSessionOptions *so;
    chk(A->CreateSessionOptions(&so), "so");
    chk(A->SetIntraOpNumThreads(so, 1), "intra");
    chk(A->SetInterOpNumThreads(so, 1), "inter");
    chk(A->SetSessionGraphOptimizationLevel(so, ORT_ENABLE_ALL), "opt");
    chk(OrtSessionOptionsAppendExecutionProvider_VSINPU(so), "vsinpu");
    double t0 = now_ns();
    chk(A->CreateSession(env, argv[1], so, &sess), "session");
    double t_create = (now_ns() - t0) / 1e6;
    OrtMemoryInfo *mi;
    chk(A->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &mi), "meminfo");
    xin = aligned_alloc(64, sizeof(float) * 3 * HW);
    yout = aligned_alloc(64, sizeof(float) * NOUT);
    int64_t ishape[4] = {1, 3, 320, 320}, oshape[3] = {1, 5, 2100};
    chk(A->CreateTensorWithDataAsOrtValue(mi, xin, sizeof(float) * 3 * HW, ishape, 4, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &vin), "in");
    chk(A->CreateTensorWithDataAsOrtValue(mi, yout, sizeof(float) * NOUT, oshape, 3, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &vout), "out");
    framebuf = aligned_alloc(64, FB);
    calibrate();

    dets_t d;
    double ta, tb, tc, td;
    int nc;
    for (int i = 0; i < wu; i++)               /* 暖機：偵測器跑 wu 次（第 0 幀），不記錄 */
        detect(frames, &d, &ta, &tb, &tc, &td, &nc);

    char path[512];
    snprintf(path, sizeof(path), "%s_frames.csv", argv[3]);
    FILE *o = fopen(path, "w");
    snprintf(path, sizeof(path), "%s_jobs.csv", argv[3]);
    FILE *oj = fopen(path, "w");
    if (!o || !oj) { perror("out"); return 2; }
    fprintf(o, "job,method,cfg_id,rep,frame,reason,late_us,load_us,gate_us,in_us,run_us,out_us,post_us,key_us,n_cand,n");
    for (int i = 0; i < 10; i++)
        fprintf(o, ",b%dx1,b%dy1,b%dx2,b%dy2,s%d", i, i, i, i, i);
    fprintf(o, "\n");
    fprintf(oj, "job,method,cfg_id,rep,frames,calls,late_max_us,late_frames,err,khz_start,khz_end,temp0_start,temp0_end,temp1_start,temp1_end\n");

    static policy_t pol;
    static kf_t kf;
    static uint8_t st_a[STATUES_N], st_b[STATUES_N], smask[STATUES_N];
    static uint16_t sstack[STATUES_N];
    int64_t period = (int64_t)(1e12 / (double)fps_milli + 0.5);   /* ns */
    for (int j = 0; j < nj; j++) {
        const job_t *jb = &jobs[j];
        const uint8_t *pc_called = seqs + (size_t)j * 2 * T, *pc_reason = pc_called + T;
        for (int rep = 0; rep < reps; rep++) {
            int khz0, ta0, tb0, khz1, ta1, tb1;
            env_snapshot(cpu, &khz0, &ta0, &tb0);
            policy_cfg_t pc;
            memset(&pc, 0, sizeof(pc));
            if (jb->method <= POL_CENSUS_A) {
                pc.kind = jb->method; pc.N = jb->N; pc.Ne = jb->Ne; pc.K = jb->K; pc.band = jb->band; pc.d = jb->d;
                pc.r = jb->r; pc.min_dist = (float)jb->min_dist; pc.pix = jb->pix; pc.g = jb->g;
                policy_init(&pol, &pc, pc_census_scratch);
            } else if (jb->method == M_KALMAN) {
                const double *k = jb->kprm;
                kf_init(&kf, k[0], k[1], k[2], k[3], k[4], k[5], k[6], k[7], (int)k[8], (int)k[9]);
            }
            uint8_t *st_prev = st_a, *st_cur = st_b;
            int last = 0, calls = 0, late_frames = 0;
            double late_max = 0;
            orb_work_t ow;
            memset(&ow, 0, sizeof(ow));
            if (jb->method == M_ORB)
                orbroi_keyframe(frames, NULL, 0, &ow);       /* 重置追蹤狀態（nface = 0） */
            int64_t ts0 = mono_ns() + 10000000LL;          /* 10 ms 後開始第一個時間槽 */
            for (int k = 0; k < T; k++) {
                int64_t slot = ts0 + (int64_t)k * period;
                if (pace)
                    sleep_until(slot);
                int64_t st = mono_ns();
                double late = pace ? (double)(st - slot) / 1e3 : 0;
                if (late > late_max) late_max = late;
                if (late > 1000) late_frames++;
                double l0 = now_ns();
                frame_load(frames + (size_t)k * FB);
                double g0 = now_ns();
                int why = 0;
                if (jb->method <= POL_CENSUS_A) {
                    why = policy_step(&pol, framebuf);
                } else if (jb->method == M_STATUES) {
                    statues_y160(framebuf, st_cur);
                    int area = k ? statues_maxarea(st_prev, st_cur, jb->pix, 0, smask, sstack) : 0;
                    if (k == 0) why = R_INIT;
                    else if (k - last >= jb->N) why = R_TIMEOUT;
                    else if (area > jb->area) why = 6;
                    uint8_t *tmp = st_prev; st_prev = st_cur; st_cur = tmp;
                } else if (jb->method == M_KALMAN) {
                    why = kf_step(&kf);
                } else if (jb->method == M_ORB) {
                    why = pc_called[k] ? (pc_reason[k] ? pc_reason[k] : 1) : 0;
                    if (!why)
                        (void)orbroi_track(framebuf, &ow);
                }
                double g1 = now_ns();
                double tg = us(g0, g1), tl = us(l0, g0), tk = 0;
                ta = tb = tc = td = 0;
                nc = 0;
                d.n = 0;
                if (why) {
                    calls++;
                    last = k;
                    detect(framebuf, &d, &ta, &tb, &tc, &td, &nc);
                    double k0 = now_ns();
                    if (jb->method <= POL_CENSUS_A)
                        policy_keyframe(&pol, framebuf, d.box, d.n);
                    else if (jb->method == M_KALMAN)
                        kf_update(&kf, d.box, d.n < KF_MAXT ? d.n : KF_MAXT);
                    else if (jb->method == M_ORB)
                        orbroi_keyframe(framebuf, d.box, d.n, &ow);
                    tk = us(k0, now_ns());
                }
                fprintf(o, "%d,%d,%d,%d,%d,%d,%.1f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%d,%d", j, jb->method, jb->cfg_id, rep, k, why, late,
                        tl, tg, ta, tb, tc, td, tk, nc, d.n);
                for (int i = 0; i < 10; i++) {
                    if (why && i < d.n)
                        fprintf(o, ",%.9g,%.9g,%.9g,%.9g,%.9g", d.box[i].x1, d.box[i].y1, d.box[i].x2, d.box[i].y2, d.score[i]);   /* %.9g：float32 可逐位還原 */
                    else
                        fprintf(o, ",,,,,");
                }
                fprintf(o, "\n");
            }
            env_snapshot(cpu, &khz1, &ta1, &tb1);
            int err = jb->method <= POL_CENSUS_A ? pol.err : 0;
            fprintf(oj, "%d,%d,%d,%d,%d,%d,%.1f,%d,%d,%d,%d,%d,%d,%d,%d\n", j, jb->method, jb->cfg_id, rep, T, calls, late_max, late_frames, err,
                    khz0, khz1, ta0, ta1, tb0, tb1);
            fflush(o);
            fflush(oj);
        }
    }
    fclose(o);
    fclose(oj);
    printf("ok T=%d jobs=%d reps=%d pace=%d fps_milli=%d cpu=%d warmup=%d session_create_ms=%.1f timer_ovh_ns=%.1f\n", T, nj, reps, pace,
           fps_milli, cpu, wu, t_create, ovh_ns);
    return 0;
}
