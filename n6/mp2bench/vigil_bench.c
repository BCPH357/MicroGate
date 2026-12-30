/* MP2 的 VIGIL 80×80 模型計時：ONNX Runtime C API ＋ VSINPU（NPU），模型 = 逐張量 int8 QDQ（scripts/mp2/vigil_pertensor.py）。
 * 對應 PC 的 vigil_model（轉 float NCHW ＋ session.run）與 N6 的 vigil_model（快取同步 ＋ NPU）。
 * 輸入照 PC 版：vigil_down80 → vigil_pack（目前幀、|目前 − 前一幀|，80×80×6 channel-last；第 0 幀的前一幀 = 自己），
 * 這兩步不計時（在 gate_bench 量）；計時的是「轉 float NCHW（不除 255：/255 已摺進第一層權重）＋ OrtRun ＋ 取輸出」。
 * 冷快取：每幀計時前寫 8 MB 緩衝區（同 d_bench）。
 *   vigil_bench <model.onnx> <in.bin> <out.csv> <reps> <warmup_frames> <cold|warm> <cpu> */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "onnxruntime_c_api.h"
#include "vigil_gate.h"

ORT_API_STATUS(OrtSessionOptionsAppendExecutionProvider_VSINPU, _In_ OrtSessionOptions* options);

#define FB (320 * 320 * 3)
#define G2 (VIGIL_G * VIGIL_G)
#define FLUSH_BYTES ((size_t)8 << 20)

static const OrtApi *A;
static uint8_t *fbuf;
static double ovh_ns;

static void chk(OrtStatus *s, const char *what)
{
    if (s) { fprintf(stderr, "ORT error at %s: %s\n", what, A->GetErrorMessage(s)); exit(3); }
}

static inline double now_ns(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC_RAW, &t);
    return (double)t.tv_sec * 1e9 + (double)t.tv_nsec;
}

static void flush(void)
{
    volatile uint8_t *p = fbuf;
    for (size_t i = 0; i < FLUSH_BYTES; i += 64)
        p[i]++;
    __asm__ volatile("dsb sy" ::: "memory");
}

static int cmpd(const void *a, const void *b)
{
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static double us(double a, double b) { double v = b - a - ovh_ns; return (v > 0 ? v : 0) / 1e3; }

int main(int argc, char **argv)
{
    if (argc < 8) { fprintf(stderr, "usage: vigil_bench <model> <in.bin> <out.csv> <reps> <warmup> <cold|warm> <cpu>\n"); return 1; }
    int reps = atoi(argv[4]), wu = atoi(argv[5]), cold = strcmp(argv[6], "cold") == 0, cpu = atoi(argv[7]);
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
    if (fread(buf, 1, (size_t)n, f) != (size_t)n) { fprintf(stderr, "short read\n"); return 2; }
    fclose(f);
    int32_t T;
    memcpy(&T, buf + 4, 4);
    size_t off = 112 + (size_t)T + (size_t)T * 64 + (size_t)T + (size_t)T + (size_t)T * 64;
    if (memcmp(buf, "PCB1", 4) != 0 || off + (size_t)T * FB != (size_t)n) { fprintf(stderr, "bad input\n"); return 2; }
    const uint8_t *frames = buf + off;
    /* 每幀的 VIGIL 輸入（不計時） */
    uint8_t *vin = malloc((size_t)T * VIGIL_IN_BYTES);
    static uint8_t cur[VIGIL_SMALL_BYTES], prev[VIGIL_SMALL_BYTES];
    for (int k = 0; k < T; k++) {
        vigil_down80(frames + (size_t)k * FB, cur);
        vigil_pack(cur, k ? prev : cur, vin + (size_t)k * VIGIL_IN_BYTES);
        memcpy(prev, cur, sizeof(cur));
    }

    A = OrtGetApiBase()->GetApi(ORT_API_VERSION);
    OrtEnv *env;
    chk(A->CreateEnv(ORT_LOGGING_LEVEL_WARNING, "vigil_bench", &env), "env");
    OrtSessionOptions *so;
    chk(A->CreateSessionOptions(&so), "so");
    chk(A->SetIntraOpNumThreads(so, 1), "intra");
    chk(A->SetInterOpNumThreads(so, 1), "inter");
    chk(A->AddFreeDimensionOverrideByName(so, "N", 1), "N=1");
    chk(OrtSessionOptionsAppendExecutionProvider_VSINPU(so), "vsinpu");
    double t0 = now_ns();
    OrtSession *sess;
    chk(A->CreateSession(env, argv[1], so, &sess), "session");
    double t_create = (now_ns() - t0) / 1e6;
    OrtMemoryInfo *mi;
    chk(A->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &mi), "meminfo");
    float *x = aligned_alloc(64, sizeof(float) * 6 * G2);
    float *y = aligned_alloc(64, sizeof(float) * VIGIL_FEAT);
    int64_t ish[4] = {1, 6, VIGIL_G, VIGIL_G}, osh[2] = {1, VIGIL_FEAT};
    OrtValue *vi = NULL, *vo = NULL;
    chk(A->CreateTensorWithDataAsOrtValue(mi, x, sizeof(float) * 6 * G2, ish, 4, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &vi), "in");
    chk(A->CreateTensorWithDataAsOrtValue(mi, y, sizeof(float) * VIGIL_FEAT, osh, 2, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &vo), "out");
    const char *in_names[1] = {"x"}, *out_names[1] = {"feat"};
    fbuf = aligned_alloc(64, FLUSH_BYTES);
    memset(fbuf, 1, FLUSH_BYTES);
    {
        enum { M = 20001 };
        static double d[M];
        for (int i = 0; i < M; i++) { double p = now_ns(); double q = now_ns(); d[i] = q - p; }
        qsort(d, M, sizeof(double), cmpd);
        ovh_ns = d[M / 2];
    }
    FILE *o = fopen(argv[3], "w");
    fprintf(o, "rep,frame,pre_us,run_us,out_us");
    for (int i = 0; i < VIGIL_FEAT; i++) fprintf(o, ",f%d", i);
    fprintf(o, "\n");
    int nw = wu < T ? wu : T;
    for (int r = -1; r < reps; r++) {
        int nf = r < 0 ? nw : T;
        for (int k = 0; k < nf; k++) {
            const uint8_t *v = vin + (size_t)k * VIGIL_IN_BYTES;
            if (cold) flush();
            double a = now_ns();
            for (int c = 0; c < 6; c++) {
                float *dst = x + (size_t)c * G2;
                for (int i = 0; i < G2; i++)
                    dst[i] = (float)v[6 * i + c];
            }
            double b = now_ns();
            chk(A->Run(sess, NULL, in_names, (const OrtValue *const *)&vi, 1, out_names, 1, &vo), "run");
            double c2 = now_ns();
            float *yy;
            chk(A->GetTensorMutableData(vo, (void **)&yy), "get");
            double e = now_ns();
            if (yy != y) { fprintf(stderr, "output not in preallocated buffer\n"); return 4; }
            if (r < 0)
                continue;
            fprintf(o, "%d,%d,%.3f,%.3f,%.3f", r, k, us(a, b), us(b, c2), us(c2, e));
            for (int i = 0; i < VIGIL_FEAT; i++) fprintf(o, ",%.7g", r == 0 ? yy[i] : 0.0f);
            fprintf(o, "\n");
        }
    }
    fclose(o);
    printf("ok T=%d reps=%d mode=%s cpu=%d session_create_ms=%.1f timer_ovh_ns=%.1f\n", T, reps, argv[6], cpu, t_create, ovh_ns);
    return 0;
}
