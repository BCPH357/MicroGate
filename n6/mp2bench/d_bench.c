/* MP2 偵測器 D 的分段計時：ONNX Runtime C API ＋ VSINPU（NPU），模型 = 逐張量 QDQ 的計算等價改寫版 v_roi_nodil。
 * 範圍對齊 N6 的 D（E1）：從記憶體裡 letterbox 好的 320×320 RGB 開始，到 NMS 後的框；不含 letterbox。
 *   a. 設定輸入：HWC uint8 → NCHW float32 ÷ 255（模型輸入是 float；第一個 QuantizeLinear 在圖裡，不在 C 做）
 *   b. 推論：OrtRun（含 ONNX Runtime 把資料交給 NPU、NPU 執行、取回；圖裡的量化／反量化都算在這段）
 *   c. 讀輸出：取輸出張量指標（輸出是事先配置好的 float [1,5,2100]，ORT 直接寫進去）
 *   d. 後處理：post_f.c（= N6 post.c 少掉反量化；最後的 DequantizeLinear 已在圖裡算過）
 * 冷快取（cold）：每幀計時前寫一塊 8 MB 緩衝區洗掉 CPU 的 L1／L2（A35 L2 共用 512 KB；對應 PC 的 64 MB、N6 的 D-cache clean+invalidate）。
 *
 *   d_bench <model.onnx> <in.bin（cache/pc_bench 的格式）> <out.csv> <reps> <warmup_frames> <cold|warm> <cpu>
 * 計時：clock_gettime(CLOCK_MONOTONIC_RAW)，扣掉空計時開銷（中位數）。 */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "onnxruntime_c_api.h"
#include "post_f.h"

/* libonnxruntime.so 1.19.2 匯出的 VSINPU 註冊函式（core/providers/vsinpu/vsinpu_provider_factory.h） */
ORT_API_STATUS(OrtSessionOptionsAppendExecutionProvider_VSINPU, _In_ OrtSessionOptions* options);

#define FB (320 * 320 * 3)
#define HW (320 * 320)
#define NOUT (5 * 2100)
#define FLUSH_BYTES ((size_t)8 << 20)

static const OrtApi *A;
static uint8_t *fbuf;
static double ovh_ns;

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

static void calibrate(void)
{
    enum { M = 20001 };
    static double d[M];
    for (int i = 0; i < M; i++) { double x = now_ns(); double y = now_ns(); d[i] = y - x; }
    qsort(d, M, sizeof(double), cmpd);
    ovh_ns = d[M / 2];
}

static double us(double a, double b) { double v = b - a - ovh_ns; return (v > 0 ? v : 0) / 1e3; }

int main(int argc, char **argv)
{
    if (argc < 8) {
        fprintf(stderr, "usage: d_bench <model.onnx> <in.bin> <out.csv> <reps> <warmup> <cold|warm> <cpu>\n");
        return 1;
    }
    int reps = atoi(argv[4]), wu = atoi(argv[5]), cold = strcmp(argv[6], "cold") == 0, cpu = atoi(argv[7]);
    cpu_set_t cs;
    CPU_ZERO(&cs);
    CPU_SET(cpu, &cs);
    if (sched_setaffinity(0, sizeof(cs), &cs)) { perror("affinity"); return 2; }

    /* 讀 pc_bench 格式的輸入檔，只用影格（hdr 112 B；T = hdr 的第二個欄位） */
    FILE *f = fopen(argv[2], "rb");
    if (!f) { perror("in.bin"); return 2; }
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    uint8_t *buf = malloc((size_t)n);
    if (fread(buf, 1, (size_t)n, f) != (size_t)n) { fprintf(stderr, "short read\n"); return 2; }
    fclose(f);
    if (memcmp(buf, "PCB1", 4) != 0) { fprintf(stderr, "bad header\n"); return 2; }
    int32_t T;
    memcpy(&T, buf + 4, 4);
    size_t off = 112 + (size_t)T + (size_t)T * 64 + (size_t)T + (size_t)T + (size_t)T * 64;
    if (off + (size_t)T * FB != (size_t)n) { fprintf(stderr, "size mismatch\n"); return 2; }
    const uint8_t *frames = buf + off;

    A = OrtGetApiBase()->GetApi(ORT_API_VERSION);
    OrtEnv *env;
    chk(A->CreateEnv(ORT_LOGGING_LEVEL_WARNING, "d_bench", &env), "env");
    OrtSessionOptions *so;
    chk(A->CreateSessionOptions(&so), "so");
    chk(A->SetIntraOpNumThreads(so, 1), "intra");
    chk(A->SetInterOpNumThreads(so, 1), "inter");
    chk(A->SetSessionGraphOptimizationLevel(so, ORT_ENABLE_ALL), "opt");
    chk(OrtSessionOptionsAppendExecutionProvider_VSINPU(so), "vsinpu");
    double t0 = now_ns();
    OrtSession *sess;
    chk(A->CreateSession(env, argv[1], so, &sess), "session");
    double t_create = (now_ns() - t0) / 1e6;

    OrtMemoryInfo *mi;
    chk(A->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &mi), "meminfo");
    float *xin = aligned_alloc(64, sizeof(float) * 3 * HW);
    float *yout = aligned_alloc(64, sizeof(float) * NOUT);
    int64_t ishape[4] = {1, 3, 320, 320}, oshape[3] = {1, 5, 2100};
    OrtValue *vin = NULL, *vout = NULL;
    chk(A->CreateTensorWithDataAsOrtValue(mi, xin, sizeof(float) * 3 * HW, ishape, 4, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &vin), "in");
    chk(A->CreateTensorWithDataAsOrtValue(mi, yout, sizeof(float) * NOUT, oshape, 3, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &vout), "out");
    const char *in_names[1] = {"images"}, *out_names[1] = {"output0"};

    fbuf = aligned_alloc(64, FLUSH_BYTES);
    memset(fbuf, 1, FLUSH_BYTES);
    calibrate();

    FILE *o = fopen(argv[3], "w");
    fprintf(o, "rep,frame,in_us,run_us,out_us,post_us,total_us,n_cand,n,b0x1,b0y1,b0x2,b0y2,s0,b1x1,b1y1,b1x2,b1y2,s1,b2x1,b2y1,b2x2,b2y2,s2,b3x1,b3y1,b3x2,b3y2,s3\n");
    dets_t d;
    int nw = wu < T ? wu : T;
    for (int r = -1; r < reps; r++) {
        int nf = r < 0 ? nw : T;
        for (int k = 0; k < nf; k++) {
            const uint8_t *img = frames + (size_t)k * FB;
            if (cold) flush();
            double a = now_ns();
            for (int c = 0; c < 3; c++) {
                float *dst = xin + (size_t)c * HW;
                const uint8_t *s = img + c;
                for (int i = 0; i < HW; i++)
                    dst[i] = (float)s[3 * i] / 255.0f;
            }
            double b = now_ns();
            chk(A->Run(sess, NULL, in_names, (const OrtValue *const *)&vin, 1, out_names, 1, &vout), "run");
            double c2 = now_ns();
            float *y;
            chk(A->GetTensorMutableData(vout, (void **)&y), "getdata");
            double e = now_ns();
            int nc = post_decode_f(y, &d);
            double g = now_ns();
            if (y != yout) { fprintf(stderr, "output not in preallocated buffer\n"); return 4; }
            if (r < 0)
                continue;
            fprintf(o, "%d,%d,%.3f,%.3f,%.3f,%.3f,%.3f,%d,%d", r, k, us(a, b), us(b, c2), us(c2, e), us(e, g), us(a, g), nc, d.n);
            for (int i = 0; i < 4; i++) {
                if (i < d.n)
                    fprintf(o, ",%.7f,%.7f,%.7f,%.7f,%.6f", d.box[i].x1, d.box[i].y1, d.box[i].x2, d.box[i].y2, d.score[i]);
                else
                    fprintf(o, ",,,,,");
            }
            fprintf(o, "\n");
        }
    }
    fclose(o);
    printf("ok T=%d reps=%d mode=%s cpu=%d session_create_ms=%.1f timer_ovh_ns=%.1f\n", T, reps, argv[6], cpu, t_create, ovh_ns);
    return 0;
}
