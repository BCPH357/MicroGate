/* kalman 對照組（Albireo 式）：每張臉一個等速 Kalman 濾波器（狀態 cx, cy, w, h 與各自速度，8 維），
 * 跳過的幀輸出預測框；預測的中心不確定度 sqrt(P00 + P11) / max(w, 1) > 門檻、或滿 N 幀才重跑偵測。
 * 和 gate_sim/methods/kalman.py 同一套公式（double）；關聯用「最大化總 IoU」的一對一匹配（臉數少，窮舉），
 * IoU < assoc 的配對丟掉。不讀影像。
 */
#ifndef KALMAN_H
#define KALMAN_H

#include "gate_img.h"

#define KF_MAXT 8

typedef struct {
    double x[8];
    double P[8][8];
} kf_track_t;

typedef struct {
    /* 參數 */
    double R[4], Q[8], P0[8], assoc, unc_thresh;
    int N, N_empty;
    /* 狀態 */
    int n, t, t_next, k;              /* t = 目前這一幀；k = 上一次呼叫的幀 */
    kf_track_t tr[KF_MAXT];
} kf_t;

void kf_init(kf_t *kf, double meas_std_pos, double meas_std_size, double proc_std_pos, double proc_std_size,
             double proc_std_vel, double init_std_vel, double assoc_iou, double unc_thresh, int N, int N_empty);

/* 每幀呼叫一次（t = 0, 1, …）：回傳 0 = 不呼叫，否則原因（1 INIT、2 VERIFY、3 TIMEOUT、4 EMPTY）。
 * 會先做預測（有追蹤時），呼叫幀接著要呼叫 kf_update。 */
int kf_step(kf_t *kf);

/* 呼叫偵測器後：用偵測框更新（關聯、Kalman 更新、新臉建軌） */
void kf_update(kf_t *kf, const gate_box_t *boxes, int n);

/* 目前的預測框（px）；回傳框數 */
int kf_boxes(const kf_t *kf, double (*out)[4]);

#endif
