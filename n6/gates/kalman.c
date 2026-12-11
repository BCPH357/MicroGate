#include "kalman.h"

#include <math.h>
#include <string.h>

void kf_init(kf_t *kf, double rp, double rs, double qp, double qs, double qv, double iv, double assoc, double unc, int N,
             int N_empty)
{
    memset(kf, 0, sizeof(*kf));
    double R[4] = {rp * rp, rp * rp, rs * rs, rs * rs};
    double Q[8] = {qp * qp, qp * qp, qs * qs, qs * qs, qv * qv, qv * qv, qv * qv, qv * qv};
    double P0[8] = {rp * rp, rp * rp, rs * rs, rs * rs, iv * iv, iv * iv, iv * iv, iv * iv};
    memcpy(kf->R, R, sizeof(R));
    memcpy(kf->Q, Q, sizeof(Q));
    memcpy(kf->P0, P0, sizeof(P0));
    kf->assoc = assoc;
    kf->unc_thresh = unc;
    kf->N = N;
    kf->N_empty = N_empty;
}

static void x_to_box(const double *x, double *b)
{
    double w = x[2] < 1.0 ? 1.0 : x[2], h = x[3] < 1.0 ? 1.0 : x[3];
    b[0] = x[0] - w / 2;
    b[1] = x[1] - h / 2;
    b[2] = x[0] + w / 2;
    b[3] = x[1] + h / 2;
}

static double iou(const double *a, const double *b)
{
    double x1 = a[0] > b[0] ? a[0] : b[0], y1 = a[1] > b[1] ? a[1] : b[1];
    double x2 = a[2] < b[2] ? a[2] : b[2], y2 = a[3] < b[3] ? a[3] : b[3];
    double iw = x2 - x1 > 0 ? x2 - x1 : 0, ih = y2 - y1 > 0 ? y2 - y1 : 0;
    double inter = iw * ih;
    double aa = (a[2] - a[0] > 0 ? a[2] - a[0] : 0) * (a[3] - a[1] > 0 ? a[3] - a[1] : 0);
    double ab = (b[2] - b[0] > 0 ? b[2] - b[0] : 0) * (b[3] - b[1] > 0 ? b[3] - b[1] : 0);
    double u = aa + ab - inter;
    return u > 0 ? inter / (u > 1e-12 ? u : 1e-12) : 0.0;
}

static void predict(const kf_t *kf, kf_track_t *t)
{
    double x[8], P[8][8], FP[8][8];
    for (int i = 0; i < 8; i++)
        x[i] = t->x[i] + (i < 4 ? t->x[i + 4] : 0.0);
    /* FP = F P；P' = FP Fᵀ + Q（F = I + 右上 I4） */
    for (int i = 0; i < 8; i++)
        for (int j = 0; j < 8; j++)
            FP[i][j] = t->P[i][j] + (i < 4 ? t->P[i + 4][j] : 0.0);
    for (int i = 0; i < 8; i++)
        for (int j = 0; j < 8; j++)
            P[i][j] = FP[i][j] + (j < 4 ? FP[i][j + 4] : 0.0) + (i == j ? kf->Q[i] : 0.0);
    memcpy(t->x, x, sizeof(x));
    memcpy(t->P, P, sizeof(P));
}

static int inv4(double A[4][4], double out[4][4])
{
    double M[4][8];
    for (int i = 0; i < 4; i++)
        for (int j = 0; j < 8; j++)
            M[i][j] = j < 4 ? A[i][j] : (j - 4 == i ? 1.0 : 0.0);
    for (int c = 0; c < 4; c++) {
        int p = c;
        for (int r = c + 1; r < 4; r++)
            if (fabs(M[r][c]) > fabs(M[p][c]))
                p = r;
        if (M[p][c] == 0.0)
            return -1;
        if (p != c)
            for (int j = 0; j < 8; j++) {
                double tmp = M[c][j];
                M[c][j] = M[p][j];
                M[p][j] = tmp;
            }
        double d = M[c][c];
        for (int j = 0; j < 8; j++)
            M[c][j] /= d;
        for (int r = 0; r < 4; r++) {
            if (r == c)
                continue;
            double f = M[r][c];
            for (int j = 0; j < 8; j++)
                M[r][j] -= f * M[c][j];
        }
    }
    for (int i = 0; i < 4; i++)
        for (int j = 0; j < 4; j++)
            out[i][j] = M[i][j + 4];
    return 0;
}

static void update(const kf_t *kf, kf_track_t *t, const double *z)
{
    double S[4][4], Si[4][4], K[8][4], P[8][8];
    for (int i = 0; i < 4; i++)
        for (int j = 0; j < 4; j++)
            S[i][j] = t->P[i][j] + (i == j ? kf->R[i] : 0.0);
    inv4(S, Si);
    for (int i = 0; i < 8; i++)
        for (int j = 0; j < 4; j++) {
            double s = 0;
            for (int m = 0; m < 4; m++)
                s += t->P[i][m] * Si[m][j];
            K[i][j] = s;
        }
    double y[4];
    for (int i = 0; i < 4; i++)
        y[i] = z[i] - t->x[i];
    for (int i = 0; i < 8; i++) {
        double s = 0;
        for (int m = 0; m < 4; m++)
            s += K[i][m] * y[m];
        t->x[i] += s;
    }
    /* P = (I − K H) P = P − K (H P)，H P = P 的前 4 列 */
    for (int i = 0; i < 8; i++)
        for (int j = 0; j < 8; j++) {
            double s = 0;
            for (int m = 0; m < 4; m++)
                s += K[i][m] * t->P[m][j];
            P[i][j] = t->P[i][j] - s;
        }
    memcpy(t->P, P, sizeof(P));
}

/* 最大化總 IoU 的一對一匹配（窮舉；臉數 ≤ KF_MAXT） */
static void best_assign(int n, int m, double C[KF_MAXT][KF_MAXT], int depth, int *cur, int *used, double s, double *best,
                        int *best_map)
{
    if (depth == n) {
        if (s > *best) {
            *best = s;
            memcpy(best_map, cur, sizeof(int) * (size_t)n);
        }
        return;
    }
    int free_cols = 0;
    for (int j = 0; j < m; j++)
        free_cols += !used[j];
    if (n - depth > free_cols) {           /* 列比行多：這一列可以不配 */
        cur[depth] = -1;
        best_assign(n, m, C, depth + 1, cur, used, s, best, best_map);
    }
    for (int j = 0; j < m; j++) {
        if (used[j])
            continue;
        used[j] = 1;
        cur[depth] = j;
        best_assign(n, m, C, depth + 1, cur, used, s + C[depth][j], best, best_map);
        used[j] = 0;
    }
}

void kf_update(kf_t *kf, const gate_box_t *boxes, int nb)
{
    double det[KF_MAXT][4], z[KF_MAXT][4];
    if (nb > KF_MAXT)
        nb = KF_MAXT;
    for (int b = 0; b < nb; b++) {
        det[b][0] = (double)boxes[b].x1 * GATE_W;
        det[b][1] = (double)boxes[b].y1 * GATE_H;
        det[b][2] = (double)boxes[b].x2 * GATE_W;
        det[b][3] = (double)boxes[b].y2 * GATE_H;
        z[b][0] = (det[b][0] + det[b][2]) / 2;
        z[b][1] = (det[b][1] + det[b][3]) / 2;
        z[b][2] = det[b][2] - det[b][0];
        z[b][3] = det[b][3] - det[b][1];
    }
    kf_track_t nt[KF_MAXT];
    int nn = 0, used_det[KF_MAXT] = {0};
    if (kf->n && nb) {
        double C[KF_MAXT][KF_MAXT], tb[4];
        for (int i = 0; i < kf->n; i++) {
            x_to_box(kf->tr[i].x, tb);
            for (int j = 0; j < nb; j++)
                C[i][j] = iou(tb, det[j]);
        }
        int cur[KF_MAXT], used[KF_MAXT] = {0}, map[KF_MAXT];
        double best = -1.0;
        best_assign(kf->n, nb, C, 0, cur, used, 0.0, &best, map);
        for (int i = 0; i < kf->n; i++) {
            int j = map[i];
            if (j < 0 || C[i][j] < kf->assoc)
                continue;
            nt[nn] = kf->tr[i];
            update(kf, &nt[nn], z[j]);
            nn++;
            used_det[j] = 1;
        }
    }
    for (int j = 0; j < nb && nn < KF_MAXT; j++) {
        if (used_det[j])
            continue;
        memset(&nt[nn], 0, sizeof(nt[nn]));
        for (int i = 0; i < 4; i++)
            nt[nn].x[i] = z[j][i];
        for (int i = 0; i < 8; i++)
            nt[nn].P[i][i] = kf->P0[i];
        nn++;
    }
    memcpy(kf->tr, nt, sizeof(kf_track_t) * (size_t)nn);
    kf->n = nn;
    kf->k = kf->t;
}

int kf_step(kf_t *kf)
{
    int t = kf->t_next++;
    kf->t = t;
    if (t == 0)
        return 1;
    if (kf->n == 0)
        return (t - kf->k >= kf->N_empty) ? 4 : 0;
    double unc = 0.0;
    for (int i = 0; i < kf->n; i++) {
        predict(kf, &kf->tr[i]);
        double w = kf->tr[i].x[2] < 1.0 ? 1.0 : kf->tr[i].x[2];
        double u = sqrt(kf->tr[i].P[0][0] + kf->tr[i].P[1][1]) / w;
        if (u > unc)
            unc = u;
    }
    if (t - kf->k >= kf->N)
        return 3;
    if (unc > kf->unc_thresh)
        return 2;
    return 0;
}

int kf_boxes(const kf_t *kf, double (*out)[4])
{
    for (int i = 0; i < kf->n; i++)
        x_to_box(kf->tr[i].x, out[i]);
    return kf->n;
}
