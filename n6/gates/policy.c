#include "policy.h"

#include <string.h>

void policy_init(policy_t *p, const policy_cfg_t *c, uint32_t *scratch)
{
    memset(p, 0, sizeof(*p));
    p->c = *c;
    p->scratch = scratch;
    p->small_cur_t = -1;
    p->thr_full = diff16_thr_count(DIFF16_G * DIFF16_G, c->g);
}

static int diff_fires(policy_t *p, const uint8_t *img)
{
    diff16_small(img, p->small_cur);
    p->small_cur_t = p->t;
    p->n_diff++;
    return diff16_count(p->small_cur, p->small_ref, NULL, p->c.pix) >= p->thr_full;
}

int policy_step(policy_t *p, const uint8_t *img)
{
    int t = p->t_next++;
    p->t = t;
    if (t == 0)
        return R_INIT;
    int gap = t - p->k;
    const policy_cfg_t *c = &p->c;
    switch (c->kind) {
    case POL_EVERY:
        return R_TIMEOUT;
    case POL_FIXED:
        return gap >= c->N ? R_TIMEOUT : R_NONE;
    case POL_FIXED_E:
        if (p->nface > 0)
            return gap >= c->N ? R_TIMEOUT : R_NONE;
        return gap >= c->Ne ? R_EMPTY : R_NONE;
    case POL_FDIFF_T:
        if (gap >= c->N)
            return R_TIMEOUT;
        return diff_fires(p, img) ? R_DIFF : R_NONE;
    case POL_CDSTAR:
    case POL_CENSUS_A:
        if (p->nface > 0) {
            if (gap >= c->N)
                return R_TIMEOUT;
            int nf = p->nface < POL_MAXFACE ? p->nface : POL_MAXFACE;
            for (int f = 0; f < nf; f++) {
                int ke = p->face[f].n;
                if (ke == 0)
                    continue;
                int M = p->face_M[f];
                int fails = census_fails(img, &p->face[f], ke, c->d, M);
                p->n_census_pts += (uint32_t)ke;
                if (fails >= M)
                    return R_VERIFY;
            }
            return R_NONE;
        }
        if (c->kind == POL_CENSUS_A)                 /* census A：沒臉時只靠 Ne 定期呼叫，不跑差分 */
            return gap >= c->Ne ? R_EMPTY : R_NONE;
        if (gap >= c->Ne)
            return R_TIMEOUT;
        return diff_fires(p, img) ? R_DIFF : R_NONE;
    }
    return R_NONE;
}

void policy_keyframe(policy_t *p, const uint8_t *img, const gate_box_t *boxes, int n)
{
    const policy_cfg_t *c = &p->c;
    p->k = p->t;
    p->nface = n;
    int need_ref = (c->kind == POL_FDIFF_T) || (c->kind == POL_CDSTAR && n == 0);
    if (need_ref) {
        if (p->small_cur_t != p->t)
            diff16_small(img, p->small_cur);
        memcpy(p->small_ref, p->small_cur, sizeof(p->small_ref));
    }
    p->small_cur_t = -1;
    if (c->kind == POL_CDSTAR || c->kind == POL_CENSUS_A) {
        int nf = n < POL_MAXFACE ? n : POL_MAXFACE;
        for (int f = 0; f < nf; f++) {
            int got = census_select(img, &boxes[f], c->K, c->band, c->min_dist, p->scratch, &p->face[f]);
            if (got < 0) {
                p->err++;
                p->face[f].n = 0;
                got = 0;
            }
            p->face_M[f] = got > 0 ? census_min_fails(c->r, got) : 0;
        }
    }
}
