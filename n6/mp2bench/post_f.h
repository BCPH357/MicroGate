#ifndef POST_F_H
#define POST_F_H
#include <stdint.h>
#include "gate_img.h"

typedef struct {                       /* 和 n6/fw/app/bench.h 的 dets_t 相同 */
    int n;
    gate_box_t box[10];
    float score[10];
} dets_t;

int post_decode_f(const float *v, dets_t *d);

#endif
