/* census 閘門：框邊緣 K 個點的 5×5 census，和關鍵幀的模板比 Hamming 距離。
 * 和 PC 版（gate_sim/census.py、gate_sim/methods/census_gate.py、gate_sim/esl/engine.py）逐位元相同：
 *   取點   框（×320、Python round = 四捨六入五成雙）內外各 band px 的帶狀區域，扣掉影像邊 2 px；
 *          依 3×3 Sobel L1 梯度由大到小（同分依列、再依行）貪婪挑點，點距² ≥ min_dist²。
 *   census 24 個鄰點比中心亮 = 1，依列優先、略過中心打包成 24 bit。
 *   判斷   前 ke = min(K, 挑到的點數) 個點中，Hamming > d 的點數 ≥ ceil(r·ke) → 觸發（任一張臉觸發即呼叫）。
 */
#ifndef CENSUS_H
#define CENSUS_H

#include "gate_img.h"

#define CENSUS_KMAX 32
#define CENSUS_MAX_BAND 32768      /* 帶狀區域候選點上限（band 10 時理論最大約 2.5 萬） */

typedef struct {
    int n;                         /* 挑到的點數（≤ K） */
    int16_t y[CENSUS_KMAX], x[CENSUS_KMAX];
    uint32_t code[CENSUS_KMAX];    /* 關鍵幀的 census 碼 */
} census_face_t;

/* 關鍵幀：挑點並存模板。scratch 至少 CENSUS_MAX_BAND 個 uint32。回傳挑到的點數；候選點超過上限回傳 -1。 */
int census_select(const uint8_t *img, const gate_box_t *box, int K, int band, float min_dist, uint32_t *scratch,
                  census_face_t *face);

uint32_t census_code(const uint8_t *img, int y, int x);

/* 這一幀：前 ke 個點中 Hamming > d 的點數；數到 stop_at 就提早結束（stop_at ≤ 0 = 全部數完）。 */
int census_fails(const uint8_t *img, const census_face_t *face, int ke, int d, int stop_at);

/* ceil(r·ke)，和 Python math.ceil(r * ke) 相同（double）。 */
int census_min_fails(double r, int ke);

/* 候選點數（帶狀區域像素數），給成本分析用 */
int census_band_count(const gate_box_t *box, int band);

#endif
