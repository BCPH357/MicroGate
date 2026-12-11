# YOLOv8n-Face 320 量化 sanity check（held-out 影格）

conf ≥ 0.5、NMS IoU 0.5；BlazeFace 是既有快取（ST 前處理、conf 0.5）。
「抓到」＝偵測框與原始 GT 框的中心互相落在對方框內（各資料集框的畫法不同，不用 IoU）。

| 資料集 | 影格 | 有 GT 的影格 / 臉 | 模型 | 抓到 GT 臉 | 多出的框 | 有輸出框的影格 |
|---|---|---|---|---|---|---|
| ami | 40 | — | float | —（無 GT） | — | 33/40 |
| ami | 40 | — | int8 | —（無 GT） | — | 33/40 |
| ami | 40 | — | blazeface | —（無 GT） | — | 31/40 |
| chokepoint | 40 | 30 / 4 | float | 4/4 | 9 | 23/40 |
| chokepoint | 40 | 30 / 4 | int8 | 4/4 | 8 | 22/40 |
| chokepoint | 40 | 30 / 4 | blazeface | 4/4 | 1 | 6/40 |
| vw300 | 40 | 40 / 40 | float | 40/40 | 0 | 40/40 |
| vw300 | 40 | 40 / 40 | int8 | 40/40 | 0 | 40/40 |
| vw300 | 40 | 40 / 40 | blazeface | 36/40 | 1 | 36/40 |

float 與 INT8 的框對應（float 每個框配上最近的 INT8 框）：n=103，IoU 中位數 0.923，平均 0.903，<0.5 的比例 0.000
