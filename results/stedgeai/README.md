# YOLOv8n-Face 320 vs BlazeFace 128：ST Edge AI Core 編譯到 STM32N6 的數據（2026-12-09）

**目的：** BlazeFace 128 對論文來說太輕。先看第三方 YOLOv8n-Face 320×320 在 N6 上的成本，再決定要不要換偵測器。

**做法：**
- 用 ST Edge AI Core 4.1.0（`stedgeai generate --target stm32n6 --st-neural-art`）把模型編譯到 Neural-ART NPU。
- 兩套編譯設定：
  - 內建 `default`
  - `N6_scripts/user_neuralart.json` 的 `profile_default`（-O3），表中寫作 n6_O3
- 兩套結果幾乎一樣，下表數字取 n6_O3。

**沒有接板子。** 推論時間是 Neural-ART 編譯器逐 epoch 的週期估算：
- 來源是 `network_c_info.json` 的 `power_estimates.max_cycles` 加總，以 NPU 1 GHz 換算。
- ST 文件註明這是估算，可能和實機不同。

為了知道估算偏多少，也編譯了兩個 ST 有公布實機數字的模型：
- ST 官方 YOLOv8n 320 人體版：架構和人臉版相同，都是單一類別。
- BlazeFace 128。

拿這兩個的估算和 ST 在 STM32N6570-DK 上的實測對照。

## 主要數字

| | YOLOv8n-Face 320（本專案匯出） | BlazeFace front 128（目前使用） | 倍數 |
|---|---|---|---|
| 參數 | 3,005,843 | — | |
| NPU 運算量（編譯器 ops） | 2.03 G | 0.082 G | ≈25× |
| 權重（外部 flash） | 2,959 KiB | 106 KiB | ≈28× |
| activation（內部 NPU RAM） | 840 KiB | 528 KiB | 1.6× |
| epoch：純 NPU / 混合 / 純 CPU | 102 / 6 / 4 | 54 / 22 / 5 | |
| **編譯器估算推論時間** | **27.4 ms** | **3.2 ms** | ≈8.7× |
| 理想記憶體下的估算 | 15.7 ms | 2.6 ms | |
| ST 實機實測（同架構／同模型） | 32.26 ms（YOLOv8n 320 人體 tflite） | 5.09 ms | ≈6.3× |

### 估算和實機差多少

| 模型 | 本機編譯器估算 | ST 實測（STM32N6570-DK） | 估算 ÷ 實測 | activation：本機 / ST 公布 |
|---|---|---|---|---|
| ST YOLOv8n 320 人體（tflite） | 29.7 ms | 32.26 ms | 0.92 | 758.31 / 758.31 KiB |
| BlazeFace front 128 | 3.2 ms | 5.09 ms | 0.62 | 528 / 528 KiB |

- **activation 和 ST 公布值完全一致**，所以記憶體數字可以直接用。
- **推論時間的估算一律偏低。** BlazeFace 偏得多，因為它有 22 個混合 epoch 和 5 個純 CPU epoch，CPU 部分不在 NPU 週期估算裡。
- **人臉版 YOLOv8n 的編譯結果和 ST 人體版 QDQ ONNX 一致**：同格式、同架構，估算時間、權重、activation 都相同。人體版 tflite 實測是 32.26 ms，人臉版實機應該在同一級距，但仍要上板子量才能寫進論文。
- **權重差異：** BlazeFace 權重 106 KiB，ST 公布 150.97 KiB。ST 的數字來自 X-CUBE-AI 10.2 / STEdgeAI 2.2，本機是 4.1，版本不同。

## 量化後還偵測得到臉嗎

詳見 [yolo_face_sanity.md](yolo_face_sanity.md)。用的是 120 張 held-out 影格，和校正影格來自不同影片。

- **INT8 和 float 幾乎一樣。** 框的 IoU 中位數 0.923，沒有任何一個框 IoU 低於 0.5；有輸出的影格數也幾乎相同。
- **300-VW：** YOLO 抓到 40/40 張 GT 臉，BlazeFace 抓到 36/40。
- **ChokePoint：** YOLO 在 22/40 張影格有輸出，BlazeFace 只有 6/40。
  - YOLO 多出的框大多不在人工標註裡。
  - 我在本機逐一看過 INT8 模型的 24 個框，全部是真的人臉：多半是走廊遠處 24–56 px 的小臉，還有一張隔著玻璃門的臉。
  - 也就是說，**ChokePoint 標註和 BlazeFace 都漏掉了遠處的小臉**。換偵測器會改變 ChokePoint 上「有臉／沒臉」片段的組成，`SEGMENT_SPLIT.md` 的 ChokePoint 結論要重跑才知道會不會變。
- **AMI：** YOLO 33/40、BlazeFace 31/40 張影格有輸出。AMI 沒有人工標註，所以無法判斷對錯。

## 模型來源與匯出

- **權重：** [lindevs/yolov8-face](https://github.com/lindevs/yolov8-face) 1.0.1 版的 `yolov8n-face-lindevs.pt`。
  - repo 為 MIT 授權。
  - 在 WIDER FACE 上訓練，純偵測、單一類別。
  - SHA256 和 README 公布值相符。
  - README 公布的 WIDER FACE val（640 輸入）：Easy 93.79 / Medium 91.82 / Hard 79.38。**320 輸入的 AP 沒有量。**
  - 注意：訓練用的是 ultralytics（AGPL-3.0），論文或產品使用前要確認授權。
- **匯出：** ultralytics 8.4.231 的 `format="stedgeai"`（ST 合作的匯出路徑）。
  - 框座標除以輸入尺寸，正規化到 [0, 1]，好跟分數共用一個 INT8 scale。
  - 用 onnxruntime 做整張圖的 QDQ INT8，權重 per-channel，opset 17。和 ST 官方 `yolov8_320_qdq_int8_od_coco-person.onnx` 同格式，檔案大小 3,396,616 vs 3,396,740 bytes。
- **校正影格：** 360 張，300-VW、AMI、ChokePoint 各 120 張，用 `scripts/extract_calib_frames.py` 抽，都是已核准的資料集。

## 這份數據還不能回答的事

- **實機時間：** 要 STM32N6570-DK（`stedgeai validate --mode target`，或 NPU_Validation 專案），或 ST Edge AI Developer Cloud 的實機 benchmark（要用使用者的 myST 帳號登入）。
- **前處理成本：** 320 letterbox 和 128 直接拉伸的成本不同，這裡都沒算。
- **320 輸入在 WIDER FACE 上的準確度**，以及換偵測器後 census gate 實驗的結果。後者要用 YOLO 重建三個資料集的偵測快取，再重跑掃描。

## 重跑

```
# 匯出環境（torch CPU + ultralytics；和實驗用的 .venv 分開）
python -m venv .venv_export
.venv_export/Scripts/python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.venv_export/Scripts/python -m pip install ultralytics "onnx>=1.16,<1.19" onnxruntime onnxslim scipy

.venv/Scripts/python scripts/extract_calib_frames.py          # 校正／held-out 影格 → cache/yolo_calib/
.venv_export/Scripts/python scripts/export_yolov8n_face.py    # → models/yolov8n_face_320/*.onnx
.venv/Scripts/python scripts/stedgeai_bench.py                # → results/stedgeai/summary.csv、reports/
.venv_export/Scripts/python scripts/yolo_face_sanity.py       # → results/stedgeai/yolo_face_sanity.md
```

ST 參考模型的位置：
- `models/st_ref/`：從 [stm32-hotspot/ultralytics](https://github.com/stm32-hotspot/ultralytics/tree/main/examples/YOLOv8-STEdgeAI/stedgeai_models/object_detection) 下載。
- ST 實測數字：取自 Hugging Face 上 [STMicroelectronics/yolov8n](https://huggingface.co/STMicroelectronics/yolov8n) 和 [STMicroelectronics/face_detect_front](https://huggingface.co/STMicroelectronics/face_detect_front) 的 model card。
