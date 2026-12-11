# E0：偵測器正確性（stedgeai validate --mode target）

裝置：fpu,core_icache,core_dcache,npu_cache=1,mcu_freq=800MHz,noc_freq=400MHz,npu_freq=1000MHz,nic_freq=900MHz

| 輸入 | 推論時間_ms | cos | rmse | snr_dB | HW_SW |
|---|---|---|---|---|---|
| 隨機輸入（10 筆） | 21.698（21.696–21.699） | 0.999868 | 0.006241 | 35.80 | 90.0% / 8.9% |
| 重播片段真實影格（30 筆） | 21.698（21.695–21.702） | 0.999580 | 0.011078 | 30.81 | 90.0% / 8.9% |

cos／rmse／snr：板上 NPU 的 int8 輸出（反量化）對 stedgeai 在 PC 上跑原始 QDQ ONNX 的輸出。

## 解碼成框後和 PC（onnxruntime，同一個 QDQ 模型）逐幀比（30 張真實影格）

- 框數相同的幀：30/30；配對框 28 個
- 配對框座標最大差：5.5559 px（320 輸入上）；最小 IoU：0.828571；分數最大差：0.073789
- int8 輸出逐元素相同的比例：0.484（最大差 116 個量化階）
- stedgeai 的參考輸出 vs 本專案 onnxruntime：最大絕對差 0.1606

板上 NPU 和 PC 不是逐位元相同（NPU 的整數運算與混合／純 CPU epoch 的捨入不同），所以 E4 的呼叫序列比對改用
「板上的框在 PC 上重模擬」（計畫書 6.5 已預留）。全片段逐幀比對見 E4_replay.md。
