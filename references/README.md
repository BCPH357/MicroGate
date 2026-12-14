# 競品與參考論文

> 2026-12-14 從 `C:\Users\miat\Downloads` 篩選後搬進來。
> PDF 不進 git：repo 是公開的，IEEE／ACM 的 PDF 只限個人使用，不能轉散布（`.gitignore` 已排除 `references/**/*.pdf`）。這份清單本身會進 git。

## competitors/：直接競品（同樣在解「什麼時候可以不跑偵測器」）

| 論文 | 出處 | 做法 | 和我們的關係 |
|---|---|---|---|
| L. Q. Dat, “Certifiable Worst-Case Detection Latency for Energy-Efficient Frame-Skipping at the Edge” | IEEE IoT-J, vol. 13, no. 23, 2026；DOI 10.1109/JIOT.2026.3740931 | 跳幀系統的最壞偵測延遲保證：每 R 幀至少呼叫一次偵測器（Theorem 1）；ESP32-S3 整板功率量測 | 主要對手。我們的「最長不呼叫 ≤ 29」就是 R = 30，引用它的 Theorem 1。差別：它量「有沒有發現物體」，我們量「框準不準」；它把閘門成本併進閒置耗電，我們在 MCU 上逐一量閘門成本。整理在 `docs/N6_EXPERIMENT_PLAN.md` 第 1 節 |
| M. W. Khan et al., “VIGIL: A Gated Lightweight Object Detection Framework for Compute-Efficient IoT Surveillance at the Edge” | IEEE IoT-J, vol. 13, no. 23, 2026；DOI 10.1109/JIOT.2026.3741842 | 學習式二元閘門（< 25k 參數 CNN），看目前幀、80×80 幀差和舊框的「年齡」，決定要不要跑偵測器；不跑就沿用舊框並讓信心值衰減，有過期上限。YOLOv5n、VisDrone | 設計和我們最像（閘門＋過期上限＋沿用舊框）。差別：它的閘門是要訓練的 CNN，我們的 census 不用訓練、純量 C 每張臉每幀 10–35 µs。**已重現為對照方法（2026-12-14）**：`docs/acceptance/vigil_baseline.md`。資料夾裡有兩份，是兩次下載，內容相同（位元組略有差異） |
| Y. Kim, H. Kim, S. Ryu, “Statues: Energy-Efficient Video Object Detection on Edge Security Devices with Computational Skipping” | ISLPED ’24；DOI 10.1145/3665314.3670822 | 用最近幾幀的像素差打分數，分數低就跳過 DNN 後半段 | 我們的對照方法 `statues_T`（加上逾時）就是照它實作的 |
| Z. Cao et al., “Using Physical Dynamics: Accurate and Real-Time Object Detection for High-Resolution Video Streaming on Internet of Things Devices”（UPD） | IEEE IoT-J, vol. 11, no. 12, 2024；DOI 10.1109/JIOT.2024.3382395 | 大部分幀用輕量追蹤，偵測器只偶爾平行跑；用物體的物理運動資訊修正追蹤誤差 | 「追蹤取代偵測」這一派，對應我們的 `orb_ncc` 對照方法 |

## related/：參考論文（相關方向，寫 related work 或定位時用）

| 論文 | 出處 | 做法 | 可以怎麼用 |
|---|---|---|---|
| M. Rusci et al., “A Sub-mW IoT-Endnode for Always-On Visual Monitoring and Smart Triggering” | IEEE IoT-J, vol. 4, no. 5, 2017；DOI 10.1109/JIOT.2017.2731301 | 感測器端算「變化像素數」，夠多才喚醒處理器 | 「用便宜訊號決定要不要喚醒昂貴運算」的早期代表；硬體層級的觸發 |
| R. Xu, K. Nalaie, R. Zheng, “BlockHybrid: Accelerating Object Detection Pipelines With Hybrid Block-Wise Execution” | IEEE IoT-J, vol. 12, no. 13, 2025；DOI 10.1109/JIOT.2025.3554167 | 把畫面切塊，難的塊送伺服器偵測，簡單的塊在相機端用追蹤器處理 | 區塊層級的條件執行；邊緣＋伺服器架構，和我們的單機 MCU 不同 |
| M. N. Achmadiah et al., “Energy-Efficient Fast Object Detection on Edge Devices for IoT Systems” | IEEE IoT-J（接受版，arXiv 2602.09515） | 用幀差找出移動物體，再交給分類器 | 幀差觸發的做法；平台是 Alveo U50、Jetson Orin Nano、Hailo-8，不是 MCU |
| A. Asghari, D. Hosseinalizadeh, “Uncertainty-Gated Split Inference With Online Threshold Adaptation for Edge-IoT Under Dynamic Networks” | IEEE IoT-J, vol. 13, no. 21, 2026；DOI 10.1109/JIOT.2026.3725141 | 用預測熵加網路狀態當閘門，決定在本機算完還是卸載到伺服器 | IoT-J 近期的「閘門」類論文，可參考寫法；問題不同（卸載，不是跳幀） |
| F. A. de Araújo et al., “A PID-Driven Dynamic Frequency Scaling (PID-DFS) for Reducing Energy in Edge AI Inference on Embedded Systems” | IEEE ESL（接受版）；DOI 10.1109/LES.2026.3731051 | 用 PID 控制 CPU、GPU、記憶體頻率，降低推論能耗；Jetson Xavier AGX | 另一種省電路線（調頻率，不是少跑偵測器），可在 related work 對比；能量量測和報告方式可參考 |
| Y.-T. Chan, “Energy-Efficient Temporal Adaptive Threshold Method for High-Frame-Rate Maritime Foreground Detection Using Edge CPUs”（T-ATFD） | IEEE ESL（接受版）；DOI 10.1109/LES.2026.3690721 | 用時間上的自適應門檻做前景偵測，取代深度學習分割；Jetson Xavier NX | 「便宜的時間訊號取代 DNN」的思路，和幀差、census 同一類 |

## 留在 Downloads、沒有搬的

- **IoT-J／ESL 其他近期論文**：`PAES_...`、`Co-Optimizing_Request_Scheduling_and_KV_Caching_...`，主題是排程和 LLM，和跳幀無關。
- **人臉偵測經典**：`viola-cvpr-01.pdf`（Viola–Jones 2001）、`An_extended_set_of_Haar-like_features_...`、`MIAT碩士論文_2015曾柏耀_嵌入式人臉偵測系統設計與實作(Viola-Jones人臉偵測).pdf`。寫「嵌入式人臉偵測」背景時可能會用到。
- **STM32N6 硬體文件**：`stm32n657x0.pdf`（datasheet）、`st-neural-art-accelerator-introduction.pdf`、`an6000-how-to-build-the-discrete-power-supply-for-stm32n6-mcus-stmicroelectronics.pdf`。
- **`Census_A_Research_v3.pdf`（含 `(1)`）**：本研究自己的整理稿，不是外部論文。
- 其他（rPPG、ECG、作業系統與 GPU 排程、LLM、TCE 論文等）和本研究無關。
