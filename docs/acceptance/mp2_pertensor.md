# MP2 最小版：逐張量 INT8 偵測器（PC 端）（2026-12-30）

使用者要求（MP2 最小版第 0 步卡在逐通道量化之後，選 **B2**）：
- 從浮點 ONNX 出發，沿用 N6 版的量化流程和校正資料，只把權重改成逐張量；校正資料只留本機。
- ONNX Runtime 跑逐張量版，在重播影片上和 N6 版逐幀比：偵測結果不同的幀比例、框的 IoU 分佈。
- 用逐張量版的框，在 PC 上重播主表各目標的閘門設定，逐影片報告呼叫序列和 N6 版不同的幀比例。
- 不重算品質目標和 P\*，不做預測。
- 只查文件，不下載、不上傳：X-LINUX-AI v6 以上的 TFLite VX delegate 或 ONNX Runtime VSINPU EP，能不能在板上直接跑逐張量模型？計時範圍能不能對齊 N6 的 D？

已有的結果檔、論文表格都沒有改。數字都來自 `results/mp2/`；表格由 `gate_sim/esl/mp2_pt.py report` 產生在 `results/mp2/PERTENSOR.md`。

## 一、做了什麼

| 步驟 | 程式 | 輸出 |
|---|---|---|
| 1. 逐張量量化 | `scripts/mp2/quant_pertensor.py`（在 `.venv_export` 跑，就是 2026-12-09 匯出 N6 版的同一個環境） | 模型 `models/yolov8n_face_320/yolov8n_face_320_qdq_int8_pertensor_stedgeai.onnx`（不進 git）；摘要 `results/mp2/quant_pertensor.json` |
| 2. 逐張量版跑全部影片 | `python -m gate_sim.esl.mp2_pt $C detect --workers 16` | `cache/mp2_pt/<ds>/<video>/dets.npz`、`check.json` |
| 3. 逐幀比偵測結果 | `... compare` | `results/mp2/pt_det_video.csv`、`pt_det_summary.csv`、`pt_iou_hist.csv` |
| 4. 閘門重播 | `... calls --workers 12`，再跑 `... report` | `results/mp2/pt_calls_video.csv`、`pt_calls_summary.csv`、`pt_calls_checks.csv`、`PERTENSOR.md` |

- **量化：** N6 版是 ultralytics `format="stedgeai"`、`quantize=8` 匯出。ONNX Runtime 的 `quantize_static` 把整張圖做成 QDQ；opset 17 時 ultralytics 固定用 `per_channel=True`；校正影格是 `cache/yolo_calib/calib` 的 360 張。這裡把同一個匯出跑兩次，只差 `per_channel`：
  - **True（重現）：** 拿來確認流程、校正資料、套件版本都沒變。
  - **False（MP2 版）：** 權重改成逐張量。
- **「N6 版」的框：** ESL 主實驗的偵測快取，也就是同一個逐通道 QDQ 模型在 PC 上用 ONNX Runtime 跑出來的框，主表的呼叫序列都是從它來的。E4 量過它和 N6 板上的框差多少，見二(2)最後一段。
- **影片：** AMI 40 支、300-VW 114 支，共 818,597 幀，和主實驗相同。

## 二、結果

### (1) 量化

| 檢查 | 結果 |
|---|---|
| 重現逐通道版和 N6 版的比較 | 節點相同、843 個節點的常數全部相同；檔案雜湊不同，只因為中繼資料的匯出日期不同（拿掉 `metadata_props` 後逐位相同） |
| 逐張量版的權重、偏置 | 129 個反量化節點中，逐通道的從 120 個變成 0 個 |
| 激活值的量化參數（241 個） | 全部和 N6 版相同 |
| 權重量化參數以外改變的常數 | 0 個 |
| 還原後的權重 vs N6 版 | 相對 RMSE 中位數 0.0217、P90 0.0457、最大 0.0772（`model.22.cv2.0.1`，偵測頭）；INT8 權重為 0 的比例從 2.2% 升到 6.1% |

### (2) 偵測結果逐幀比（N6 版當參考）

| 資料集 | 幀 | 逐位相同 | 框數不同 | 偵測結果不同（評估規則） | 評估規則 F1 | 配對 IoU 中位數 | P1／P5／P10 | IoU < 0.5 |
|---|---|---|---|---|---|---|---|---|
| AMI | 600,000 | 20.3% | 0.45% | **0.43%** | 0.9975 | 0.939 | 0.811／0.863／0.883 | 0.004% |
| 300-VW | 218,597 | 12.5% | 1.13% | **0.61%** | 0.9970 | 0.943 | 0.790／0.847／0.873 | 0% |

- **評估規則：** 主實驗以偵測器為參考的規則，這裡把 N6 版當參考答案；最小框寬 16 px、IoU 0.5、匈牙利匹配；FP + FN > 0 的幀算「不同」。
  - 不限框大小時，「框數不同或有框配不到 IoU ≥ 0.5」的幀是 0.46%（AMI）、1.14%（300-VW），差異多半出在小於 16 px 的框。
- **IoU 分佈：** 用的是匈牙利法配對、IoU > 0 的配對。框的位置普遍有小位移（中位數約 0.94），但幾乎沒有配不上的框。直方圖在 `pt_iou_hist.csv`。
- **差異集中在少數影片，多是多臉或背景有小臉的影片：**
  - AMI：評估規則下差異超過 1% 的影片 4/40，最多 5.2%（ES2002a.Closeup2）；中位數 0.13%。
  - 300-VW：超過 1% 的影片 7/114，最多 17.3%（001）；中位數 0%。
- **和 N6 板上的差異比（E4 重播片段的同一批幀）：** 逐張量版比「板上 vs PC」的差異大，但量級相近。

  | 比較 | AMI（486 幀） | 300-VW（585 幀） |
  |---|---|---|
  | N6 板上 vs PC 快取（E4，`docs/acceptance/P6_P9.md`） | 框數相同 485/486、最小配對 IoU 0.798、座標最多差 5.56 px | 583/585、0.761、4.86 px |
  | 逐張量版 vs PC 快取（這次） | 481/486、0.759、7.64 px | 578/585、0.643、6.25 px |

### (3) 閘門呼叫序列（主表各目標的設定）

每支影片用它在留出折時的設定（`cfg_f{fold}`），和 `results/esl_w16/paper/calls/` 存的 N6 版序列逐幀比。

| 方法 | 呼叫序列不同的幀（9 個目標的範圍） | 呼叫率相對變化（範圍） |
|---|---|---|
| frame_diff_T、Statues_T | 0（每個目標） | 0 |
| VIGIL、every_frame | 不重播：VIGIL 的呼叫只由閘門分數決定（`vigil.sim_calls` 只吃分數 z），不讀偵測框，換偵測器不會改變 | 0 |
| fixed（主表挑到的設定） | 0–5.07% | −0.05% ～ +0.07% |
| census A（BoxCensus） | 5.90–9.48% | −0.09% ～ +0.69% |
| orb_ncc | 3.35–5.30% | −0.44% ～ −0.41% |
| kalman | 6.12–27.0% | −0.17% ～ +1.50% |

- **為什麼「不同的幀」多，呼叫率卻幾乎不變：** 只要有一次呼叫提早或延後，後面的呼叫時間就全部錯開；不同的幀數算的是兩邊呼叫位置的差集，錯開一次就會一直累加下去。呼叫次數本身幾乎不變。
  - 例如 fixed 在 AMI 0.98 是 5.07% 的幀不同，呼叫率卻是 0.13147 → 0.13146。原因是 fixed_skip_E 在「有臉／沒臉」切換時，間隔在 N 和 Ne 之間跳，讓後面整段錯開；差異集中在 27 支影片，最多一支 24.8%。
- **census A 各目標的呼叫率（N6 版 → 逐張量版）：**
  - AMI：0.0391 → 0.0391（0.90）、0.0428 → 0.0429（0.95）、0.0627 → 0.0628（0.98）。
  - 300-VW 偵測器參考：0.0442 → 0.0444（0.90、0.95）、0.0641 → 0.0645（0.98）。
  - 300-VW 人工標註參考：0.0720 → 0.0721（−0.01）、0.0641 → 0.0645（−0.02）、0.0442 → 0.0444（−0.05）。
  - 逐影片的呼叫次數變化：AMI −3.1% ～ +3.0%，300-VW −10.7% ～ +13.7%。300-VW 的影片短，呼叫次數少，一兩次呼叫就是好幾個百分點。
- **重播流程核對：** 7 支抽查影片改用 N6 版的框重跑，和 paper calls 逐位相同（不同的格數 0）。

### (4) 文件查核（只看文件；ST wiki 從這台電腦連不上，下面整理自搜尋結果裡 ST wiki、GitHub、社群的內容）

| 問題 | 文件寫的 | 還要上板確認的 |
|---|---|---|
| TFLite＋VX delegate 能不能直接跑逐張量模型 | 從 X-LINUX-AI v6.0.0 起有 `tflite-vx-delegate`，可以讓 TFLite 執行環境直接在 STM32MP2 的 GPU／NPU 上跑 `.tflite`，不用先轉成 .nb。ST 建議 8 位元逐張量，說這樣大部分層會跑在 NPU；逐通道不支援 NPU | 我們的模型是 ONNX，走這條路要先轉成 TFLite（多一道轉換，量化格式可能跟著變）。第一次推論會不會編譯圖（暖機），文件沒寫 |
| ONNX Runtime＋VSINPU EP 能不能直接跑 | 從 X-LINUX-AI v6.0.0 起有 VSINPU 執行介面（ONNX Runtime 1.19.2，已併入上游），session 指定它就會走 NPU | 文件沒寫支不支援 QDQ 格式。ST 的一份 benchmark 紀錄裡，逐張量 INT8 的 mobilenet_v2 ONNX 出現「VSINPU 不支援，改用 CPU」。我們的模型要實際試，確認有沒有退回 CPU |
| NBG（.nb）路徑 | ST 主要文件的作法：量化好的 TFLite／ONNX 用 ST Edge AI 轉成 .nb | 這台電腦的 ST Edge AI 4.1 沒有 stm32mp25 目標；要另外下載支援 MP2、和板上 NPU 驅動相容的版本 |
| 計時能不能對齊 N6 的 D | 工具報的是「推論時間」：nbg_benchmark 報每圈平均；x-linux-ai-benchmark 報推論時間和 CPU／GPU／NPU 使用率。有沒有包含輸入、輸出的搬移，文件沒寫 | 光看工具做不到對齊。N6 的 D = 輸入準備（快取同步）＋ NPU 推論 ＋ 後處理（反量化、解碼、NMS），不含 letterbox（E1）。要在自己的量測程式裡分段計時：設定輸入 ＋ 推論 ＋ 讀輸出 ＋ 同一份 C 後處理，也不含 letterbox。STAI MPU、ONNX Runtime、TFLite 的 API 都能這樣分段 |

來源：
- [How to deploy your NN model on STM32MPU](https://wiki.st.com/stm32mpu/wiki/How_to_deploy_your_NN_model_on_STM32MPU)
- [How to use hardware acceleration with TensorFlow Lite and ONNX Runtime frameworks](https://wiki.st.com/stm32mpu/wiki/How_to_use_hardware_acceleration_with_TensorFlow_Lite_and_ONNX_Runtime_frameworks)
- [How to benchmark your NN model on STM32MPU](https://wiki.st.com/stm32mpu/wiki/How_to_benchmark_your_NN_model_on_STM32MPU)
- [How to measure the performance of NBG-based models](https://wiki.st.com/stm32mpu/wiki/How_to_measure_the_performance_of_NBG-based_models)
- [How to measure the performance of your models using ONNX Runtime](https://wiki.st.com/stm32mpu/wiki/How_to_measure_the_performance_of_your_models_using_ONNX_Runtime)
- [X-LINUX-AI 產品頁](https://www.st.com/en/embedded-software/x-linux-ai.html)
- [meta-st-x-linux-ai（GitHub）](https://github.com/STMicroelectronics/meta-st-x-linux-ai)

### (5) 板子（使用者在這一輪中途另外要求的）

- **現況（只讀）：**
  - STM32MP257F-DK；OpenSTLinux（Yocto scarthgap，映像標記 v26.06.10），套件來源是 ecosystem 6.2.1；核心 6.6.129；NPU 驅動 galcore 6.4.21。
  - 2 核 A35，可選 1.2／1.5 GHz，排程器原本是 schedutil。
  - 板上沒有 gcc；時鐘停在 2025-06。
- **安裝 X-LINUX-AI v6.2.0（使用者要求「趁現在先裝」）：**
  - **連網：** 板子只透過 USB 網路連到電腦。我用 SSH 在板子上開 SOCKS 代理，下載經由電腦的網路出去；電腦和板子的網路設定都沒改，裝完代理已關掉。
  - **找套件庫：** X-LINUX-AI 不在板子原本的 6.2.1 套件庫，而在 ST 的 6.2 套件庫。先裝 `apt-openstlinux-x-linux-ai-npu`（加入 `extra.packages.openstlinux.st.com/AINPU/6.2` 這個來源）和 `x-linux-ai-tool`，再裝 `packagegroup-x-linux-ai-npu`、`-onnxruntime-npu`、`-tflite-npu`。
  - **安裝結果：** 先模擬過，正式安裝新增 161 個套件、**0 個升級**；核心和 NPU 驅動沒動。apt 用了跳過日期檢查的選項，因為板子時鐘不對。紀錄在 `results/mp2/logs/mp2_xlinuxai_install_20261230.log`。
  - **授權：** 這個套件庫每次安裝都會印出 ST 的 X-LINUX-AI 附加授權條款網址。
- **冒煙測試（使用者說「現在要測試一下也可以」）：**
  - nbg_benchmark 跑內建的 BlazeFace 128 .nb：1.59 ms，NPU 頻率 800 MHz。
  - ONNX Runtime 用 VSINPU 載入內建的量化 MobileNet ONNX 成功，中位數 2.85 ms。
  - ST 內建的 YOLOv8n 320 逐張量 .nb（偵測行人，不是我們的模型）：19.45 ms，只是 NPU 推論時間。只當量級參考，不進結果。
- **我們的模型還沒上板。**

## 三、和計畫的差異

1. **多了一個參考比較：** 在 E4 重播片段的同一批幀上，把逐張量版的差異和「N6 板上 vs PC」的差異並列。使用者沒要求，但這樣才看得出差異算大還是小。
2. **「偵測結果不同」報了兩種定義：** 不限框大小，和主實驗的評估規則（16 px）。後者是主值。
3. **閘門重播的範圍：** 主表 6 個方法（fixed、frame_diff_T、Statues_T、kalman、orb_ncc、census A）都在逐張量的框上重播。VIGIL 和 every_frame 的呼叫不讀偵測框，依程式結構直接判定不變，沒有重播。
4. **板子的部分：** 安裝 X-LINUX-AI 和冒煙測試是使用者在這一輪中途另外要求的。原本這一輪是「板子先不碰」。

## 四、自己處理掉的小事

- 試跑時那支短影片（300-VW 520）也做了 N6 版重現核對，所以抽查影片是 7 支（原本預定每個資料集 3 支）。
- 解碼時 OpenCV 對部分 AMI 影片印出 mpeg4 警告（例如 "Error at MB"、"marker does not match f_code"）。每一幀的 letterbox 亮度都和主快取 y320 逐位相同（818,597 幀，0 幀不同），所以解碼結果和主實驗一樣。

## 五、當機重跑紀錄

- 偵測（16 個行程，3,451 s）、閘門重播（12 個行程，883 s）都沒有當機重跑（log 裡沒有 `!!`）。

## 六、需要使用者決定的事

1. **逐張量版算不算「和 N6 的框差很多」：**
   - 評估規則下 0.43%／0.61% 的幀不同，F1 0.997。
   - 在 E4 片段上，框數不同的幀是板上差異的 5 倍（AMI 5/486 對 1/486）和 3.5 倍（300-VW 7/585 對 2/585）。
   - 閘門的呼叫率最多變 +0.69%（census A）、+1.50%（kalman）。
   - 我認為可以接受，判斷由你來做。
2. **第 2 步的預測要用哪一組呼叫序列：**
   - 照原本說的，用 N6 版、和平台無關的序列。
   - 或改用逐張量版的序列。
   - 兩組的呼叫率差不到 1.5%，對預測的每幀時間影響很小。建議照原計畫用 N6 版，逐張量版當敏感度。
3. **偵測器在板上走哪條路：**
   - (a) ONNX Runtime＋VSINPU：直接吃這次的 QDQ ONNX，不用多轉換，但要確認有沒有退回 CPU。
   - (b) TFLite＋VX delegate：要先轉成 TFLite。
   - (c) NBG（.nb）：要下載支援 MP2 的 ST Edge AI，得用你的 myST 帳號。
   - 建議先試 (a)，看實際跑在哪裡，再決定要不要做 (c)。
4. **要不要進下一步：** 上板量單價、算預測。這一輪照指示停在這裡。
