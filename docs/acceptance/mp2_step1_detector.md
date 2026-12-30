# MP2 第 1 步：偵測器走 ONNX Runtime＋VSINPU（停損回報，2026-12-30）

使用者要求：
- 偵測器先走 ONNX Runtime＋VSINPU，直接用這次的逐張量 QDQ ONNX；先確認哪些運算子在 NPU、有沒有退回 CPU。
- D 分段計時要對齊 N6。
- D 遠大於 ST 內建 YOLOv8n 320 逐張量 .nb 的 19.45 ms，或大多退回 CPU，就停下回報，不量閘門。

**結果：原模型在 VSINPU 上建立 session 就當掉（segmentation fault），量不到 D。停在這裡，閘門沒量，預測也沒算。**

## 一、做了什麼

- 板子：STM32MP257F-DK、X-LINUX-AI v6.2.0、ONNX Runtime 1.19.2（有 VSINPU 執行介面）。
  - 另外在板上裝了原生編譯工具 gcc／g++ 13.4、binutils 2.42、libc6-dev、make，給之後的 C 計時程式用：新增 10 個套件、0 升級，紀錄在 `results/mp2/logs/mp2_toolchain_install_20261230.log`。
  - 原本打算在 WSL 交叉編譯，但 WSL 要 sudo 密碼才能裝交叉編譯器。
- 逐張量模型傳到 `/root/mp2/models/`，雜湊和 PC 的一致。
- 用 Python 的 ONNX Runtime 診斷（`results/mp2/logs/mp2_step1_vsinpu_diag_20261230.log`）。計時是 Python 呼叫 `session.run` 的時間，包含 float 輸入和 ONNX Runtime 的額外開銷，**不是對齊 N6 的 D**。

## 二、結果

### (1) 原模型：VSINPU 判斷完能上 NPU 的節點後當掉

- VSINPU 回報：931 個節點中 922 個能上 NPU，切成 2 段。
- 不支援的是 3 個 SPPF 的 MaxPool：`NonMaxPool with Dilation parameter is not supported`，這 3 個 MaxPool 帶著 `dilations=[1,1]`。另外 6 個是它們前後的量化節點。
- 接著在編譯階段 segmentation fault。圖最佳化層級設成 all、basic、none 都一樣。

### (2) 找原因：從輸入往後切子模型

| 子模型（從輸入切到） | VSINPU 結果 | Python 中位數 |
|---|---|---|
| SPPF 之前（`model.9/cv1`） | 可以跑，1 段 | 16.7 ms |
| SPPF 結束（`model.9`），原樣：MaxPool 退回 CPU，切成 2 段 | 可以跑 | 28.0 ms |
| 同上，MaxPool 拿掉 dilations：全部在 NPU | 可以跑 | 17.7 ms |
| 加上第一個 Resize（`model.10`） | **當掉** | — |
| 頸部三個輸出（`model.15/18/21`）、偵測頭各段 | 當掉 | — |

**原因：** 兩個 Resize 節點（最近鄰 2 倍上採樣）的 roi 輸入是空字串 `''`。這在 ONNX 是合法的「省略」寫法，但 VSINPU 一遇到就當掉。

### (3) 計算等價的改寫版（只做診斷，還沒拿來量正式的 D）

| 改寫版 | 改了什麼 | VSINPU 結果 | Python 中位數 |
|---|---|---|---|
| v_roi | Resize 的 roi 改成明確的空張量 | 可以跑，2 段（MaxPool 退回 CPU） | 40.1 ms |
| **v_roi_nodil** | 上一行 ＋ 3 個 MaxPool 拿掉等於預設值的 dilations | **可以跑，全部 931 個節點在 NPU** | **28.1 ms** |
| v_sizes_nodil | 上一行 ＋ Resize 改用 sizes | 可以跑，3 段（用 sizes 的 Resize 不支援） | 30.8 ms |

- **等價性：** 三個改寫版在 PC 的 ONNX Runtime CPU 上，和原模型的輸出逐位相同（34 張輸入：4 張隨機、30 張重播片段影格；`results/mp2/logs/mp2_step1_variants_equiv_20261230.log`）。程式在 `scripts/mp2/vsinpu_variants.py`，產生的檔案放在 `cache/mp2_pt/diag/`；`models/` 裡的部署模型沒動。
- **NPU 算得對不對**（v_roi_nodil 在板上，對 PC 的逐張量版；30 張重播片段影格，每段 5 張；`results/mp2/logs/mp2_step1_npu_accuracy_20261230.log`）：

  | 指標 | MP2 NPU vs PC | 參考：N6 E0（板上 vs PC） |
  |---|---|---|
  | 輸出 cos | 最小 0.99894、平均 0.99960 | 0.99958 |
  | 逐位相同的元素 | 50.5% | 48% |
  | 框數相同 | 30/30 | 30/30 |
  | 最小配對 IoU | 0.853 | 0.829 |
  | 座標最多差 | 3.47 px | 5.56 px |
  | 分數最多差 | 0.187 | 0.074 |

### (4) 參考：全部在 A35 CPU 上跑

- 綁核心 1、單執行緒，中位數 506 ms（ONNX Runtime 的 CPU 和 XNNPACK 執行介面都一樣），是 N6 D（21.9 ms）的 23 倍。
- 板子是預設的 schedutil，沒有調成效能模式。

## 三、和計畫的差異

- **編譯在板上做：** WSL 要 sudo 密碼才能裝交叉編譯器，所以改在板上裝原生 gcc，和板子系統的編譯器同一版 13.4。
- **D 沒量：** 原模型跑不起來。依指示停在這裡，閘門、預測、重播段都沒做。

## 四、當機重跑紀錄

- 板上的 segmentation fault 是 VSINPU 本身的問題，表格裡已經寫明，沒有當機重跑。PC 端沒有當機。

## 五、需要使用者決定的事

1. **要不要用「計算等價的改寫版」量 D？**
   - 建議用 v_roi_nodil，只改兩處格式：Resize 的 roi 從省略改成明確的空張量；MaxPool 拿掉等於預設值的 dilations。
   - 權重、量化參數、運算都不變，PC 上輸出逐位相同。改完全部節點都在 NPU。
   - 論文可以寫成「為了繞過 VSINPU 的解析問題，做了兩處不改變計算的格式調整」。
   - Python 量到的 28.1 ms 是 ST 內建 .nb（19.45 ms）的 1.4 倍，量級相同。正式的 D 要用 C 程式分段量。
2. **要不要換路徑？**
   - NBG（.nb）是 ST 主要文件的作法，ST 自己的 YOLOv8n 320 就是這樣跑。要下載支援 MP2 的 ST Edge AI，得用你的 myST 帳號，也可能比 ONNX Runtime 快。
   - TFLite＋VX delegate 要先轉成 TFLite。
3. **確認 1 之後，我就照原計畫繼續：**
   - C 程式分段量 D：設定輸入＋推論＋讀輸出＋同一份 C 後處理，不含 letterbox。
   - 量閘門。
   - 用 N6 版呼叫率算預測：排除、贏家、記帳表、D\*。
   - 算重播段的預測，並報逐張量序列的敏感度。
