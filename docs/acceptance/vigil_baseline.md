# VIGIL 對照方法：結論（2026-12-14）

> 計畫書 4.7.4、P13（v4.0 起的節號；v3.6 是 8.4）。完整表格：`results/esl_w16/vigil/VIGIL.md`；板上：`results/n6/E2_vigil.md`；
> 論文主表、Pareto、空畫面比例圖已併入 VIGIL-Adapted；VIGIL-Original 只在 Pareto 圖畫一個點（`results/esl_w16/paper/PAPER_TABLES.md`）。
> 所有數字都是留出折（θ 只在訓練折挑），每幀時間是 N6 板上成本模型；VIGIL 是 3 個 seed 的平均 ± 標準差。

## 結論

1. **VIGIL 在品質相同時，呼叫次數沒有比 census A 少，而且每一幀的成本高很多。**
   主表用的 VIGIL-Adapted（θ 在驗證集挑，最長不呼叫 ≤ 29）：

   | 資料集、目標 | census A：呼叫率 / F1 / 每幀 | VIGIL-Adapted：呼叫率 / F1 / 每幀 | fixed：呼叫率 / 每幀 |
   |---|---|---|---|
   | AMI，偵測器 F1 ≥ 0.95 | 4.28% / 0.953 / **1.01 ms** | 6.30 ± 0.59% / 0.946 / 3.58 ± 0.13 ms | 6.25% / 1.37 ms |
   | AMI，偵測器 F1 ≥ 0.98 | 6.27% / 0.982 / **1.52 ms** | 16.3 ± 4.1% / 0.983 / 5.77 ± 0.89 ms | 13.2% / 2.88 ms |
   | 300-VW，偵測器 F1 ≥ 0.95 | 4.42% / 0.960 / **1.11 ms** | 9.6 ± 3.6% / 0.957 / 4.31 ± 0.79 ms | 6.68% / 1.46 ms |
   | 300-VW，偵測器 F1 ≥ 0.98 | 6.41% / 0.982 / **1.59 ms** | 27.2 ± 7.7% / 0.983 / 8.16 ± 1.68 ms | 11.3% / 2.46 ms |
   | 300-VW，人工標註 −0.02 | 6.41% / 0.982 / **1.59 ms** | 26.0 ± 6.2% / 0.981 / 7.89 ± 1.37 ms | 11.3% / 2.46 ms |

   - 高品質目標下，VIGIL 的呼叫率甚至比固定間隔還高。可能的原因：
     - 它的輸入只有 80×80，16 px 的臉縮下去約 4 px，看不出框有沒有偏掉；
     - 我們的影片裡「沿用 1 幀就出錯」的樣本只有約 0.5%，原文的 VisDrone 空拍片高很多，所以閘門很難學到。
   - 目標 0.90 時，VIGIL 退化成「每 30 幀固定呼叫一次」（呼叫率和 fixed 一樣 3.33%），但每幀還要多付 2.2 ms 的閘門成本：2.92 ms 對 fixed 的 0.73 ms。
2. **VIGIL-Original（照原文最多連跳 3 幀）的呼叫率固定在約 25%，每幀 7.5 ms。** F1 0.994–0.997 遠高於目標，所以不是同品質下的比較；論文當作「原文設定點」報告，主要比較用 Adapted。
3. **板上：VIGIL 閘門每幀 2.21 ms，其中 CPU 縮圖就佔 1.61 ms。**
   - 拆開來是：320→80 縮圖 1,607 µs（實際讀 327 KB）、組 NPU 輸入 315 µs、快取同步 19 µs、NPU 卷積段 269 µs、線性層 1.7 µs。
   - 比較：census A 每張臉每幀比對 10–35 µs；16×16 差分 2.25 ms。
   - 編譯結果：4 個 epoch 全部在 NPU 上跑，權重 23 KB，activation 62.5 KB。
4. **跨資料集：VIGIL 掉得比不需訓練的方法多。**
   - VIGIL-Adapted 在一個資料集訓練、直接用到另一個，目標 0.95 時 F1 只剩 0.924（兩個方向、3 個 seed 都沒達標）；目標 0.98 時只剩 0.939–0.945。
   - census A：AMI → 300-VW 兩個目標都達標（0.973、0.992）；300-VW → AMI 沒達標（0.943、0.967）。這點要照實寫，census 也不是完全不受影響。
   - fixed 和 frame_diff 各有一個方向沒達標。
5. **「硬體免費縮圖」敏感度：VIGIL 仍是 census A 的 2–4 倍，但 frame_diff 會追上 census。** 這是對我們敘事最不利的結果；2026-12-14 決定不放正文（見「使用者的決定」）。

   | 資料集、目標 | census A | frame_diff＋逾時：原本 → 免費縮圖 | VIGIL-Adapted：原本 → 免費縮圖 |
   |---|---|---|---|
   | AMI 0.95 | 1.009 ms | 3.306 → **1.065** ms | 3.577 → 1.970 ms |
   | AMI 0.98 | 1.517 ms | 3.681 → **1.440** ms（比 census 少 5%） | 5.770 → 4.162 ms |
   | 300-VW 0.95 | 1.105 ms | 3.451 → 1.210 ms | 4.311 → 2.704 ms |
   | 300-VW 0.98 | 1.585 ms | 3.975 → 1.734 ms | 8.160 → 6.552 ms |
   | 300-VW 人工標註 −0.01 | 1.779 ms | 4.590 → 2.349 ms | 10.72 → 9.11 ms |

## 做了什麼

| 項目 | 結果 |
|---|---|
| 閘門重現 | 照原文架構：6 通道 80×80 輸入＋年齡、3 層 stride-2 卷積（16/32/64）、全域平均池化、線性層；24,306 個參數、每幀 5.07M 次乘加（原文 24.2K、5.1M） |
| 訓練 | 照原文超參數，GPU（RTX 5070 Ti）每個閘門約 1 分鐘。共 42 個閘門：Original 12、Adapted 18（含跨資料集用的 6 個「全部影片」）、驗證集版 12 |
| 標籤 | 沿用 k 幀舊框的逐幀 F1 損失 > 0.015。「要跑偵測器」的比例：k = 1 約 0.5%，k = 29 約 16–20% |
| 版本 | Original：原文設定（K = 10、A_max = 4、原文 θ 規則）；Adapted：A_max = 30，θ 有兩種挑法（下一列） |
| θ 的兩種挑法 | 在閘門自己的訓練影片上挑（同原文）→ 留出 F1 掉到 0.935–0.966，低於目標（學習式閘門在訓練過的影片上分數偏樂觀）；改成訓練折分兩半、一半訓練一半挑 θ → 留出 F1 幾乎貼齊目標（AMI 0.95 是 0.946）。**正文用後者** |
| int8 部署 | PC 決策用 int8 分數。int8 vs float：閘門有判斷的幀中，決策不同 0.70%（θ 在訓練影片上挑）／1.49%（θ 在驗證集挑） |
| 板上一致性 | AMI 重播片段 486 幀：80×80 縮圖和 PC 逐位元相同（486/486，也和 PC 快取相同）；NPU 輸出 int8 有 88–90% 完全相同、其餘差 1；在挑出的 θ 下，決策不同 0–0.28% |
| 檢查 | 每幀都跑的計數和主掃描逐支影片相同（154/154）；只剩 A_max 強制呼叫的設定，和 fixed N = 30／N = 4 逐列相同；C 程式（縮圖、組輸入）和 Python 逐位元相同；反組譯 0 道 SIMD 指令；54 個測試全過 |
| 論文表格 | 主表、Pareto、空畫面比例圖加入 VIGIL；原有的所有數字逐欄比對都沒變 |

## 和原文不同的地方（論文要寫）

1. **λ = 1（舊框不衰減）。** 所有方法共用同一種沿用舊框的方式，原文也要求對照組共用傳遞器。原文把刪框門檻綁在偵測門檻（0.05），我們的偵測門檻是 0.5，照搬會讓框幾幀內就被刪掉。原文的消融也顯示，有連跳上限時 λ 只影響 1.2 pp。
2. **標籤用我們的指標**（偵測器為參考的逐幀 F1，16 px、IoU 0.5），不是 mAP 對標註：AMI 沒有人工標註。
3. **閘門輸入取自偵測器的 letterbox 影像**（320×320 每 4×4 平均），板上可逐位元重現。
4. **閘門跑 int8**（板上實際的版本），PC 的決策也用 int8 分數。
5. **θ 用驗證集挑**（正文），另報原文的「在訓練樣本上校正」版本。

## 要注意的地方

1. **驗證集版只用一半訓練資料訓練閘門。** 審稿人可能說這樣削弱了 VIGIL，所以兩種挑法都報：用全部訓練資料的版本，呼叫率較低，但留出 F1 低於目標。兩種的每幀時間都是 census A 的 3 倍以上。
2. **300-VW 的 VIGIL 單位成本沿用 AMI 片段的實測。** 縮圖和 NPU 的工作量和影像內容無關，P95 和平均只差 0.01%；但嚴格說沒在 300-VW 片段上量。
3. **板上一致性只測了一個閘門**（`adapt_ami_f0_s42`，AMI 片段）；成本和閘門權重無關。
4. **跨資料集是單一來源 → 單一目標**，而且只有偵測器為參考的目標。
5. **沒有做 VIGIL 的板上重播（E4）和功率。** 功率已加進 P10 清單：VIGIL 閘門一次，NPU 部分另外標一個 GPIO 階段。

## 使用者的決定（2026-12-14）

1. **「硬體免費縮圖」敏感度不放正文。** 結果保留在 `results/esl_w16/vigil/free_downscale.csv` 與 `VIGIL.md` 第 3 節。
2. **主表（表 II）只放 VIGIL-Adapted（驗證集 θ）一列；VIGIL-Original 改成 Pareto 圖上的一個點**：它的呼叫率固定約 25%、F1 0.994–0.997，遠高於目標，不是同品質的比較。
   VIGIL-Adapted 的另一種 θ 挑法（在訓練影片上挑）只放在 `VIGIL.md`。

## 自己修掉的小問題

- 第一次算閘門分數時，每個行程開了 36 個 ONNX Runtime session，每個都有自己的記憶體池，單一行程用到 11 GB。我在記憶體耗盡前停掉，改成不保留記憶體池、批次減半，之後每個行程約 300 MB。
- 韌體的 Makefile 沒追蹤網路標頭檔，換閘門後輸出的量化刻度沒有更新，讓板上和 PC 看起來對不上（約差 1/3）；加上相依後重跑，差異只剩 1 個 int8 單位。
- CubeProgrammer 不接受 `.raw` 副檔名的權重檔，改成複製成 `.bin` 再燒。
- 增量計算分數時舊檔沒關，Windows 不能覆寫（PermissionError）；改用 with 區塊，並驗證舊分數逐位元保留。
- 分析時有 2 個行程當機（0xC0000409、0xC0000005，這台機器高負載時的老問題），都自動重跑過，紀錄在 `results/esl_w16/logs/vigil_analyze.log`。

## 產出檔

| 檔案 | 內容 |
|---|---|
| `gate_sim/esl/vigil.py` | 全流程：frames（閘門輸入快取）→ train → scores → sweep → analyze |
| `scripts/esl/run_vigil.sh` | 一鍵重跑（每步跳過已完成的部分） |
| `results/esl_w16/vigil/VIGIL.md` | 完整結果：主表（兩種 θ 挑法）、跨資料集、免費縮圖敏感度、量化與板上一致性 |
| `results/esl_w16/vigil/*.csv` | `vigil_heldout.csv`（每個 seed）、`vigil_summary.csv`（平均）、`vigil_crossdomain.csv`、`free_downscale.csv`、`quant_agreement.csv`、`board_agreement.csv`、`configs.csv` |
| `results/esl_w16/vigil/models/` | 42 個閘門：PyTorch 權重、ONNX（float、int8 QDQ）、線性層參數、訓練紀錄 |
| `results/esl_w16/vigil/examples/` | 訓練樣本（幀索引與標籤，不含影像） |
| `results/esl_w16/vigil/scores/`、`sweep/` | 每幀閘門分數、每個設定的計數與呼叫序列 |
| `cache/<det>/<ds>/<video>/rgb80.npy` | 閘門輸入快取（含人臉，不提交） |
| `n6/gates/vigil_gate.c`、`n6/fw_vigil/`、`n6/fw/mpool/*vigil*` | 板上 C 程式、量測韌體、網路記憶體配置（權重在 flash 0x77C00000） |
| `scripts/n6/vigil_bench.py` | 板上流程：gen → flash → build → run → report |
| `results/n6/E2_vigil.md`、`E2_vigil.csv`、`E2_vigil/` | 板上單位成本、板上 vs PC 比對、編譯報告、反組譯檢查 |
| `gate_sim/esl/n6cost.py` | 成本模型加 `vigil` 方法與 `unit_costs(ds, free_downscale=True)` |
| `gate_sim/esl/paper.py` | VIGIL-Adapted 自動併入主表、Pareto、空畫面比例圖；VIGIL-Original 只在 Pareto 圖畫一個點 |
| `tests/test_vigil.py` | 5 個測試：決策模擬 vs 原文 Algorithm 2、縮圖與輸入、C 和 Python 逐位元、成本模型 |

## 重跑

```
bash scripts/esl/run_vigil.sh                       # PC 全流程（閘門清單改變時加 VIGIL_RESWEEP=1）
python scripts/n6/vigil_bench.py all --model adapt_ami_f0_s42   # 板上（需要 flash 上有 AMI 片段）
python -m gate_sim.esl.paper -c configs/base.yaml -c configs/esl.yaml -c configs/esl_w16.yaml tables
```
