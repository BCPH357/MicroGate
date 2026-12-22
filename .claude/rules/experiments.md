---
paths:
  - "gate_sim/**"
  - "scripts/esl/**"
  - "configs/**"
  - "tests/**"
---

# PC 端實驗管線（gate_sim/esl）

- **流程：**
  1. `cache.py`：逐幀偵測快取；
  2. `sweep.py`：每支影片 × 每個設定的計數；
  3. `analyze.py`：在訓練折挑參數、算留出折；
  4. `paper.py`：論文的表和圖，加上 N6 成本（`n6cost.py`）。
  - 主結果用 16 px 設定（`configs/esl_w16.yaml` → `results/esl_w16/`）。
- **挑參數規則**（`analyze.select`）：
  - 只看訓練折上 F1 ≥ 目標，而且結構上限 ≤ 29 的設定；
  - 從中選呼叫率最低的，同呼叫率選 F1 較高的，再相同選 cfg_id 較小的；
  - 兩折各自挑，留出折把兩折的計數加總。
- **新增方法的做法：**
  - 先產生每支影片的呼叫序列，再用 `Engine.eval_calls()` 算計數（框不動、不衰減）。
  - 要做兩個一致性檢查：每幀都跑（cfg 0）的計數和主掃描逐支影片相同；只剩強制呼叫的設定和 fixed 的對應設定相同。
  - 在 `n6cost.trace()` 加上這個方法的每幀成本，並併入 `paper.py`（主表、Pareto、空畫面比例圖）。
- **`sweep.config_table()` 的 cfg_id 不能改順序**，新方法一律接在最後。結果檔、呼叫序列都是用 cfg_id 對應的。
- **重跑分析或論文表格前：**
  - 先備份舊的輸出（放 scratchpad）；
  - 重跑後逐欄比對，確認原有的數字沒有變，只多了新的列；
  - 有變的話，要能解釋原因。
- **亮度：** 用 OpenCV RGB2GRAY 的 15 bit 定點公式 (9798R + 19235G + 3735B + 16384) >> 15，C 程式和 Python 逐位元相同。
- **PC 偵測快取的 NMS** 用 numpy 預設（不穩定）排序。同分的框，取捨可能和板上不同（最多約 2 px）。
- **學習式閘門（VIGIL）：**
  - 門檻在自己的訓練影片上挑會偏樂觀（留出 F1 低於目標），正文用驗證集挑的版本。
  - 訓練在 GPU 上跑，設 `torch.use_deterministic_algorithms(True)`。
  - 部署版本是 int8，PC 的決策也用 int8 分數。
- **N6 成本**一律由 `n6cost.unit_costs()` 讀板上實測檔（`results/n6/E2_gates.csv`、`E2_vigil.csv`、`E4_logs/`），不寫死數字。
  - 「硬體免費縮圖」情境用 `unit_costs(ds, free_downscale=True)`。
