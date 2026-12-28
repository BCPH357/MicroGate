# N6 census 比對單位成本修正、PC 成本的後續、命題 2 的篩選核對：結論（2026-12-28）

使用者 2026-12-28 看完 PC 成本對照（`docs/acceptance/pc_cost.md`）後的四個決定和兩個要求：

- PC 成本的數據用在論文的跨平台翻轉圖，放哪裡之後定。
- PC-GPU 主值用快狀態，慢狀態留在結果檔。
- 熱快取不報。
- N6 census 比對的既有小問題要修，重產 `E2_gates.csv` 和論文表格，回報主表有沒有數字變動。
- PC-GPU 欄不放 VIGIL（模型在 CPU 上跑，數字偏貴），PC-CPU 和 N6 欄照舊。
- 用 PC 成本的數據核對命題 2 的篩選。

## 做了什麼

1. **修 `scripts/n6/p9_report.py`：** census 比對的「上一幀臉數」改成在同一段片段內位移。
   - 原本把 3 段片段接在一起才位移。片段 1、2 的第 0 幀沒有模板（`ver_cyc = 0`），卻配上前一段片段最後一幀的臉數，每個資料集多算進 2 個 0，平均偏低。
   - 這和 `pccost.n6_items` 從逐幀原始紀錄重算的方法相同，修完兩者逐位相同；測試 `test_pccost_helpers` 改成要求相等。
2. **重產下游：**
   - `E2_gates.csv`／`.md`；
   - 閘門長迴圈分析（`gl_vw300_run2`，每次能量欄用 E2 時間）；
   - 兩個資料集的 E7；
   - 論文表格（`paper.py tables`）；
   - VIGIL 的 analyze、SAD 消融報告、`E5_E7_power.md`；
   - PC 成本彙整。
   - 重產前先把 `results/n6`、`results/esl_w16` 整個備份，重產後逐檔、CSV 逐格、md 逐行比對。
3. **PC 成本後續：** `PC_COST.md` 和主表操作點只放冷快取。PC-GPU 欄的 VIGIL 留空（「—」），包括單項成本表的五列和主表操作點的 VIGIL 列。慢狀態照舊留在偵測器那一列、主表操作點最後一欄和 `gate_ratio_main.csv`。
4. **命題 2 的篩選：** 新增 `pccost.prop2_screen`，輸出 `prop2_screen.csv`（每組明細）和 `prop2_screen_summary.csv`，`PC_COST.md` 加一節。

## 結果

### 1. E2 改了什麼

只有 8 列 census 比對變了，其他 E2 項目逐位相同。E0、E1、E3、E4 的輸出（含 `E3_budget_cdf.png`）逐位元組相同。

| | AMI | 300-VW |
|---|---|---|
| 樣本數 | 427 → 425 | 575 → 573 |
| 比對平均（K = 8 / 12 / 20 / 32，µs） | 9.92 / 14.57 / 24.10 / 34.37 → 9.97 / 14.64 / 24.22 / 34.53 | 10.00 / 14.56 / 24.02 / 34.87 → 10.04 / 14.61 / 24.10 / 34.99 |
| 變化 | +0.471% | +0.349% |

P95 最多變 0.016%，最大值不變。

### 2. 主表（表 II）

- **只有 census A 那一列變了：** 9 個目標的每幀時間都多 0.007–0.015%，例如 AMI F1 ≥ 0.95 從 1.008868 變成 1.008968 ms。其他方法、呼叫率、F1 都沒變。
- **顯示到小數 3 位後只有 3 格變了：** 300-VW 偵測器 F1 ≥ 0.90、≥ 0.95 和人工標註 −0.05 是同一組設定，每幀時間 1.105394 → 1.105516 ms，顯示從 **1.105 變成 1.106**。
- 同一列的閘門時間（0.137 ms）、「相對 fixed」（+51%、−24%）和結構上限都沒變。

### 3. 其他表和圖（顯示值有變的地方）

| 位置 | 變動 |
|---|---|
| 表 III census 比對列 | 時間如上（顯示 AMI 9.9 / 14.6 / 24.1 / 34.4 → 10.0 / 14.6 / 24.2 / 34.5 µs；300-VW 10.0 / 14.6 / 24.0 / 34.9 → 10.0 / 14.6 / 24.1 / 35.0 µs）；每次能量 AMI 0.40 / 0.58 / 0.96 / 1.37 → 0.40 / 0.59 / 0.97 / 1.38 µJ，300-VW 0.40 / 0.58 / 0.96 / 1.39 → 0.40 / 0.58 / 0.96 / 1.40 µJ |
| PT §3 census A vs 定期（表 IV） | 300-VW 各列 census A 1.105 → 1.106；census A ÷ fixed_skip 的時間比在 300-VW 偵測器 0.95 和人工標註 −0.05 從 0.75 變 0.76 [0.71, 0.81]，偵測器 0.98 的 CI 上界 0.70 → 0.71。census A ÷ fixed（定期）全部沒變 |
| PT §4 只開關差分 | AMI 0.90 的 CI 上界 1.483 → 1.482；AMI 0.95 的時間比 1.278 → 1.277；300-VW 的 census A 1.105 → 1.106、C+D* 1.589 → 1.590 |
| PT §5 空畫面比例 | C+D* 1.049 → 1.050 |
| PT §6 census A vs C+D* | census A 1.105 → 1.106；C+D* 1.589 → 1.590 |
| PT §9 能量表 | 顯示值沒變（census A 每幀能量的變化 < 0.001 mJ） |
| PT §11 內文數字 | κ：AMI census A 2,887 → 2,884，300-VW 1,795 → 1,794；E7 的預測誤差仍是 +4.0%（兩個資料集） |
| 圖 | Pareto、能量 Pareto、空畫面比例圖重新產生；census A 的點只移動 ≤ 0.015%，看不出差別 |
| VIGIL.md、ablation_sad.md | census A 1.105 → 1.106；SAD 的估計時間 AMI 0.90 0.815 → 0.816、AMI 0.98 2.052 → 2.053（SAD 時間不進論文） |
| 閘門長迴圈 | census 比對每次能量 +0.35–0.47%（功率差不變；`gl_vw300_run2_seg.csv` 逐位元組相同） |

**結論沒有任何改變：** 排名、達標、「F1 0.90 時 fixed 比較便宜」、census A 相對各方法的比例都一樣。

### 4. PC 成本（後續）

- 主要範圍和上一版相同，只有 N6 的 BoxCensus 每幀閘門 ÷ D 上界從 0.919% 變成 0.920%（顯示 0.92% 不變）。
- BoxCensus ÷ fixed、BoxCensus ÷（其他方法最低，含 fixed）在三個平台都和上一版相同：N6 0.49–0.76／0.49–0.76、PC-CPU 0.44–0.69／0.72–0.91、PC-GPU（快）0.46–0.71／0.61–0.77。

### 5. 命題 2 的篩選（F1 ≥ 0.95 的 7 組）

上限 ÷ D = fixed 在該目標的呼叫率 − 1/30。先確認兩個前提：
- 所有方法、所有組的呼叫率都 ≥ 1/30，最低是 ORB 的 0.0382。
- fixed 的閘門成本是 0，成本模型裡 fixed 的呼叫次數和主表的呼叫率逐位相同（差 2.8e−17）。

| 平台 | 被排除（每幀閘門 ÷ D > 上限） | 贏過 fixed（每幀總時間較低） | 被排除又贏過 fixed |
|---|---|---|---|
| N6 | 差分 6、Statues 6、VIGIL 6、ORB 7 | BoxCensus 7、kalman 3 | 0 |
| PC-GPU（快） | ORB 7 | BoxCensus 7、kalman 5、差分 4、Statues 1 | 0 |
| PC-CPU | ORB 3 | BoxCensus 7、差分 7、kalman 5、ORB 4、Statues 2 | 0 |
| PC-GPU（慢，參考） | ORB 6 | BoxCensus 7、差分 6、kalman 5、Statues 2、ORB 1 | 0 |

- **你算的部分全部一致：** N6 的排除數和贏家；PC-GPU 快狀態 ORB 排除 7、差分贏 4；PC-CPU ORB 排除 3、差分贏 7。
- **被排除又贏過 fixed 的組數在每個平台都是 0。**
- **你沒列到、但也贏過 fixed 的：**
  - **N6 kalman 的 3 組：** AMI 0.98、300-VW 偵測器 0.98、人工標註 −0.02。
  - **PC-GPU（快）：**
    - kalman 5 組：AMI 0.98、300-VW 偵測器 0.95／0.98、人工標註 −0.02／−0.05；
    - Statues 1 組：AMI 0.98，只低 0.4%（0.996 倍）；
    - 差分的 4 組：AMI 0.98、300-VW 偵測器 0.98、人工標註 −0.01／−0.02。
  - **PC-CPU：**
    - kalman 5 組，和 PC-GPU 同樣的 5 組；
    - ORB 4 組：沒被排除的那 4 組，AMI 0.98、300-VW 偵測器 0.98、人工標註 −0.01／−0.02；
    - Statues 2 組：AMI 0.98、人工標註 −0.01。
  - PC-CPU 的 VIGIL 7 組都沒被排除，但也都沒贏過 fixed。
- **PC-CPU ORB 被排除的 3 組：** AMI 0.95、300-VW 偵測器 0.95、人工標註 −0.05，都是 fixed 呼叫率最低（0.0625–0.0668）、上限最緊的那幾組。
- **N6 差分、Statues、VIGIL 沒被排除的那 1 組：** 人工標註 −0.01（fixed 呼叫率 1/6，上限 13.3%），但三者都沒贏過 fixed。

## 和計畫的差異

- 都是使用者這次要求的；沒有跑新的量測，PC 和板上的原始數據都沒重量。
- 過去的結論文件保留修正前的數字當紀錄，包括 `censusA_main.md`、`censusA_vs_cdstar_eval.md`、`P10_ami_energy.md`、`P10_gateloop_vw300.md`、`ablation_sad.md`、`vigil_baseline.md`。現行數字以這幾個檔為準：
  - `PAPER_TABLES.md`；
  - `N6_RESULTS.md`（已改 1.105 → 1.106 和表 III 那一列）；
  - `E5_E7_power.md`。

## 自己修掉的小問題

- 我自己的比對程式把字串欄的 NaN 當成「不同」，`paper_pareto.csv` 的 `target_kind` 和 `ablation_sad.csv` 的 `tau_extended` 因此被誤標。逐欄確認後實際沒變。
- AMI 的 E7 之前沒留 log，這次寫到 `results/esl_w16/logs/e57d_ami_run1_e7_quirkfix.log`。

## 當機重跑紀錄

沒有當機。重產全程約 5 分鐘：`results/esl_w16/logs/quirkfix_regen_20261228.log` 和各步驟的 `*_quirkfix*.log`。

## 需要使用者決定的事

沒有新的待決事項。跨平台翻轉圖放哪裡，照你說的之後再定。

## 檔案

- 程式：`scripts/n6/p9_report.py`（修正）、`gate_sim/esl/pccost.py`（冷快取、GPU 不放 VIGIL、`prop2_screen`）、`tests/test_esl.py`（`test_pccost_helpers`）。
- 重產的結果：
  - `results/n6/E2_gates.csv`／`.md`；
  - `results/n6/gateloop/gl_vw300_run2_*`；
  - `results/n6/E5_E7/*_e7*`；
  - `results/n6/E5_E7_power.md`；
  - `results/esl_w16/paper/`；
  - `results/esl_w16/vigil/VIGIL.md`、`free_downscale.csv`；
  - `results/esl_w16/ablation_sad/`；
  - `results/esl_w16/pc_cost/`（新增 `prop2_screen.csv`、`prop2_screen_summary.csv`）。
