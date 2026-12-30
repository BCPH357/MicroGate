# 研究資料索引

> 用途：寫論文時查「做過哪些實驗、結論是什麼、資料在哪裡、哪些還沒做」。
> 最後更新：2026-12-30（MP2 第 2 步：端到端重播（6 段 × 7 個方法；3 段合併的贏家和排名和預測相同；模型偏低，主因是 NPU 閒置後推論變慢）；之前同日：MP2 第 1 步：上板量單價、算預測（BoxCensus 在 F1 ≥ 0.95 的 7 個目標預測 7/7 最快）；之前同日：MP2 最小版 PC 端：逐張量 INT8 偵測器 vs N6 版、閘門呼叫序列；板子裝好 X-LINUX-AI v6.2.0；之前同日：V1：論文用的 H、記帳表、R 的影響、D\*；之前同日：V4c 新版推論 6 的窗口核對；都只用現有結果）；之前：2026-12-28（V4b 補充分析〔信賴區間、隔幀 C(b)；事前存檔 `prereg_V4b.md`〕與 V3／V4 結論大更新〔主張對照表〕；之前同日：V3 每看一次的誤報率、V4 隔幀看〔PC，事前存檔 `docs/prereg/`〕、修正 E2 census 比對單位成本的彙整並重產論文表格、PC 成本後續與命題 2 的篩選核對、PC 上的閘門成本 ÷ 一次偵測、框壽命模型）。
> 路徑都相對於專案根目錄 `C:\n6_face`。之後每做完一個階段，請在第 1、2、7 節補上。

**狀態標記：**
- **【主】** 論文正文要用的現行版本：YOLOv8n-Face 320、最小評估框寬 16 px、R = 30（最長不呼叫 ≤ 29）、主方法 census A、資料集 AMI＋300-VW。
- **【補】** 可放補充資料：34 px 版本、不加限制的版本、ChokePoint、census B／v2／O+D*、參數敏感度。
- **【舊】** 早期或已被取代的結果：BlazeFace 128 時期、單門檻掃描、P1 前的備份。可以拿來寫研究歷程，不要當主結果引用。
- **【缺】** 還沒做。

---

## 0. 寫論文時先看這張表

| 論文段落 | 先看的檔案 | 狀態 |
|---|---|---|
| 研究動機、最初的問題設定 | `pc_feasibility_experiment.md`（原始規格）、`results/REPORT.md` 結論摘要 | 舊（動機可用） |
| 競爭論文、定位 | Dat, IEEE IoT-J 2026；VIGIL（IoT-J 2026，學習式閘門，設計最像）；其他競品與參考論文的 PDF 和一句話定位都在 `references/README.md`（`competitors/`、`related/`）；我們的對照整理在 `docs/N6_EXPERIMENT_PLAN.md` 第 3 節、`docs/censusA_vs_cdstar_eval.md` | 主 |
| 方法：census A 的定義 | `gate_sim/esl/engine.py` 開頭說明（PC 版）；`n6/gates/census.c`、`n6/gates/policy.c`（板上 C 版）；參數格點在 `configs/esl.yaml` 的 `methods` | 主 |
| 為什麼主方法是 census A 而不是 C+D* | `docs/censusA_vs_cdstar_eval.md` | 主 |
| 偵測器選擇與部署 | `results/stedgeai/README.md`（換 YOLOv8n-Face 的理由與編譯數據）；`results/n6/E0_validate.md`（板上正確性）；`n6/fw/README.md`、`n6/fw/mpool/`（部署設定） | 主 |
| 資料集介紹與特徵 | `docs/dataset_candidates.md`（候選與授權）；`results/DATASET_COMPARISON.md`（逐資料集特徵）；`results/esl_w16/ESL_RESULTS.md` 的「設定」與「步驟 0」 | 主 |
| 評估協定（分折、挑參數、R = 30、16 px 門檻） | `results/esl_w16/ESL_RESULTS.md`「設定」；`gate_sim/esl/analyze.py` 開頭說明；`docs/acceptance/P1_P5.md` 的 P1；16 px 的依據：`results/esl/0c_recall_vs_size.md` | 主 |
| 主結果表（呼叫率、F1、N6 每幀時間） | `results/esl_w16/paper/PAPER_TABLES.md` 第 1 節、`paper_main.csv` | 主 |
| Pareto 圖 | `results/esl_w16/paper/paper_pareto_ami_det.png`、`paper_pareto_vw300_det.png`、`paper_pareto_vw300_gt.png` | 主 |
| 消融：census A vs 定期呼叫 | `PAPER_TABLES.md` 第 3 節、`paper_ablation_periodic.csv` | 主 |
| 消融：同樣取樣點、census 換成 SAD（只報呼叫率；F1 0.90 不列，內文一句） | `PAPER_TABLES.md` 第 3 節（SAD 列＋表下的內文用句子）、`paper_ablation_sad.csv` | 主（2026-12-23 定） |
| 消融：只開關差分（C+D*） | `PAPER_TABLES.md` 第 4 節、`paper_ablation_diff_toggle.csv` | 主 |
| 最壞情況延遲保證（Theorem 1）、事件層級指標 | `results/esl_w16/event_level.md`、`results/esl_w16/events/` | 主 |
| 板上實測：偵測器、閘門、端到端、時間預算 | `docs/acceptance/P6_P9.md`；`results/n6/E0_validate.md`、`E1_detector_stages.md`、`E2_gates.md`、`E4_replay.md`、`E3_budget_cdf.png` | 主 |
| 成本模型與驗證 | `gate_sim/esl/n6cost.py`；`PAPER_TABLES.md` 第 7 節、`paper_e4_model_check.csv`；單位成本 `paper/unit_costs.json` | 主 |
| 部署情境：空畫面比例的影響 | `results/esl_w16/paper/paper_empty_curve_ami.png`、`PAPER_TABLES.md` 第 5 節 | 主 |
| 記憶體讀取量、常駐記憶體 | `results/n6/E2_gates.md`（實測讀取量）、`results/n6/E2/resident.json`、`results/esl_w16/step5_read_volume.csv`（公式） | 主 |
| 限制與討論 | `docs/acceptance/censusA_main.md` 第 7 節；`docs/acceptance/P6_P9.md`「注意事項」；ChokePoint 小臉的結果（補） | 主／補 |
| 學習式閘門對照（VIGIL）、跨資料集、「硬體免費縮圖」敏感度 | `docs/acceptance/vigil_baseline.md`（結論）；`results/esl_w16/vigil/VIGIL.md`（完整表）；板上 `results/n6/E2_vigil.md` | 主（敏感度不放正文） |
| 功率、能量（每次偵測能量、底線、能量表兩欄、能量 Pareto、表 III 每次能量、E7 能量模型驗證） | 總報告 `results/n6/E5_E7_power.md`；論文表 `results/esl_w16/paper/PAPER_TABLES.md` 第 8–11 節與單位成本表（`paper_energy.csv`、`paper_energy_pareto.csv`、`energy_constants.json`）；結論 `docs/acceptance/P10_ami_energy.md`（AMI 與能量表）、`P10_gateloop_vw300.md`（閘門與 300-VW E7）、`P10_vigil_gateloop.md`（VIGIL 141.5 µJ）；量測系統與校正 `P10_prereq.md`、`P10_bench.md`。電池壽命不做（2026-12-27 定） | 主（2026-12-27 完成） |
| 能量 Pareto 圖（(a) 整板、(b) 扣掉底線） | `results/esl_w16/paper/paper_energy_pareto_ami_det.png`、`paper_energy_pareto_vw300_det.png`、`paper_energy_pareto_vw300_gt.png` | 主（放哪種能量軸等使用者決定） |
| 全部板上結果的總表（P12） | `results/n6/N6_RESULTS.md`（每個數字附來源）；結論 `docs/acceptance/P12.md` | 主（2026-12-27） |

---

## 1. 研究時間線（每個階段做了什麼、結論、在哪裡）

| # | 日期 | 階段 | 一句話結論 | 主要文件 | 狀態 |
|---|---|---|---|---|---|
| 1 | 2026-12 初 | PC 可行性：MCD-rPPG（BlazeFace 128） | 機制成立而且便宜；但在受試者幾乎不動的影片上，比調好的固定間隔省得不多 | `results/REPORT.md`、`report_tables.md`、`SANITY.md`、`VERIFY_DETERMINISM.md` | 舊 |
| 2 | 2026-12-04 | 資料集迭代：300-VW → AMI → ChokePoint（BlazeFace） | 當時以為 ChokePoint 最能呈現優勢（census B 是固定間隔的 ×0.46–0.74），之後被第 3 點更正 | `results/DATASET_ITERATION_SUMMARY.md`、`DATASET_COMPARISON.md`、`results/<ds>/REPORT.md`、`results/<ds>/ANALYSIS.md` | 舊 |
| 3 | 2026-12-07 | 有臉／沒臉片段拆分與元件剔除 | ChokePoint 的優勢來自「沒臉時的全畫面差分」，不是 census；census 自己的貢獻在 AMI（省 10–18%）和 300-VW（census A）。之後比較一律附 D* 基準 | `results/SEGMENT_SPLIT.md`、`SEGMENT_SPLIT_TABLES.md`、`segment_split.png` | 舊（研究歷程用） |
| 4 | 2026-12-09 | 偵測器改用 YOLOv8n-Face 320（ST Edge AI 編譯估算） | 編譯器估算推論 27.4 ms（BlazeFace 3.2 ms），權重 2,959 KiB 放外部 flash | `results/stedgeai/README.md`、`yolo_face_sanity.md`、`results/stedgeai/reports/` | 主（偵測器選擇的依據） |
| 5 | 2026-12-09–10 | ESL 投稿實驗：YOLO、留出折、10 種方法、34 px 與 16 px 兩種門檻 | 16 px 定為主門檻（300-VW 召回 ≥ 0.9 的最小框寬）；34 px 當補充 | `results/esl_w16/ESL_RESULTS.md`（主）、`results/esl/ESL_RESULTS.md`（34 px，補） | 主／補 |
| 6 | 2026-12-11 | 改投 IoT-J；實驗計畫 P1–P12 | 定案：16 px、只用 AMI＋300-VW、R = 30、閘門用純量 C、功率用 INA226＋ESP32-S3 | `docs/N6_EXPERIMENT_PLAN.md` | 主 |
| 7 | 2026-12-11 | P1–P5（PC）：結構性上限、事件層級、orb_ncc 運算量、閘門 C 程式、重播片段 | 結構上限全量檢查 0 違反；Theorem 1 成立；C 程式和 Python 逐位元相同 | `docs/acceptance/P1_P5.md`（P1 單獨：`docs/acceptance/P1.md`） | 主 |
| 8 | 2026-12-11 | P6–P9（板上）：E0 正確性、E1 偵測器分段、E2 閘門單項、E4 重播、E3 時間預算 | NPU 推論 21.7 ms；census 每張臉 10–35 µs；16×16 差分 2.25 ms；orb_ncc 追蹤幀 26–27 ms | `docs/acceptance/P6_P9.md`、`results/n6/` | 主 |
| 9 | 2026-12-12 | census A vs C+D* 評估 | 同樣的呼叫序列下 C+D* 只會多做事；AMI 每幀貴 21–29%，只換到典型的進場延遲 → 主方法改為 census A | `docs/censusA_vs_cdstar_eval.md` | 主 |
| 10 | 2026-12-12 | census A 主方法的正文補充（計畫書 S1–S6） | 目標 ≥ 0.95 時 census A 每幀時間最低（相對 fixed 少 24–51%）；目標 0.90 時 fixed 較便宜 | `docs/acceptance/censusA_main.md`、`results/esl_w16/paper/` | 主 |
| 11 | 2026-12-14 | VIGIL 對照方法（計畫書 4.7.4、P13）：重現學習式閘門（兩個版本、3 個 seed）、跨資料集、硬體免費縮圖敏感度、板上單次成本 | 同品質下 VIGIL 呼叫率不比 census A 低（高目標時比 fixed 還高），每幀 3.6–10.7 ms（census A 1.0–1.8 ms）；板上閘門每幀 2.2 ms；跨資料集掉得比 census 多。免費縮圖情境下 frame_diff 追上 census（AMI 0.98 少 5%） | `docs/acceptance/vigil_baseline.md`、`results/esl_w16/vigil/`、`results/n6/E2_vigil.md` | 主 |
| 12 | 2026-12-21 | P10 功率前置（計畫書 4.6.0）：論文主張與能量報法定案；GPIO 階段標記、DMA 搬影格、TIM2 每幀喚醒；決策一致性；UM3300 供電路徑；ESP32-S3 讀取程式；PC 功率分析程式 | 新路徑重跑 E4 36 組，呼叫序列 0 幀不同、框逐位元相同；DMA 搬一幀 1.06／0.76 ms（CPU 複製 2.00／1.40 ms）；時間槽延遲 ≤ 0.5 µs。還沒量功率 | `docs/acceptance/P10_prereq.md`、`results/n6/P10_prereq/` | 主（量測前置） |
| 13 | 2026-12-22 | P10 量測系統上板與從 flash 開機（計畫書 4.6.0–4.6.1）：ESP32＋INA226 實機錄製；B2 量程；標記線電壓；和電表對照；5 V 軌；FSBL＋量測排程（A5） | 從 flash 開機成功（FSBL 0.64 s，檢查用排程 4 段完整）；0.1 Ω 可用（校正後 1 秒平均最大 573 mA）；INA226 只讀到分流電阻電壓的 91.4% → 校正係數 k = 1.094（使用者決定）；5 V 軌 5.01 V；接著 ST-LINK 時 VIN 電流少 22–25 mA，正式數據不接 ST-LINK。還沒量 E5–E7 | `docs/acceptance/P10_bench.md`、`results/n6/P10_bench/` | 主（量測系統） |
| 14 | 2026-12-22 晚上 | 周邊狀態（LCD、背光關，韌體 `periph_off()`）檢查；E5–E7 正式量測的韌體與排程（E4 功率量測旗標、底線模式、排程 128 段）＋功能測試；**300-VW 的 E5–E7 正式量測開始**（20:31 起，約 3 小時） | periph_off 前後閒置電流相同（背光原本就暗）；有一次開電後 7 分鐘電流爬升 1.3%（觀察，未驗證原因）；功能測試 29 段全部成功、呼叫次數和 A4 板上紀錄全部相同、30 個分段標記都解得出來。300-VW 正式量測 23:41 錄完：暖機時斷電重開一次（電源線接觸），排程從頭重跑，量測段 81 段＋底線 4 段全部完整；底線 2 小時 45 分上升 0.68% | `docs/acceptance/P10_bench.md`（「之後補的」一節）、`results/n6/P10_bench/`、`results/n6/E5_E7/` | 主（300-VW 錄完，待分析） |
| 15 | 2026-12-22 深夜 | SAD 消融（PC，使用者要求）：同樣的取樣點、K、N、Ne、band，census 比對換成 5×5 區塊 SAD，r 和 τ 在訓練折上掃 | F1 ≥ 0.95／0.98 和三個人工標註目標：SAD 要多呼叫 20–47%（呼叫率 1.20–1.47 倍），留出 F1 差 ±0.005 內 → 比較方式本身有影響；F1 0.90 時 SAD 挑到 τ 96–192 等於把閘門關掉（AMI 逐幀等於 fixed 1/30），和比較方式無關。兩個一致性檢查差 0。2026-12-23 使用者決定放進論文：表 IV（PAPER_TABLES 第 3 節）加 SAD 列，只報 F1 ≥ 0.95 各目標的呼叫率與留出 F1，不補完整網格 | `docs/acceptance/ablation_sad.md`、`results/esl_w16/ablation_sad/`、`paper/paper_ablation_sad.csv` | 主 |
| 16 | 2026-12-23 晚上–12-24 清晨 | **300-VW 閘門長迴圈**（計畫書 4.6.4）：功能測試（除錯器，7 個迴圈各 10 s）＋正式量測（3 輪 × 7 個迴圈各 5 分，閘門段和 WFI 交錯）；**300-VW 的 E7 能量模型驗證** | 每次能量（功率差 × E2 時間）：census 比對 1.39 µJ／臉（2026-12-28 修正彙整後 1.40）、取點 107 µJ／臉（K = 32）、16×16 差分 99 µJ、Statues 118 µJ、kalman 2.3 µJ、orb_ncc 追蹤幀 1,431 µJ；3 輪的功率差標準差 < 1%。冷快取準備 34.1 mW、閘門 40–55 mW（只大致相同，扣掉影響 < 0.1 µJ／幀）。E7 預測誤差：census A +4.0%、frame_diff −3.6%、orb_ncc +0.4%、每幀都跑 +0.1%（都在實測 1.4 個標準誤內）；κ：census A 1,795（2026-12-28 修正彙整後 1,794）、frame_diff 107、orb_ncc 7.6；底線佔每幀都跑 88.2%。第一次正式量測 00:49 板子重開而作廢，重錄一次完整 | `docs/acceptance/P10_gateloop_vw300.md`、`results/n6/gateloop/`、`results/n6/E5_E7/e57_vw300_run1_e7.*` | 主 |
| 17 | 2026-12-24 下午 | **VIGIL 閘門長迴圈（300-VW 片段）**（計畫書 4.6.4）：`n6/fw_vigil` 加功率量測支援（周邊關、標記線、TIM2、DMA、從 flash 開機照排程跑；縮圖標碼 6、NPU 碼 4、其他 CPU 碼 2）；功能測試（除錯器，3 段片段各 10 s）＋正式量測（13:47–14:12，3 輪 × 5 分，一次完成） | 每次能量 143.9 ± 1.35 µJ（功率差 64.37 mW × 2,235.6 µs，3 輪差 0.94%）；成本模型兩項（扣除法，主值）：vigil_down 72.6 µJ（45.2 mW × 1,607.4 µs）、vigil_gate 68.8 µJ（114.0 mW × 603.8 µs），兩個資料集相同；各部分功率差：其他 CPU 45.7、NPU 211.5、縮圖 45.4 mW。時間和 AMI 片段的 E2 差 < 0.1%。發現樣本時間窗比 ESP32 時間戳早約 150 µs（兩次錄製都是）；之前的閘門長迴圈修正後只差 +0.07%，沒改 | `docs/acceptance/P10_vigil_gateloop.md`、`results/n6/gateloop/vgl_vw300_run1_*`、`vgltest_*` | 主 |
| 18 | 2026-12-24 下午–12-27 | **AMI 的 E5–E7＋16×16 差分抽查**（計畫書 4.6.2–4.6.4）：重燒 AMI 片段（985 s）與主韌體（和 300-VW 用的映像逐位元組相同）；排程 `e57d_ami` = E5–E7 86 段（和 `sched_e57_ami.json` 逐段相同）＋差分長迴圈 3 段（片段 0–2，各 300 s）。功能測試 `e57dtest_ami`（除錯器下、每段 10 s）32 段都成功，呼叫次數和 PC 相同，只有 census A 片段 2 板子 10 次、PC 8 次（和 A4、P9 E4 的板上紀錄一致）。正式量測 `e57d_ami_run1` 2026-12-27 16:47–19:53 一次跑完（開機一次、89 段＋結束標記都收到、錯誤計數都是 0）。E6 = 11.35 mJ（300-VW 10.61 mJ，差 +7.0%）；底線 2392.5 mW、佔每幀都跑 89.4%；E7 誤差 −3.7% ～ +4.0%（AMI orb_ncc −4.5 個標準誤，模型低估）；差分抽查 +2.0%（+5.5 個標準誤，沒到 3%）。論文表格重跑（原有 CSV／圖逐位元組相同），新增能量表、能量 Pareto、表 III 每次能量 | `docs/acceptance/P10_ami_energy.md`；`results/n6/E5_E7_power.md`；`results/n6/E5_E7/e57d_ami_run1_*`；`results/n6/gateloop/e57d_ami_run1_spot_*`；`results/esl_w16/paper/PAPER_TABLES.md` 第 8–11 節 |
| 19 | 2026-12-27 | **P12 結果總表** | 依論文表與圖整理全部板上結果，每個數字附來源；P11 對齊分析、電池壽命、感測器敏感度不做（使用者決定） | `results/n6/N6_RESULTS.md`、`docs/acceptance/P12.md` | `results/n6/E5_E7/sched_e57d_ami.json`、`sched_e57dtest_ami.json`、`e57dtest_ami_*`；差分抽查分析 `scripts/n6/p10_gl.py spot` |
| 20 | 2026-12-28 | **框壽命模型**（PC，使用者要求、清單外；不改現有結果）：沿用舊框到第一次過期（FP 或 FN）的幀數 L，用它預測定期偵測的 F1，並算事後最佳閘門 | E[min(L,30)] 約 26.5–26.9 幀，約 8 成起點撐滿 30 幀；預測 F1 偏保守（最多 −2.5 個百分點，來自「過期後就一直過期」的假設）；事後最佳的呼叫率 0.034–0.038；BoxCensus 在 F1 ≥ 0.95 時是事後最佳的 1.27–1.91 倍，fixed 是 1.74–4.44 倍 | `docs/acceptance/lifetime_model.md`；`results/esl_w16/lifetime/` |
| 21 | 2026-12-28 | **PC 上的閘門成本 ÷ 一次偵測**（PC，使用者要求、清單外；不上板、不改論文表格）：同一台 PC、同一顆 P-core 跑 N6 的同一份閘門 C 程式（純量、和 N6 逐幀同樣的輸入，計算結果逐幀相同），偵測器 FP32 跑 ORT CPU 單執行緒與 ORT CUDA，和 N6 並排；n6cost.trace 換成 PC 單位成本算主表各操作點 | D：N6 21.9 ms、PC-CPU 16.2 ms、PC-GPU 3.7 ms（快狀態；慢狀態 7.0 ms）。全畫面閘門 ÷ D：N6 10–12%、PC-CPU 0.45–0.47%、PC-GPU 約 2%；BoxCensus 每幀閘門 ÷ D：N6 0.33–0.92%、PC-CPU 0.04–0.11%、PC-GPU 0.19–0.46%。每幀總時間排名在每個平台都和 N6 相同（F1 ≥ 0.95 BoxCensus 最低 7/7、F1 0.90 fixed 最低）；PC-CPU 上 BoxCensus 對 16×16 差分的領先縮小（0.72–0.91 倍），因為分散讀取卡在 DRAM 延遲（BoxCensus 比對只比 N6 快 3.7–7.7 倍，全畫面閘門快 31–35 倍）。另發現 N6 BoxCensus 比對單位成本的既有小問題（偏低 0.35–0.47%，每幀時間影響 ≤ 0.015%） | `docs/acceptance/pc_cost.md`；`results/esl_w16/pc_cost/PC_COST.md` | 輸入 `cache/pc_bench/`（含影格，不進 git）；參數 `results/esl_w16/pc_cost/inputs.csv` |
| 22 | 2026-12-28 | **修正 E2 census 比對單位成本的彙整**＋PC 成本後續＋命題 2 的篩選核對（使用者要求）：`p9_report.py` 的上一幀臉數改成在片段內位移，重產 E2、論文表格與下游；PC 成本只報冷快取、PC-GPU 欄不放 VIGIL；用 PC 成本核對命題 2 | census 比對 +0.471%（AMI）／+0.349%（300-VW）；主表只有 census A 變（+0.007–0.015%），顯示值只有 300-VW 3 格 1.105 → 1.106 ms，結論不變；κ census A 2,887 → 2,884、1,795 → 1,794；命題 2：被排除又贏過 fixed 在每個平台都是 0，和使用者算的一致 | `docs/acceptance/census_ver_fix_prop2.md` | `results/esl_w16/pc_cost/prop2_screen*.csv`；重產 log `results/esl_w16/logs/*quirkfix*` |
| 23 | 2026-12-28 晚上 | **V3 每看一次的誤報率、V4 隔幀看**（PC，使用者要求；事前存檔 `docs/prereg/prereg_V3.md`、`prereg_V4.md` 跑之前提交 9159bc9；不改論文表格） | V3：BoxCensus 的 α（以第一次過期為界）AMI 1.30／4.30%、300-VW 1.38／3.16%（F1 0.95／0.98），都不高於事前存檔的反推值；預測呼叫率 F ÷ Σw·H 用所有起點的 S(u) 誤差 −2.9% 到 +3.5%，用呼叫當下的 S(u) +0.2% 到 +23.4%（和事前存檔預期相反；拆解見結論）。V4：隔幀差分（每折挑 m）比 fixed 省 20–48%（F1 ≥ 0.95），**在 AMI 0.98 比主表 BoxCensus 快 1.0%、扣掉底線能量在 AMI 0.95／0.98 低 5.3%／13.7%**（事前存檔列為「預測不成立」，待使用者決定）；BoxCensus 也隔幀看時 9 個目標都比隔幀差分快（隔幀差分貴 3.3–44.4%） | `docs/acceptance/v3_v4.md`、`results/esl_w16/v3/V3.md`、`results/esl_w16/v4/V4.md` |
| 24 | 2026-12-28 深夜 | **V4b 補充分析＋V3／V4 結論大更新**（PC，使用者要求；事前存檔 `docs/prereg/prereg_V4b.md` 跑之前提交 ac9177f；不改論文表格） | 分析 1：隔幀差分對主表 BoxCensus，F1 ≥ 0.95 的 7 個目標 4 個顯著較貴、3 個持平（AMI 0.98 −1.0% [−5.7%, +3.6%]），沒有一個較便宜；對隔幀 BoxCensus 9/9 顯著較貴。分析 2：隔幀時 C(b) 的誤差（所有起點）主值 8 組 −1.3% 到 +0.6%、73 組每個 m −3.3% 到 +3.0%，照事前存檔的 ±5% 標準成立。另整理誤報率隨框齡（V3.md §6）與主表參數的網格邊界（V4b.md §3：BoxCensus r、d、K 多在最不敏感的邊界）。結論文件改成以 12 條主張為主軸，附主張對照表 | `docs/acceptance/v3_v4.md`；`results/esl_w16/v4/V4b.md` |
| 25 | 2026-12-30 | **V4c：新版推論 6 的窗口 γ ÷ (a_p − 1/R) < m ≤ P\* 核對**（PC，使用者要求；只用現有結果，不重跑、不改已有結果檔、不改論文表格） | P\*（主掃描 fixed 網格，和主表 fixed 同族）和主表 fixed 挑到的 N 18/18 相同，Opus 反推的 14 個值全對；「8、10」= 折 0 為 10、折 1 為 8。fixed 網格不是 1–30 每個整數（缺 7、9、11、13、14、16–19、21–24、26–29）；整數 P\* 只有 4 個目標的折 0 變大，兩折中較小的 P\* 不變。上緣：m > P\* 時兩種閘門都只剩不看的退化設定（N ≤ m，差分的 N = 該折 P\*）；「達標且真的有看」的最大 m = 兩折中較小的 P\*。70 格：較大 P\* 47／37、23／0（= Opus），較小 P\* 44／36、26／1，逐折 44／36、3／1、23／0；窗口內輸的 8 格都在下緣旁。56 格 BoxCensus 全部比差分便宜 7.2%–69.5%。187 項檢查通過 | `docs/acceptance/v4c_window.md`；`results/esl_w16/v4/v4c_window.csv`；`results/esl_w16/logs/v4c_window_20261230.log` |
| 26 | 2026-12-30 | **V1：用現有結果重算論文要用的數字**（PC，使用者要求；只用現有結果，不重跑、不改已有結果檔、不改論文表格） | H = 實測好幀比例 ÷ 留出呼叫率（偵測器 4 個目標）：BoxCensus 在 4 個目標都是實際方法中最大（AMI 0.95：完美 26.9 > BoxCensus 22.3 > 差分 19.9 > fixed 15.3 > VIGIL 15.1 > Statues 14.5）；Opus 的值是「目標 ÷ 呼叫率」，fixed／BoxCensus／差分重現得出，VIGIL 15.2 重現不出（實測 15.13）。記帳表（7 目標 × 7 方法，以一次偵測為單位，a_or = 框壽命動態規劃容許版）恆等式殘差 ≤ 2.2e-16；BoxCensus 多餘呼叫 0.009–0.034、γ̄ 0.003–0.009，7/7 贏；差分多餘呼叫 7/7 比 fixed 少但 γ̄ 0.103 > V − 多餘呼叫，0/7；ORB 多餘呼叫最少但 γ̄ 1.06–1.16。R：全畫面閘門在 R = 30 被排除 24/27（F1 ≥ 0.95：18/21），只有人工 −0.01 不排除（R ≥ 16／21／16 失效），實際也輸 fixed；被排除又贏 0。D\*（BoxCensus 和定期偵測打平的偵測時間）F1 ≥ 0.95 為 2.09–6.06 ms，N6 的 D 是 3.6–10.5 倍；F1 0.90 任何 D 都輸。33 項檢查通過 | `docs/acceptance/v1_numbers.md`；`results/esl_w16/v1/`；`results/esl_w16/logs/v1_numbers_20261230.log` |
| 27 | 2026-12-30 | **MP2 最小版（PC 端）：逐張量 INT8 偵測器**（使用者選 B2：MP2 的 NPU 不支援逐通道；不重算品質目標、P\*，不做預測） | 量化流程重現 N6 版逐位相同（只差匯出日期），逐張量版只改權重量化參數；偵測結果不同的幀（評估規則 16 px、IoU 0.5）AMI 0.43%、300-VW 0.61%，F1 0.997；E4 片段上框數不同 5/486、7/585（板上 vs PC 是 1/486、2/585）；閘門呼叫率變化 census A −0.09% ～ +0.69%、kalman 最多 +1.50%、orb −0.44%，frame_diff／Statues／VIGIL 不變；呼叫序列不同的幀 census A 5.9–9.5%（呼叫時間錯開，不是呼叫次數）。板子另裝 X-LINUX-AI v6.2.0 | `docs/acceptance/mp2_pertensor.md`；`results/mp2/` |
| 28 | 2026-12-30 | **MP2 第 1 步：偵測器走 ONNX Runtime＋VSINPU（停損）**（板上，使用者要求） | 原模型在 VSINPU 建 session 就 segmentation fault（原因：Resize 的 roi 是空字串；另外 3 個 MaxPool 帶 dilations 不支援、退回 CPU）；計算等價的改寫版（PC 上輸出逐位相同）全部 931 個節點在 NPU，Python 中位數 28.1 ms（ST 內建 .nb 19.45 ms）；NPU 輸出 vs PC：cos ≥ 0.9989、框數 30/30、最小 IoU 0.853；全部 CPU 506 ms。D（C 分段）、閘門、預測都還沒做 | `docs/acceptance/mp2_step1_detector.md`；log `results/mp2/logs/mp2_step1_*` |
| 29 | 2026-12-30 | **MP2 第 1 步：上板量單價、算預測**（板上，使用者要求；用 v_roi_nodil、ONNX Runtime＋VSINPU；不重播、不量功率） | D = 31.5 ms（設定輸入 4.2＋NPU 推論 27.2＋後處理 0.02；不含設定輸入 27.3）；閘門 A35 純量（NEON 0 道）；預測（N6 版呼叫序列、只換單價）：BoxCensus 在 F1 ≥ 0.95 的 7 個目標贏 fixed 7/7、最快 7/7，F1 0.90 輸 fixed；推論 1 被排除又贏 fixed 0；D ÷ D\* = 8.0–24.0；重播段 AMI ES2011d.Closeup1@14375、300-VW 031@1700（各 162 幀）；逐張量序列的敏感度最大 1.49%、結論 0 格改變 | `docs/acceptance/mp2_step1.md`；`results/mp2/MP2_STEP1.md`、`results/mp2/mp2_*.csv`、`results/mp2/board/` |
| 30 | 2026-12-30 | **MP2 第 2 步：端到端重播**（板上，使用者要求；每個資料集 3 段（選法同第 1 步、挑 3 段同 N6 P5）× 7 個方法 × 3 次；VIGIL 不在重播裡；不量功率） | 一致性全過（決定性 42/42、呼叫幀框逐位相同、用板上框重模擬 0 幀不同、最長不呼叫 ≤ 29）；3 段合併：AMI BoxCensus 1.63 ms 最快（fixed 2.08）、300-VW kalman 1.43 ms 最快（BoxCensus 1.64、fixed 2.24），贏家和排名和重播前的預測相同；每段：1/6 贏家改變（AMI 第 2 段 fixed 快 1%）；(b) 板上序列代入模型 −0.1% ～ −26.3%（全部偏低）：NPU 閒置約 0.3 s 以上後 D 33.5 ms（連續 31.6、單價 31.5）、orb_ncc 追蹤成本和內容有關；300-VW 片段的 kalman 呼叫率比留出低 34%（不在選段分數裡） | `docs/acceptance/mp2_step2.md`；`results/mp2/step2/MP2_STEP2.md`、`results/mp2/step2/*.csv`、`raw/`、`build/`、`logs/` |

---

## 2. 論文主結果的資料（現行版本：16 px、R = 30、census A）

### 2.1 資料集、偵測器、評估設定

| 內容 | 檔案 | 說明 |
|---|---|---|
| 設定總覽（偵測器、前處理、分折、挑參數規則） | `results/esl_w16/ESL_RESULTS.md`「設定」 | |
| 0a 偵測快取 | `ESL_RESULTS.md`「0a」；快取在 `cache/yolov8n_face_320/<ds>/<video>/` | 每幀偵測框 `dets.npz`、亮度 `y320.npy` 等 |
| 0b 人工標註換算係數（偵測器 vs 標註） | `results/esl_w16/vw300/DETECTOR_VS_GT.md`（ChokePoint 版：`results/esl_w16/chokepoint/`） | |
| 0c 召回率 vs 臉大小（16 px 門檻的來源） | `results/esl/0c_recall_vs_size.md/.csv/.png`、`0c_recall_vs_size_faces.csv.gz` | 和門檻無關，兩個版本共用 |
| 0d 沒標到的臉（不評估區域） | `results/esl_w16/0d_unlabeled_faces.md/.csv` | |
| letterbox 和量化校正流程逐位元相同 | `results/esl/logs/verify_letterbox.log` | |
| 每支影片的靜止比例 | `results/esl_w16/step2/still_ratio_per_video.csv` | |
| 每幀都跑時的 F1（參考上限） | `results/esl_w16/step2/every_frame.csv` | |

### 2.2 主表、Pareto、消融（census A 為主，論文用）

全部在 `results/esl_w16/paper/`，總表 `PAPER_TABLES.md`；由 `python -m gate_sim.esl.paper ... tables` 產生。

| 內容 | 檔案 |
|---|---|
| 論文主表（表 II）：6 個方法＋VIGIL-Adapted（驗證集 θ，3 個 seed 平均 ± 標準差）＋每幀都跑；呼叫率、F1、N6 每幀時間、相對 fixed | `paper_main.csv`；`PAPER_TABLES.md` 第 1 節 |
| Pareto：左邊呼叫率、右邊每幀時間（含 VIGIL-Adapted 曲線；VIGIL-Original 原文設定只畫一個點） | `paper_pareto_ami_det.png`、`paper_pareto_vw300_det.png`、`paper_pareto_vw300_gt.png`；資料 `paper_pareto.csv` |
| 消融：census A vs fixed、vs 純定期（呼叫比、時間比、F1 差的 95% CI） | `paper_ablation_periodic.csv`；第 3 節 |
| 消融：census A vs SAD（同樣取樣點、K、N、Ne、band；呼叫比、F1 差的 95% CI；不報每幀時間） | `paper_ablation_sad.csv`；第 3 節（SAD 列）；來源 `results/esl_w16/ablation_sad/`，結論 `docs/acceptance/ablation_sad.md` |
| 消融：只開關差分（census A vs C+D*，固定 census 參數） | `paper_ablation_diff_toggle.csv`；第 4 節 |
| 每幀時間 vs 空畫面比例 | `paper_empty_curve_ami.png/.csv`；第 5 節 |
| census A vs C+D*：狀態比例、進場事件、差分命中率 | `censusA_vs_cdstar_summary.csv`、`censusA_vs_cdstar_events.csv`、`censusA_vs_cdstar_entry_paired.csv`；第 6 節 |
| 成本模型 vs E4 板上實測 | `paper_e4_model_check.csv`；第 7 節 |
| 板上單位成本（從 E2、E4 讀出） | `unit_costs.json` |
| 能量常數（底線、E6、閘門功率差、VIGIL；兩個資料集） | `energy_constants.json`；第 8 節（`gate_sim/esl/energy.py` 讀 `results/n6/E5_E7/`、`results/n6/gateloop/`） |
| 能量表（主表的設定；整板／扣掉底線兩欄；Statues、kalman、VIGIL 加註 †） | `paper_energy.csv`；第 9 節 |
| 能量 Pareto（一張圖兩個子圖：(a) 整板、(b) 扣掉底線） | `paper_energy_pareto_ami_det.png`、`paper_energy_pareto_vw300_det.png`、`paper_energy_pareto_vw300_gt.png`；資料 `paper_energy_pareto.csv`；第 10 節 |
| 表 III 每次能量（單位成本表加兩欄） | 單位成本表（第 1 節之前）；E7 對照與內文用的數字（底線佔比、最多能省、κ）在第 11 節 |
| 論文設定的呼叫序列（逐影片） | `paper/calls/<ds>/<video>.npz` |

### 2.2b VIGIL 對照方法（2026-12-14）

全部在 `results/esl_w16/vigil/`；由 `bash scripts/esl/run_vigil.sh` 產生（`gate_sim/esl/vigil.py`），結論 `docs/acceptance/vigil_baseline.md`。

| 內容 | 檔案 | 狀態 |
|---|---|---|
| 完整結果（主表兩種 θ 挑法、跨資料集、免費縮圖敏感度、量化與板上一致性） | `VIGIL.md` | 主 |
| 留出折逐 seed／平均 | `vigil_heldout.csv`、`vigil_summary.csv` | 主 |
| 跨資料集（VIGIL、census A、fixed、frame_diff＋逾時） | `vigil_crossdomain.csv` | 主 |
| 「硬體免費縮圖」敏感度（所有主表方法） | `free_downscale.csv` | 補（2026-12-14 決定不放正文） |
| int8 vs float、板上 vs PC 決策一致性 | `quant_agreement.csv`、`board_agreement.csv` | 主 |
| 42 個閘門（權重、ONNX float／int8、訓練紀錄） | `models/<model>/` | 原始 |
| 訓練樣本（幀索引與標籤）、每幀分數、每個設定的計數與呼叫序列 | `examples/`、`scores/`、`sweep/`、`configs.csv` | 原始 |
| 閘門輸入快取 80×80 RGB | `cache/yolov8n_face_320/<ds>/<video>/rgb80.npy` | 原始（含人臉，不在 git） |
| 紀錄 | `results/esl_w16/logs/vigil_*.log`（含當機重跑） | |

### 2.3 完整的 ESL 表（含所有方法、補充版本）

在 `results/esl_w16/`；人看的總表是 `ESL_RESULTS.md`。

| 內容 | 檔案 | 狀態 |
|---|---|---|
| SAD 消融（同樣的取樣點，census 比對換成 SAD；2026-12-22） | `ablation_sad/ablation_sad.md`（表）、`ablation_sad.csv`（全部欄位）、`checks.json`、`plan.json`、`per_video/`；結論 `docs/acceptance/ablation_sad.md`；程式 `scripts/esl/ablation_sad.py` | 主（論文用的是 `paper/paper_ablation_sad.csv`；這裡的 SAD 每幀時間是估計值，不進論文） |
| 框壽命模型（2026-12-28，PC，使用者要求；放不放論文待定） | `lifetime/LIFETIME.md`（表）、`lifetime_summary.csv`（壽命分布、空畫面／多臉幀）、`lifetime_hist.csv`、`periodic_pred.csv`（P = 1–30 預測 vs 實際 F1、誤差拆解）、`ap_compare.csv`、`oracle.csv`（事後最佳 vs fixed vs BoxCensus）、`oracle_frontier.csv`、`sweep_check.csv`、`checks.json`；結論 `docs/acceptance/lifetime_model.md`；程式 `gate_sim/esl/lifetime.py` | 補 |
| PC 上的閘門成本 ÷ 一次偵測（2026-12-28，PC，使用者要求；用在跨平台翻轉圖，放哪裡待定；只報冷快取，PC-GPU 主值用快狀態、不放 VIGIL） | `pc_cost/PC_COST.md`（全部表格）、`prop2_screen.csv`／`prop2_screen_summary.csv`（命題 2 的篩選）、`unit_cost_table.csv`（單項成本三欄並排：PC-CPU、PC-GPU、N6）、`gate_ratio_main.csv`（主表操作點的每幀閘門成本 ÷ D、每幀總時間 ÷ D）、`unit_costs_long.csv`、`unit_costs_pc.json`、`cuda_states.csv`（GPU 快／慢狀態）、`checks.json`（和 N6 逐幀相同、CPU vs CUDA 框）、`env.json`、`inputs.csv`、`raw/`；結論 `docs/acceptance/pc_cost.md`；程式 `gate_sim/esl/pccost.py`、`n6/host/pcbench/`、`scripts/pc/pc_onnx_time.py` | 補 |
| V3 每看一次的誤報率（2026-12-28，PC，使用者要求；事前存檔 `docs/prereg/prereg_V3.md`；放不放論文待定） | `v3/V3.md`（表）、`v3_runs.csv`（α、呼叫原因、延遲、F1、好幀比例）、`v3_pred.csv`（預測對實際、誤差拆三筆）、`v3_km.csv`（Kaplan–Meier 觸發率、Z(u)）、`v3_survival.csv`（兩條 S(u)）、`v3_calls.csv.gz`（逐次呼叫）、`v3_checks.csv`；逐次看的紀錄在 `cache/v3/esl_w16/looks/`（不進 git）；結論 `docs/acceptance/v3_v4.md` | 待定 |
| V4 隔幀看（2026-12-28，PC，使用者要求；事前存檔 `docs/prereg/prereg_V4.md`；論文表格等使用者看完再加） | `v4/V4.md`（表）、`v4_selected.csv`（每折挑 m 的結果：呼叫率、F1、每幀時間、能量兩欄；隔幀差分與隔幀 BoxCensus）、`v4_by_m.csv`（每個 m 各自挑參數）、`v4_checks.csv`；逐影片計數在 `cache/v4/esl_w16/per_video/`（不進 git）；結論 `docs/acceptance/v3_v4.md` | 待定 |
| V4b 補充分析（2026-12-28，PC，使用者要求；事前存檔 `docs/prereg/prereg_V4b.md`；論文表格等使用者看完再加） | `v4/V4b.md`（表）、`v4b_ci.csv`（每幀時間與扣掉底線能量比的 95% 區間；影片為單位，AMI 另以會議為單位）、`v4b_cb_runs.csv`、`v4b_cb_pred.csv`（隔幀時的 C(b)：α、預測、誤差、拆解）、`v4b_checks.csv`、`grid_edges.csv`、`grid_N.csv`（主表參數的網格位置）；隔幀呼叫序列在 `cache/v4b/`（不進 git）；主張對照表在 `docs/acceptance/v3_v4.md` | 待定 |
| V4c 新版推論 6 的窗口核對（2026-12-30，PC，使用者要求；只用現有結果；論文怎麼放待定） | `v4/v4c_window.csv`（9 個目標 × 10 個 m：每折 P\*〔網格、純定期、1–30 整數〕、主表 fixed 的 N 與 a_p、γ、下緣、是否在窗口內、兩種閘門每折的設定與是否退化、留出數字、差分是否贏 fixed、BoxCensus 比差分便宜多少）；結論 `docs/acceptance/v4c_window.md` | 補充 |
| V1 論文用的數字（2026-12-30，PC，使用者要求；只用現有結果；論文怎麼放待定） | `v1/v1_H.csv`（H 三種算法：實測好幀 ÷ 呼叫率、目標 ÷ 呼叫率、VIGIL 平均值相除；Opus 對照）、`v1_H_seeds.csv`（VIGIL 各 seed）、`v1_ledger.csv`（記帳表：a − a_or、γ̄、V、每幀成本、恆等式殘差）、`v1_R.csv`（全畫面閘門的 R 門檻）、`v1_Dstar.csv`（BoxCensus 和定期偵測打平的 D\*）、`v1_checks.csv`；結論 `docs/acceptance/v1_numbers.md` | 補充 |
| MP2 逐張量偵測器（2026-12-30，PC，使用者要求；不改已有結果） | `results/mp2/PERTENSOR.md`（總表）；`quant_pertensor.json`（量化核對）；`pt_det_summary.csv`、`pt_det_video.csv`、`pt_iou_hist.csv`（偵測結果逐幀比）；`pt_calls_summary.csv`、`pt_calls_video.csv`、`pt_calls_checks.csv`（閘門呼叫序列）；log 在 `results/mp2/logs/`（含板上安裝 X-LINUX-AI 的紀錄） | 補充（MP2 跨平台；論文怎麼用待定） |
| MP2 單價與預測（2026-12-30，板上，使用者要求；論文怎麼用待定） | `results/mp2/MP2_STEP1.md`（總表）；`mp2_unit_costs.csv`／`.json`（MP2、N6、PC 單價與 ÷ D）；`mp2_predictions.csv`（各目標排名、贏家、排除；`mp2_predictions_raw.csv` 含 n6／mp2／mp2nc 三種單價）；`mp2_ledger.csv`；`mp2_Dstar.csv`；`mp2_segment_candidates.csv`、`mp2_segment_predictions.csv`；`mp2_predictions_pertensor*.csv`（敏感度）；板上原始紀錄 `results/mp2/board/raw/`、建置與 NEON 檢查 `results/mp2/board/build/` | 補充（MP2 跨平台） |
| MP2 端到端重播（2026-12-30，板上，使用者要求；論文怎麼用待定） | `results/mp2/step2/MP2_STEP2.md`（總表）；`segments.csv`、`segment_candidates.csv`（選段）；`predictions_pre.csv`、`pc_calls_pertensor.npz`、`predictions_pre.sha256.json`（重播前記下的預測）；`replay_results.csv`（每段每方法 (a)–(d)）、`replay_pooled.csv`（3 段合併）、`replay_checks.csv`、`replay_box_compare.csv`、`replay_npu_idle.csv`（呼叫幀 D 依閒置長度）、`replay_representativeness.csv`；板上逐幀紀錄 `raw/`；建置與 NEON 檢查 `build/`；`board_inputs.csv`、`logs/` | 補充（MP2 跨平台） |
| 留出折結果（所有方法、所有目標、加限制／不加限制） | `step2/heldout_all.csv`；`ESL_RESULTS.md` 步驟 2 | 主（加限制）／補（不加限制） |
| 每個方法 × 目標挑出的設定 | `step2/selected_main.csv` | 主 |
| Pareto（舊版：只有呼叫率，含 census B／v2 等） | `step2/pareto_*_det.png`、`pareto_*_gt.png`、`pareto_*.csv` | 補 |
| 參數敏感度（C+D*） | `step2/sensitivity.csv`；`ESL_RESULTS.md`「參數敏感度」 | 補（C+D* 已是消融） |
| 消融（C+D* vs D*、census B vs O+D*、census v2、C+D* vs 定期） | `step3/ablation.csv`；`ESL_RESULTS.md` 步驟 3 | 補 |
| 事件層級指標、Theorem 1 | `event_level.md`；`events/event_level.csv`、`events/event_level_events.csv.gz`、`events/checks.json` | 主 |
| 結構上限全量檢查 | `P1_struct_bounds.md/.csv` | 主 |
| 新臉延遲（ChokePoint 真實進場） | `step4/latency_summary.csv`、`latency_events.csv`、`events.json`；`ESL_RESULTS.md` 步驟 4 | 補（ChokePoint 不放正文） |
| 讀取量（公式） | `step5_read_volume.csv`；`ESL_RESULTS.md` 步驟 5 | 主（census 的公式可用；實測見 E2） |
| orb_ncc 每幀運算量（含金字塔、梯度） | `orb_ops/orb_ops_summary.csv`、`orb_ops/<ds>/`；`ESL_RESULTS.md`「orb_ncc 每幀運算量」 | 主（限制討論用） |
| census v2 的設定與結果 | `v2/<ds>_configs.csv`、`v2/<ds>/`、`v2/bases.json` | 補 |
| 主掃描的逐影片原始結果 | `sweep/<ds>/<video>.{main,T,orb}.npz`、`sweep/configs.csv` | 原始 |
| 當機重跑紀錄 | `ESL_RESULTS.md`「當機重跑紀錄」；`logs/` | |

### 2.4 STM32N6 板上實測

在 `results/n6/`；總報告 `docs/acceptance/P6_P9.md`（census A 補測見 `docs/acceptance/censusA_main.md` 第 6 節）。

| 實驗 | 內容 | 人看的結果 | 原始資料 |
|---|---|---|---|
| E0 偵測器正確性 | `stedgeai validate` 板上 vs PC；解碼成框比對 | `E0_validate.md` | `E0/`（validate 報告、`real_frames_compare.csv`、`weights_sha256.txt`、`summary.json`）、`E0_run.log` |
| E1 偵測器分段時間 | 前處理、NPU、後處理；CPU letterbox 參考 | `E1_detector_stages.md/.csv` | `E1/ami_frames.csv`、`E1/vw300_frames.csv`、`letterbox_cpu.csv`、`decode_check.json`、`E1_run_*.log` |
| E2 閘門單項 | 每個閘門的時間、讀取量、常駐記憶體、反組譯檢查、LK 板上 vs PC（census 比對 2026-12-28 修正彙整，見 `docs/acceptance/census_ver_fix_prop2.md`） | `E2_gates.md/.csv` | `E2/<ds>_c<k>.csv`（逐幀）、`disasm_check.txt`、`lk_check.json`、`resident.json`、`orb_cost_model.json`、`E2_run_*.log` |
| E4 端到端重播 | 6 個方法 × 3 段片段 × 3 次；呼叫序列、F1、最長不呼叫 | `E4_replay.md` | `E4_summary.json`、`E4_logs/e4_<ds>_c<k>_<方法>.csv`（逐幀計時）與 `_boxes.npz`、`E4_run_*.log` |
| E3 每幀時間預算 | 由 E4 紀錄產生（沒有另外上板） | `E4_replay.md` 的 E3 節、`E3_budget_cdf.png` | `E3_budget.csv` |
| P4 閘門 C 程式 vs Python | census、差分、Statues、kalman、LK、FAST、呼叫策略 | `P4_gates_host.md` | `P4_*_check.csv`、`P4_gate_check.json/.log`；census A：`P4_policy_check_census_A.csv` |
| E2 補充：VIGIL 閘門 | 板上單次成本（縮圖、組輸入、NPU、線性層）、16×16 差分只比對、Statues 縮圖後；板上 vs PC 比對；反組譯 | `E2_vigil.md/.csv` | `E2_vigil/<ds>_c<k>.csv`（逐幀）、`_q.npy`（NPU 輸出）、`checks.csv`、`disasm_check.txt`、`vigil_generate_report.txt`、`model.json` |
| P5 重播片段 | 自動挑片段、flash 映像、PC 參考序列 | `P5_clips.md`；census A 代表性：`P5_census_A.md` | `P5_clips.csv`、`P5_clips_summary.json`、`P5_reference/*.npz`、`P5_flash/*.json`（映像格式與 sha256） |
| P10 前置（2026-12-21） | 自我測試（TIM2、GPIO 讀回、時間槽、DMA vs CPU 複製）；P10 路徑重跑 E4 和 P9 紀錄逐幀比 | `docs/acceptance/P10_prereq.md` | `P10_prereq/pwrtest_*.json`、`pwrtest_dma_*.csv`、`A4_check.csv`、`E4p_logs/`、`a4_run.log` |
| P10 量測系統上板（2026-12-22） | 檢查用排程（碼 7 閒置、閒置、偵測器連續、每幀都跑）的各段電流與功率（已乘 k、× 5.01 V）；量程；電表對照與校正係數 | `docs/acceptance/P10_bench.md` | `P10_bench/cal_k.json`、`b4_meter_compare.json`、`a5_flashboot_check2_segments.csv`（不接 ST-LINK）、`a5_devtest2_segments.csv`、`a5_ramtest3_segments.csv`（接著 ST-LINK）、`*_range.txt`、`*_record.json`、`hold_*.json`、`drift_periph_off.json`（開電後漂移的觀察）、`a5_periph_off_segments.csv`、`a5_e57test_devtest.txt`（E5–E7 功能測試每段狀態與呼叫次數） |
| E5–E7 正式量測（300-VW 2026-12-22、AMI 2026-12-27，都完成） | 底線、fixed 掃呼叫比例、census A／frame_diff＋逾時／orb_ncc 的整板功率（計畫書 4.6.2–4.6.3）。300-VW 第 1 次 20:31–23:41 錄完、資料可用（量測段沒有重開；4 段底線上升 0.68%，要內插）；AMI：12-24 重燒片段與主韌體、功能測試 `e57dtest_ami` 32 段都成功（`E5_E7/e57dtest_ami_devtest.txt`、`e57dtest_ami_record.log/.json`），正式量測 `e57d_ami_run1` 2026-12-27 16:47 開錄（排程 `E5_E7/sched_e57d_ami.json`：E5–E7 86 段＋16×16 差分抽查 3 段，約 185 分），16:47–19:53 一次跑完、資料可用（`docs/acceptance/P10_ami_energy.md`） | `results/n6/E5_E7_power.md`（總報告） | 排程表（每段編號 → 輪次、模式、片段、cfg、PC 參考呼叫次數）`E5_E7/sched_e57_vw300.json`、`sched_e57_ami.json`、`sched_e57test_vw300.json`；錄製設定與檢查數字 `E5_E7/e57_vw300_run1_record.json`；每段原始平均（未扣底線、未修漂移）`E5_E7/e57_vw300_run1_segments_raw.csv`；300-VW 初步分析（`scripts/n6/p10_e57.py analyze`）：每段整理 `E5_E7/e57_vw300_run1_seg.csv`、各方法兩欄 `E5_E7/e57_vw300_run1_methods.csv`、E6 擬合 `E5_E7/e57_vw300_run1_e6.json`（E6 = 10.61 mJ，R² 0.999，NPU 階段檢查 10.61 mJ）；E7（`scripts/n6/p10_e57.py e7`，2026-12-24）：每段 `E5_E7/e57_vw300_run1_e7_seg.csv`、每個方法的預測誤差、κ `E5_E7/e57_vw300_run1_e7.csv`、摘要 `e57_vw300_run1_e7.json`、log `e57_vw300_run1_e7.log`（結論 `docs/acceptance/P10_gateloop_vw300.md`）；原始錄製 `cache/n6_power/raw/e57_vw300_run1.bin`（不進 git）。AMI：錄製設定 `E5_E7/e57d_ami_run1_record.json`、每段原始平均 `e57d_ami_run1_segments_raw.csv`、每段整理 `_seg.csv`、各方法兩欄 `_methods.csv`、E6 `_e6.json`（11.35 mJ）、E7 `_e7.json`、`_e7.csv`、`_e7_seg.csv`；差分抽查 `results/n6/gateloop/e57d_ami_run1_spot_summary.json`、`_spot_seg.csv`；原始錄製 `cache/n6_power/raw/e57d_ami_run1.bin`（不進 git） |
| 閘門長迴圈（300-VW，2026-12-24） | 6 個閘門＋冷快取準備，每個 3 輪 × 5 分（片段 0、1、2），閘門段和同段 WFI 的功率差 × E2 單次時間 = 每次能量（兩個資料集；census 每個 K）；冷快取準備扣掉的版本另列 | `docs/acceptance/P10_gateloop_vw300.md` | 每段 `gateloop/gl_vw300_run2_seg.csv`、每個閘門 `gateloop/gl_vw300_run2_gates.csv`、摘要 `gl_vw300_run2_summary.json`、log `gl_vw300_run2_analyze.log`；排程 `gateloop/sched_gl_vw300.json`；錄製設定 `gateloop/gl_vw300_run2_record.json`；功能測試 `gateloop/gltest_devtest.txt`（DWT 冷快取比例）、`gltest_vw300_record.json`；作廢的那次 `gateloop/gl_vw300_run1_VOID_record.json`；原始錄製 `cache/n6_power/raw/gl_vw300_run2.bin`（不進 git） |
| VIGIL 閘門長迴圈（300-VW 片段，2026-12-24） | 每週期 WFI 20 ms＋VIGIL 9 次，3 輪 × 5 分（片段 0、1、2）；每次能量 = 功率差 × 閘門段總時間 ÷ 次數（4.6.4）；成本模型兩項（縮圖、閘門）用「扣除」分法，樣本時間窗延遲由資料掃出 | `docs/acceptance/P10_vigil_gateloop.md` | 排程 `gateloop/sched_vgl_vw300.json`；功能測試 `gateloop/vgltest_devtest.txt`、`vgltest_vw300_record.json`、`vgltest_vw300_seg.csv`、`vgltest_vw300_lagscan.csv`、`vgltest_vw300_summary.json`；正式量測 `gateloop/vgl_vw300_run1_seg.csv`（每段）、`_summary.json`（含兩項分法、延遲對照）、`_lagscan.csv`、`_analyze.log`、`_record.json`；原始錄製 `cache/n6_power/raw/vgl_vw300_run1.bin`（不進 git） |
| 測試紀錄 | | `P1_P5_tests.log`、`P6_P9_tests.log`、`censusA_tests.log`、`P10_prereq/tests.log` | |

### 2.5 早期但寫研究歷程可能會用到的數據

| 內容 | 檔案 | 狀態 |
|---|---|---|
| MCD-rPPG 主實驗（BlazeFace、609,120 列） | `results/runs.csv.gz`、`summary_by_config.csv`、`report_tables.md`、`report_key_numbers.json` | 舊 |
| MCD 的上限（oracle）與 fixed_skip_E | `results/mcd_oracle/` | 舊 |
| 長 N 消融（MCD、AMI） | `results/ablation/` | 舊 |
| 各資料集逐影片特徵、census A 輸贏分析 | `results/<ds>/video_features.csv`、`results/<ds>/ANALYSIS.md` | 舊 |
| 片段拆分逐列結果 | `results/<ds>/segment_split*.csv(.gz)` | 舊 |
| 合成片段回歸測試（只有 34 px） | `results/esl/regression_synthetic.md/.csv` | 補（不進正文） |

---

## 3. 圖片清單

| 圖 | 內容 | 狀態 |
|---|---|---|
| `results/esl_w16/paper/paper_pareto_ami_det.png` | AMI Pareto（呼叫率／每幀時間），census A 為主 | 主 |
| `results/esl_w16/paper/paper_pareto_vw300_det.png` | 300-VW Pareto（偵測器為參考） | 主 |
| `results/esl_w16/paper/paper_pareto_vw300_gt.png` | 300-VW Pareto（人工標註為參考） | 主 |
| `results/esl_w16/paper/paper_energy_pareto_ami_det.png`、`paper_energy_pareto_vw300_det.png`、`paper_energy_pareto_vw300_gt.png` | 能量 Pareto（F1 對每幀能量；(a) 整板、(b) 扣掉底線，fixed 也畫） | 主（放哪種能量軸等使用者決定） |
| `results/esl_w16/paper/paper_empty_curve_ami.png` | 每幀時間 vs 空畫面比例（含 VIGIL-Adapted） | 主 |
| `results/n6/E3_budget_cdf.png` | 板上每幀處理時間累積分布（含 census A） | 主 |
| `results/esl/0c_recall_vs_size.png` | YOLO 召回率 vs 臉大小（16 px 門檻來源） | 主 |
| `results/esl_w16/v3/v3_scatter.png` | V3：預測呼叫率對實際（兩條 S(u) 兩個子圖，對數座標） | 待定 |
| `results/esl_w16/v4/v4_rate_vs_m.png` | V4：達標時的呼叫率對看的間隔 m（9 個目標，隔幀差分與 BoxCensus） | 待定 |
| `results/esl_w16/step2/pareto_*.png` | 16 px 舊版 Pareto（只有呼叫率，含所有方法、ChokePoint） | 補 |
| `results/esl/step2/pareto_*.png` | 34 px 版 Pareto | 補 |
| `results/segment_split.png` | 有臉／沒臉片段拆分 | 舊 |
| `results/dataset_comparison.png` | 4 個資料集比較（BlazeFace） | 舊 |
| `results/pareto_iou_vs_callrate.png`、`latency_vs_callrate.png` | MCD 與合成片段 | 舊 |
| `results/sanity_pan_fails.png` | 健全性檢查（平移測試） | 舊 |
| `results/<ds>/pareto_iou*_vs_callrate.png`、`results/chokepoint/latency_vs_callrate.png` | 各資料集（BlazeFace） | 舊 |
| `results/failures/`、`results/<ds>/failures/` | 失敗案例截圖（含人臉） | 不能公開，不在 git |

---

## 4. 原始資料、快取、模型（大多不在 git）

| 類別 | 位置 | 內容 | 備註 |
|---|---|---|---|
| 資料集：300-VW | `data/300vw/300VW_Dataset_2015_12_14/`（原始壓縮檔 `data/300vw_raw/`） | 114 支、218,597 幀、68 點標註 | 使用者填表取得；不轉散布 |
| 資料集：AMI 近拍 | `data/ami/<會議>/` | 40 支、600,000 幀 | CC BY 4.0 |
| 資料集：ChokePoint | `data/chokepoint/frames/`、`groundtruth/`（原始 `data/chokepoint_raw/`） | 24 段、58,972 幀 | 不放論文（補） |
| 資料集：MCD-rPPG | `C:/Users/miat/.cache/huggingface/hub/datasets--akramic--mcd_rppg/...`（不在專案裡） | 108 支 | 舊 |
| 合成片段 | `data/synthetic/`（`scripts/make_synthetic.py` 產生） | 平移、進場、切入等 | 回歸測試用 |
| AVA-ActiveSpeaker | `data/ava_raw/`、`data/ava_videos/` | 只下載部分、抽一支影片檢查過 | 候選，沒有採用（`docs/dataset_candidates.md`） |
| YOLO 偵測快取 | `cache/yolov8n_face_320/<ds>/<video>/` | `dets.npz`（每幀框）、`y320.npy`（亮度）、`small16.npy`、`statues.npz`、`meta.json`；有人工標註的資料集（300-VW、ChokePoint）另有 `gt.npz`、`ignore_w16.npz`；`min_face.json` | 主；可用 `gate_sim.esl.cache` 重建 |
| BlazeFace 偵測快取 | `cache/blazeface_front_128/` | 早期實驗 | 舊 |
| 量化校正幀 | `cache/yolo_calib/` | 校正／保留集與清單 | |
| MP2 逐張量偵測快取 | `cache/mp2_pt/<ds>/<video>/dets.npz`、`check.json`；呼叫序列 `cache/mp2_pt/calls/` | 逐張量 INT8 模型每幀的框（格式同主快取）；逐張量模型本身在 `models/yolov8n_face_320/yolov8n_face_320_qdq_int8_pertensor_stedgeai.onnx`（`scripts/mp2/quant_pertensor.py` 產生） | 2026-12-30，MP2 最小版 |
| MP2 重播輸入 | `cache/mp2_step2/seg_<ds>_<i>.bin`（6 段影格＋方法設定；含人臉，不進 git；sha256 在 `results/mp2/step2/board_inputs.csv`） | 板上 `/root/mp2/data2/` 有同一份 |
| ST Edge AI 編譯輸出 | `cache/stedgeai/`、`cache/n6_build/gen*`（部署版網路） | | |
| 板上量測韌體建置 | `cache/n6_build/fw/`、`bench_logs/`、`flash_state.json`（目前 flash 裡是哪個資料集的片段） | | 目前 flash 裡是 AMI 片段與主韌體（2026-12-24 14:47 重燒，排程 `e57d_ami`） |
| 重播片段 flash 映像 | `cache/n6_flash/ami_clips.bin`、`vw300_clips.bin` | 含人臉 | 不能公開，不在 git |
| 模型 | `models/yolov8n_face_320/`（QDQ INT8 與 float ONNX）、`models/third_party/yolov8n-face-lindevs.pt`、`models/st_ref/`（ST 人體版 YOLOv8n 參考） | | 不轉散布，不在 git |

---

## 5. 程式與設定

| 用途 | 位置 |
|---|---|
| 設定檔（依序合併） | `configs/base.yaml`（早期與共用）、`configs/esl.yaml`（ESL）、`configs/esl_w16.yaml`（16 px） |
| ESL 主流程（快取、掃描、分析、報告） | `gate_sim/esl/`：`cache.py`、`sweep.py`、`engine.py`、`analyze.py`、`report.py`、`events.py`、`orb_ops.py`、`stage_c.py`、`lifetime.py`（框壽命模型）、`pccost.py`（PC 上的閘門成本 ÷ 偵測）、`v3_looks.py`（V3 每看一次的誤報率）、`v4_stride.py`（V4 隔幀看）、`mp2_pt.py`（MP2 逐張量偵測器的比對與閘門重播；量化與 VSINPU 診斷在 `scripts/mp2/`）、`mp2cost.py`（MP2 單價 → 預測）、`mp2_replay.py`（MP2 第 2 步：選段、重播前預測、板上輸入、重播分析；板上程式 `n6/mp2bench/`，重播 `replay.c`、驅動 `scripts/mp2/mp2_board.py`）、`v4b.py`（V4b：信賴區間、隔幀 C(b)、網格邊界）、`v4c_window.py`（V4c：推論 6 的窗口核對）、`v1_numbers.py`（V1：H、記帳表、R、D\*）；流程腳本 `scripts/esl/run_all.sh` |
| 論文用表與圖、成本模型 | `gate_sim/esl/paper.py`、`gate_sim/esl/n6cost.py`（含 VIGIL 與「免費縮圖」單位成本） |
| VIGIL 對照方法 | `gate_sim/esl/vigil.py`、`scripts/esl/run_vigil.sh`；板上 `n6/gates/vigil_gate.c`、`n6/fw_vigil/`、`scripts/n6/vigil_bench.py`、`n6/fw/mpool/*vigil*` |
| 閘門 C 程式（板上與 PC 共用） | `n6/gates/`（說明 `n6/gates/README.md`）；PC 對照 DLL：`n6/host/build.sh`；PC 計時程式：`n6/host/pcbench/build.sh`（GPU 版 ONNX Runtime 在 `.venv_gpu/`，不進 git） |
| 板上量測韌體與主機端 | `n6/fw/`（說明 `n6/fw/README.md`；P10 前置在 `app/pwr.c` 與 README 第 3 節）、`scripts/n6/n6_bench.py`、`n6_common.py` |
| 各階段腳本 | `scripts/n6/p4_gate_check.py`、`p5_clips.py`、`p5_census_A.py`、`p6_e0_validate.py`、`p7_e1.py`、`p8_e2.py`、`p9_e4.py`、`p9_report.py`、`p10_prereq.py` |
| P10 功率（量測與分析） | 接線對照表 `n6/esp32/README.md`；ESP32-S3-DevKitM-1 讀取程式 `n6/esp32/n6pwr_logger/`；持續負載 `scripts/n6/p10_prereq.py hold`（韌體 MODE_PWRHOLD）；從 flash 開機與排程 `scripts/n6/p10_boot.py`（排程：`check`、`e57_<ds>` 正式 E5–E7、`e57test_<ds>` 功能測試、`gl_<ds>` 閘門長迴圈、`gltest_<ds>` 其功能測試；閘門長迴圈韌體 `n6/fw/app/gl.c`（MODE_GATELOOP）；FSBL `n6/fw/boot/`、排程 `n6/fw/app/sched.c`、格式 `boot_img.h`）；錄製 `scripts/n6/p10_logger.py`（原始檔在 `cache/n6_power/raw/`，不進 git）；分析 `gate_sim/esl/power.py`（電流校正係數 `CAL_K = 1.094`；長迴圈 `gateloop_stats`、`cold_correct`；能量模型 `frame_energy`）、`scripts/n6/p10_power.py`、E5–E7 `scripts/n6/p10_e57.py`（`analyze`；`e7` 能量模型驗證）、閘門長迴圈 `scripts/n6/p10_gl.py` |
| 偵測器匯出與編譯 | `scripts/export_yolov8n_face.py`、`scripts/stedgeai_bench.py`、`scripts/yolo_face_sanity.py`、`scripts/extract_calib_frames.py` |
| 測試 | `tests/`（目前 82 個全過，含 `test_vigil.py`、`test_power.py`、`test_boot_img.py`） |
| 早期 PC 模擬（BlazeFace） | `gate_sim/run.py`、`gate_sim/report.py`、`gate_sim/segment_split.py` 等；說明見 `README.md` |

各結果的重跑指令寫在各階段報告的「重跑」一節：`docs/acceptance/P6_P9.md`、`docs/acceptance/censusA_main.md` 第 11 節、`README.md`。

---

## 6. 不要當主結果引用、或不能公開的東西

| 項目 | 原因 |
|---|---|
| `results/esl/_superseded_single_threshold/` | 單門檻掃描，已被「一次算兩種門檻」的版本取代 |
| `results/esl*/_before_P1/`、`_before_P2/`、`_before_P3/` | P1–P3 重跑前的本機備份，不在 git；內容和重跑後相同或只少欄位 |
| `results/esl*/_tmp_*` | 暫存資料夾 |
| BlazeFace 時期的所有數字（第 1 節第 1–3 列） | 偵測器已換成 YOLOv8n-Face；數字不能和現在的表混用 |
| `results/esl_w16/step2/pareto_*.png`、`step3/ablation.csv` 裡以 C+D* 為主的敘述 | 主方法已改為 census A；正文改用 `results/esl_w16/paper/` |
| `results/failures/`、`cache/n6_flash/`、`data/`、`cache/` | 含人臉或資料集內容，不能公開、不轉散布 |

---

## 7. 還沒做（寫論文前要確認）

| 項目 | 狀態 | 備註 |
|---|---|---|
| 功率與能量（計畫書 P10：E5–E7、閘門能量、每次偵測能量） | 完成（2026-12-27） | 兩個資料集的 E5–E7、閘門與 VIGIL 長迴圈、E7、能量表、能量 Pareto、表 III 每次能量都做完：總報告 `results/n6/E5_E7_power.md`，結論 `docs/acceptance/P10_bench.md`、`P10_gateloop_vw300.md`、`P10_vigil_gateloop.md`、`P10_ami_energy.md`。待使用者決定：能量 Pareto 放哪種能量軸。決定紀錄見計畫書 1.4（2026-12-21、12-22、12-24、12-27） |
| 能量版的主表（整板／扣掉底線兩欄）、能量 Pareto（一張圖兩個子圖）、表 III「每次能量」欄 | 完成（2026-12-27） | `PAPER_TABLES.md` 第 8–11 節與單位成本表；空畫面比例圖維持時間版，不做能量版（2026-12-21 決定） |
| 電池壽命或工作週期推估 | 不做（2026-12-27 使用者決定） | 相機感測器的底線敏感度分析也不做 |
| 對齊分析（P11，選配） | 先不做（2026-12-27 使用者決定，不放正文） | 框過期時 census 觸發的機率 vs 框還準時誤觸發的機率 |
| IoT-J 版結果總表（P12） | 完成（2026-12-27） | `results/n6/N6_RESULTS.md`、`docs/acceptance/P12.md` |
| 框壽命模型放不放論文（討論或補充材料） | 待使用者決定 | 2026-12-28 完成分析（`docs/acceptance/lifetime_model.md`）；事後最佳是全部影片、不分折，BoxCensus 是留出值 |
| PC 成本的跨平台翻轉圖放論文哪裡 | 待使用者決定（之後定） | 2026-12-28 已決定：PC-GPU 主值用快狀態、熱快取不報、PC-GPU 欄不放 VIGIL；N6 census 比對的既有小問題已修（`docs/acceptance/census_ver_fix_prop2.md`） |
| V4 主張 2b 用哪個比法、怎麼寫；論文的 BoxCensus 用主表版還是隔幀版 | 待使用者決定 | V4b：對主表 BoxCensus 4/7 顯著較貴、3/7 持平、0 較便宜（AMI 0.98 持平，C2 不用縮）；對隔幀 BoxCensus 9/9 較貴。扣掉底線能量在 AMI 0.95／0.98 隔幀差分比主表 BoxCensus 省（`docs/acceptance/v3_v4.md`「需要使用者決定的事」） |
| 主張的改寫法（V3-2 加「給定逾時 N」、V3-3、V3-4、V4-2b）與反應額度規則（V4-4 不成立）怎麼寫 | 待使用者決定 | 主張對照表在 `docs/acceptance/v3_v4.md` 最上面 |
| 網格延伸（BoxCensus 的 r、d、K 在主表多頂到最不敏感的邊界；Statues、ORB 也是） | 待使用者決定 | 建議：一條規則套所有方法、先寫事前存檔；不會改變 V4-2b 在 AMI 0.98 的判讀，但 300-VW 0.95、人工標註 −0.05 的主表 BoxCensus 正是角落設定，判讀可能變（`results/esl_w16/v4/V4b.md` §3） |
| V3、V4、V4b 放不放論文、放哪裡 | 待使用者決定 | V3 的報法是「近似誤差」；主張對照表 12 條：成立 7、要改寫法或部分成立 3（V3-2、V3-4、V4-2b）、不成立 1（V4-4）、待定 1（V4-6） |
| 新版推論 6 的窗口怎麼寫（用哪一折的 P\*、必要條件還是充分條件、BoxCensus 上緣的寫法） | 待使用者決定 | V4c（2026-12-30）：建議逐折寫「兩折都在窗口內 44 格贏 36、兩折都不在 23 格贏 0」；資料支持「必要條件」（窗口內 8 格輸，都在下緣旁）；BoxCensus 上緣寫成「m > P\* 時只剩不看的退化設定」，不寫「沒有達標設定」（它的逾時網格 {10, 20, 30} 太粗）。見 `docs/acceptance/v4c_window.md` |
| V1 的數字怎麼用（H、a_or、ORB／kalman 加註） | 已決定（2026-12-30 使用者） | H 用實測好幀比例（AMI 0.95 的 VIGIL 是 15.1）；a_or 用容許版（實際 F1 達標）；記帳表的 kalman、ORB 加註「會更新框，基準和框不動的事後最佳不一樣，只當記帳用」（`v1_ledger.csv` 的 `note` 欄）。見 `docs/acceptance/v1_numbers.md` 第七節 |
| 34 px 版本的 census A 論文表 | 沒做 | 34 px 是補充；`results/esl/ESL_RESULTS.md` 仍以舊的方法清單呈現 |
| 16 px 的合成片段回歸測試 | 沒做 | 只有 34 px 版（`results/esl/regression_synthetic.md`），不進正文 |
| 第二個偵測器（證明不綁定偵測器） | 沒做 | BlazeFace 128 只在早期 PC 實驗用過，沒有上板 |
| 相機模組、DCMIPP 硬體前處理 | 不做（已決定） | 前處理改報 CPU letterbox 參考（E1） |
| Statues、kalman 上板重播 | 不做（已決定） | 每幀時間用 E2 實測單位成本推 |
| ChokePoint（遠處小臉） | 不放正文（已決定） | 結果在 `results/esl_w16/` 的 ChokePoint 部分（補）；論文要寫成限制 |
| 讀取量實測版的總表 | 部分 | 閘門讀取量有 E2 實測；orb_ncc 追蹤幀的讀取量沒有實測 |
| 和 VIGIL（IoT-J 2026）的比較 | 完成（2026-12-14） | `docs/acceptance/vigil_baseline.md`；沒做 VIGIL 的板上重播；VIGIL 閘門每次能量 141.5 µJ（P10，`docs/acceptance/P10_vigil_gateloop.md`） |
| 「硬體免費縮圖」敏感度放不放正文 | 已決定不放（2026-12-14） | 結果留在 `results/esl_w16/vigil/free_downscale.csv`；該情境下 frame_diff 和 census 差不多（AMI 0.98 少 5%） |
| STM32MP2 跨平台 | 第 2 步完成（2026-12-30，停損點 2）：端到端重播 6 段（`docs/acceptance/mp2_step2.md`）。待使用者決定：(1) NPU 閒置後變慢要不要進成本模型；(2) 片段層級結果要不要把 Statues、kalman 放進選段分數重選再重播；(3) orb_ncc 追蹤成本寫成限制；(4) 下一步 | 計畫書 0.4、第 5 節；`docs/acceptance/mp2_step2.md` |

---

## 8. 外部參考與其他

- 競品與參考論文：`references/README.md`（PDF 在 `references/competitors/`、`references/related/`，不進 git）。主要對手 Dat, “Certifiable Worst-Case Detection Latency for Energy-Efficient Frame-Skipping at the Edge,” IEEE IoT-J 2026，DOI 10.1109/JIOT.2026.3740931。
- 公開 repo：https://github.com/BCPH357/MicroGate（`main`）。`data/`、`cache/`、`failures/`、模型檔不在 repo 裡。
- 實驗計畫：`docs/N6_EXPERIMENT_PLAN.md`（第 0 節現況與待決定、第 1 節固定設定與決定紀錄、第 2 節階段表、第 6 節修改紀錄；v4.0 起重新編號）。
- 機器穩定性：這台電腦在高負載多行程 Python 下會隨機當機；所有掃描都用每支影片獨立行程＋自動重試，當機重跑都記在各階段的 log 和報告裡（`results/VERIFY_DETERMINISM.md`、`README.md`「注意：這台機器的穩定性」）。
