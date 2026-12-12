# census gate：用少數點驗證跳過人臉偵測（PC 離線模擬）

**研究資料索引（做過哪些實驗、資料在哪裡、還缺什麼）：`RESEARCH_INDEX.md`。**

規格見 `pc_feasibility_experiment.md`，結論見 `results/REPORT.md`（MCD）與 `results/DATASET_ITERATION_SUMMARY.md`（300-VW、AMI、ChokePoint）。

## 版本庫裡沒有的東西

- `data/`（資料集）、`cache/`（每幀偵測結果與灰階幀）：授權不允許或未明示允許轉散布、體積大、含人臉影像。取得方式見下方與 `docs/dataset_candidates.md`；快取可用 `gate_sim.run --cache-only` 重建。
- 偵測器模型 `blazeface_front_128_quant_pc_ff_od_widerface.tflite`：從 ST model zoo 取得，路徑設在 `configs/base.yaml` 的 `detector.model_path`。
- `failures/`（失敗案例截圖）：含資料集受試者的臉，不公開；跑 `gate_sim.report` 會在本機重新產生。
- 超過 100 MB 的 `runs.csv`（MCD、300-VW、AMI、ChokePoint）以 `runs.csv.gz` 提交；`gate_sim.aggregate.read_runs` / pandas 可直接讀 `.gz`，或先解壓成同名 `.csv` 再照下面的指令用。

## 環境

```powershell
# Python 3.12（3.14 在多行程下出現直譯器層級的當機，改用 3.12）
uv venv --python 3.12 .venv   # 或任何 3.12 的 python -m venv .venv
.venv\Scripts\python -m pip install numpy "opencv-python<5" scipy pandas matplotlib pyyaml pytest ai-edge-litert
```

## 執行順序

```powershell
.venv\Scripts\python -m pytest -q tests                      # 單元測試
.venv\Scripts\python scripts\make_synthetic.py                # 產生合成片段 data/synthetic（約 1.1 GB）
.venv\Scripts\python -m gate_sim.run --workers 4              # 建偵測快取 + 全部影片 × 方法 × 參數 -> results/runs.csv
.venv\Scripts\python -m gate_sim.run --resume                 # 中途當掉時接著跑（results/parts/ 下已完成的影片不重跑）
.venv\Scripts\python -m gate_sim.run --resume --split         # 當機頻繁時：每個 job 只做 一支影片 × 一組方法 × 一個 fps
.venv\Scripts\python scripts\verify_determinism.py --n 6      # 抽樣在單一行程重算，和平行結果逐欄比對
.venv\Scripts\python scripts\sanity_checks.py                 # 健全性檢查 -> results/SANITY.md
.venv\Scripts\python -m gate_sim.plots                        # 兩張圖
.venv\Scripts\python -m gate_sim.report                       # 報告用表格與失敗案例截圖 -> results/report_tables.md, results/failures/
.venv\Scripts\python scripts\cost_model.py --T_det <ms> --T_verify census_gate=<ms> ...   # 有 N6 實測值後再跑
```

## 其他資料集（2026-12-04 迭代：300-VW、AMI、ChokePoint）

總結：`results/DATASET_ITERATION_SUMMARY.md`；各資料集：`results/<ds>/REPORT.md`；候選清單：`docs/dataset_candidates.md`。

```powershell
# 1) 取得資料（300-VW 由使用者填表下載後解壓到 data/300vw/；AMI、ChokePoint 可直接下載）
.venv/Scripts/python -I scripts/fetch.py <URL> <輸出路徑> ...       # 伺服器不穩時自動重試、續傳
.venv/Scripts/python -I scripts/prepare_chokepoint.py              # ChokePoint：解出最正面的相機到 data/chokepoint/frames/
# 2) 偵測快取 + 人工標註換算（有標註的資料集）
.venv/Scripts/python -m gate_sim.run --datasets vw300 --cache-only --out results/vw300/runs.csv
.venv/Scripts/python scripts/calibrate_gt.py --dataset vw300       # -> cache/.../gt_calib.json、results/vw300/DETECTOR_VS_GT.md
# 3) 參數掃描（含 fixed_skip_E、oracle）
.venv/Scripts/python -m gate_sim.run --datasets vw300 --split --workers 12 --out results/vw300/runs.csv
# 4) 報告（--baseline fixed_best = fixed_skip 與 fixed_skip_E 取較好；--vs gt = 以人工標註為參考答案）
.venv/Scripts/python -m gate_sim.report --dataset vw300 --runs results/vw300/runs.csv --baseline fixed_best --targets 0.8 0.85 0.88 0.9 --primary 0.85
.venv/Scripts/python -m gate_sim.report --dataset vw300 --runs results/vw300/runs.csv --baseline fixed_best --vs gt --targets 0.6 0.62 0.63 0.64 0.65 --primary 0.62
.venv/Scripts/python -m gate_sim.plots --dataset vw300 --runs results/vw300/runs.csv
.venv/Scripts/python scripts/analyze_dataset.py --dataset vw300 --runs results/vw300/runs.csv --target 0.85 --gt_target 0.64
# 5) 跨資料集比較、消融
.venv/Scripts/python scripts/compare_datasets.py --spec mcd_rppg=results/runs.csv+results/mcd_oracle/runs.csv+results/mcd_oracle/runs_fse.csv --spec vw300=results/vw300/runs.csv --spec ami=results/ami/runs.csv --spec chokepoint=results/chokepoint/runs.csv
.venv/Scripts/python -m gate_sim.run -c configs/base.yaml -c configs/ablation_longN.yaml --datasets ami --methods census_gate fixed_skip fixed_skip_E --fps orig --out results/ablation/ami_longN.csv
# 6) census 自己的貢獻：有臉／沒臉片段拆分 + 元件剔除（結果見 results/SEGMENT_SPLIT.md）
.venv/Scripts/python -m gate_sim.segment_split --datasets chokepoint ami vw300 --workers 12                  # 第一輪（規格：沒臉逾時 = N）
.venv/Scripts/python -m gate_sim.segment_split --datasets chokepoint ami vw300 --workers 12 --mode decoupled # 第二輪（沒臉逾時 Ne 獨立）
.venv/Scripts/python -m gate_sim.segment_split --datasets chokepoint ami vw300 --analyze                     # -> results/SEGMENT_SPLIT_TABLES.md、segment_split.png

# 7) 偵測器候選 YOLOv8n-Face 320 vs BlazeFace 128：ST Edge AI Core 4.1 編譯到 STM32N6（沒接板子，時間是編譯器估算）
#    匯出要另一個環境 .venv_export（torch + ultralytics），步驟與結果見 results/stedgeai/README.md
.venv/Scripts/python scripts/extract_calib_frames.py
.venv_export/Scripts/python scripts/export_yolov8n_face.py
.venv/Scripts/python scripts/stedgeai_bench.py
.venv_export/Scripts/python scripts/yolo_face_sanity.py
```

所有參數在 `configs/base.yaml`（實驗）、`configs/synthetic.yaml`（合成片段）、`configs/cost.yaml`（成本估算）。
多個 `-c` 會依序深度合併，後面的覆蓋前面的。

## 注意：這台機器的穩定性

實驗期間 Python 行程在這台電腦上會隨機當機（細節見 results/REPORT.md 第 11 節）。`run.py` 因此改成每個 job 一個獨立行程、當掉自動重跑；
計算是確定性的，可以用 `scripts/verify_determinism.py` 驗證結果。

## 結構

```
gate_sim/
  detectors/blazeface.py   ST model zoo BlazeFace front 128 INT8（N6 上用的模型），解碼照 ST 的 postprocess.py
  cache.py                 每幀跑一次偵測器，存參考框與 128x128 灰階幀（cache/）
  census.py                5x5 census、框邊緣帶狀區域挑點
  methods/                 every_frame / fixed_skip / frame_diff（simple.py）、orb_ncc、kalman、census_gate（含變體 B）
  metrics.py               call_rate、mean_iou、miss_rate、new_face_latency、false_trigger_rate、verify_bytes
  run.py                   參數掃描主程式（多行程、每支影片結果先寫 parts/、worker 當掉自動重試）
  aggregate.py / plots.py / report.py
scripts/  make_synthetic.py、sanity_checks.py、cost_model.py
configs/  base.yaml、synthetic.yaml、cost.yaml
tests/    單元測試
```

## 換成 N6 實際部署的偵測器

在 `gate_sim/detectors/` 加一個類別（介面：`resize(rgb)`、`detect_resized(rgb_in) -> (boxes[n,4] 正規化, scores)`、
`input_bytes`），在 `detectors/__init__.py` 註冊名字，改 `configs/base.yaml` 的 `detector`。快取路徑依偵測器名字分開。
