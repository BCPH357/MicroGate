# n6_face：STM32N6 上的人臉偵測跳幀（census gate）

目標是投 IEEE Internet of Things Journal。主方法 **census A**：有臉時只比對框邊少數點的 census 碼，判斷舊框還準不準；不準才重跑人臉偵測器（YOLOv8n-Face 320 INT8，跑在 STM32N6570-DK 的 NPU）。沒臉時每 Ne 幀定期呼叫。和固定間隔、frame_diff、Statues、kalman、orb_ncc、VIGIL 比，比較的是「同品質下 N6 板上的每幀時間」。

## 開始工作前先讀
- `docs/N6_EXPERIMENT_PLAN.md` 第 0 節（現況、下一步、等使用者決定的事）和第 1 節（不能改的設定與決定紀錄）。
- `RESEARCH_INDEX.md`：做過哪些實驗、結果檔在哪裡、還缺什麼（第 0、7 節最常用）。
- 最新的結論文件：`docs/acceptance/` 裡日期最新的那份。
- `README.md` 大部分是早期 BlazeFace 階段的內容，不代表現況。

## 和使用者的工作方式
- 用繁體中文回覆。
- 使用者一個階段一個階段驗收。做完交一份 md 結論到 `docs/acceptance/`，內容：做了什麼、結果、和計畫的差異、自己修掉的小問題、當機重跑紀錄、需要使用者決定的事。
- 使用者說「中間不用停」時，只有大問題（方法學、公平性、會改變結論的事）才停下來問；小問題自己修，寫進結論。
- 實驗設計要能經得起 IoT-J 審稿人的公平性檢查：可以挑對 census 有利的「比較軸」（每幀成本、不需訓練、跨資料集），但不削弱對照方法本身。
- 只在使用者要求時 commit／push（`origin main`）。提交前檢查沒有大於 20 MB 的檔案、沒有人臉影像或資料集內容。

## 研究規則（不能違反）
- 參數、門檻只在訓練折挑，報留出折；不在測試資料上調參。學習式方法的門檻要在驗證集挑，不能在它自己的訓練影片上挑。
- 清單外的實驗不要跑；要加實驗或改設定，先問使用者。
- 不寫沒跑出來的數字；每個數字都要能追到來源檔。
- 不改偵測器的權重、架構、門檻（conf 0.5、NMS IoU 0.5）。
- 不用 PC 執行時間推論 N6 的時間。N6 成本一律用板上實測的單位成本（`gate_sim/esl/n6cost.py`）。
- 閘門 C 程式一律純量：`-O2 -mcpu=cortex-m55+nomve+nodsp`，改完要反組譯確認 0 道 Helium／DSP 打包 SIMD 指令。
- 固定設定（細節見計畫書 1.1、1.4）：
  - 資料集只用 AMI、300-VW，ChokePoint 不放論文。
  - 最小評估框寬 16 px（`configs/esl_w16.yaml`）。
  - 結構上限 N ≤ 30 且 Ne ≤ 30，也就是最長不呼叫 ≤ 29（R = 30）。
  - 所有方法沿用舊框，框不動、信心值不衰減。
- 當機重跑要留紀錄（log 和報告都要寫）。
- 新增或重跑實驗後，要更新 `RESEARCH_INDEX.md`（第 1、2、3、7 節）和計畫書第 0 節。
  - 板上量測這類分很多次跑的，每跑完（或開跑）一次就更新，不等整個階段做完；使用者寫論文時靠這個檔找實驗材料。
  - 只放在 `cache/` 的關鍵資料（排程表、錄製設定的 json 等）要複製到 `results/`，索引裡寫 `results/` 的路徑。

## 資料與隱私
- repo 是公開的（github.com/BCPH357/MicroGate）。以下不進 git：
  - `data/`、`cache/`、`failures/`：含人臉、資料集授權不允許轉散布；
  - 所有 `models/` 資料夾：模型與閘門權重；
  - `references/**/*.pdf`：論文版權。
- 不自行下載需要授權的資料集；要用新的公開資料集或本機影片前先問。

## 環境與常用指令（Windows；Git Bash 與 PowerShell 都可用）
- Python：`.venv/Scripts/python.exe`（3.12）。PyTorch 是 CUDA 版（GPU 是 RTX 5070 Ti）；另有 onnxruntime、onnx、OpenCV。
  - GPU 版 ONNX Runtime 另外裝在 `.venv_gpu/`（只有 onnxruntime-gpu、numpy、scipy；和 CPU 版不能裝在同一個 venv），給 `scripts/pc/pc_onnx_time.py` 用。
- 設定檔依序疊加：`-c configs/base.yaml -c configs/esl.yaml -c configs/esl_w16.yaml`（下面用 `$C` 代表）。
- 測試：`.venv/Scripts/python.exe -m pytest -q tests`（目前 82 個）。
  - C 閘門對照用的 DLL 要先編：`PATH="/c/msys64/mingw64/bin:$PATH" bash n6/host/build.sh`；這個腳本也會交叉編譯並檢查 SIMD。
- 論文表格與圖：`.venv/Scripts/python.exe -m gate_sim.esl.paper $C tables` → `results/esl_w16/paper/PAPER_TABLES.md`。
- VIGIL 對照方法全流程：`bash scripts/esl/run_vigil.sh`；閘門清單改了要加 `VIGIL_RESWEEP=1`。
- ESL 主流程（快取 → 掃描 → 分析）：`scripts/esl/run_all.sh`。主結果在 `results/esl_w16/`（16 px）；`results/esl/` 是 34 px，只當補充。
- 板子相關（`n6/`、`scripts/n6/`）：細節在 `.claude/rules/n6-board.md`，碰到那些檔案時會自動載入。

## 這台機器的坑
- 高負載的多行程 Python 會隨機當機（0xC0000005、0xC0000409）。
  - 多行程一律用 `gate_sim.run.run_isolated`：每個工作一個行程，當掉會自動重試。
  - 不要用一般的 `multiprocessing.Pool`。
- onnxruntime 同時開很多個 session 時，要設 `SessionOptions.enable_cpu_mem_arena = False`。不然每個 session 都有自己的記憶體池而且不釋放，單一行程可以吃到 10 GB 以上。
- Windows 上 `np.load()` 讀 `.npz` 要用 `with` 關檔；沒關的話，之後用 `os.replace` 覆寫同一個檔會出 PermissionError。
- 系統預設編碼是 cp950：
  - 印中文要 `PYTHONIOENCODING=utf-8`；
  - 用 `python -I` 時這個環境變數無效，要在腳本裡寫 `sys.stdout.reconfigure(encoding="utf-8")`。
- 長時間的工作用背景執行，log 寫到 `results/esl_w16/logs/`。
