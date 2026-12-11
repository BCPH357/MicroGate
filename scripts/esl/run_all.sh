#!/usr/bin/env bash
# ESL 實驗完整流程（Git Bash）。每一步都可重跑：已完成的影片會跳過；當機重跑的紀錄在 log 裡以「!!」開頭。
# 兩種最小評估框寬：34 px（0c 推導，results/esl）與 16 px（0c 補充的召回率分析，results/esl_w16）。
# 主掃描一次算完兩種門檻；其餘分析各自用自己的設定檔跑。
set -euo pipefail
cd "$(dirname "$0")/../.."
PY=.venv/Scripts/python.exe
C="-c configs/base.yaml -c configs/esl.yaml"            # 34 px
C16="$C -c configs/esl_w16.yaml"                         # 16 px
L=results/esl/logs
L16=results/esl_w16/logs
mkdir -p $L $L16

# 前處理和量化校正一致（需要 ultralytics → .venv_export）
.venv_export/Scripts/python.exe scripts/esl/verify_letterbox.py > $L/verify_letterbox.log 2>/dev/null
# 0a 偵測快取（YOLO INT8 每幀）
$PY -m gate_sim.esl.cache $C --workers 16 >> $L/0a_cache.log 2>&1
# 0b–0d 標註換算、最小臉、沒標到的臉（34 px）
$PY -m gate_sim.esl.gt_prep $C --datasets chokepoint > $L/0bcd_gt_prep_chokepoint.log 2>&1
$PY -m gate_sim.esl.gt_prep $C --datasets vw300 > $L/0bcd_gt_prep_vw300.log 2>&1
# 0c 補充：召回率 vs 臉大小 → 第二個門檻 16 px
$PY -m gate_sim.esl.size_recall $C > $L/0c_size_recall.log 2>&1
# 0d（16 px）：沿用 0b 係數，只重算不評估區域（ignore_w16.npz）
$PY -m gate_sim.esl.gt_prep $C16 --datasets chokepoint vw300 > $L16/0bcd_gt_prep.log 2>&1
# 引擎和原始逐幀實作一致
$PY -m pytest tests/test_esl.py -q > $L/test_esl.log 2>&1
# 步驟 2 主掃描（main、orb、T＝frame_diff / Statues 逾時版；34 px 與 16 px 一次算完）
$PY -m gate_sim.esl.sweep $C --workers 14 >> $L/2_sweep.log 2>&1

for V in 34 16; do
  if [ $V = 34 ]; then CC=$C; LL=$L; else CC=$C16; LL=$L16; fi
  # census v2：訓練折挑出的 C+D* 當基底 → k/W/N_f 掃描
  $PY -m gate_sim.esl.analyze $CC bases > $LL/2_bases.log 2>&1
  $PY -m gate_sim.esl.stage_c $CC v2 --workers 12 >> $LL/2_v2.log 2>&1
  # 留出折表、Pareto、敏感度、消融
  $PY -m gate_sim.esl.analyze $CC final > $LL/2_final.log 2>&1
  $PY -m gate_sim.esl.check_bounds $CC > $LL/P1_check_bounds.log 2>&1
  # 步驟 4 新臉延遲
  $PY -m gate_sim.esl.stage_c $CC latency --workers 12 >> $LL/4_latency.log 2>&1
  $PY -m gate_sim.esl.stage_c $CC latency_summary > $LL/4_latency_summary.log 2>&1
  # orb_ncc 每幀運算量（N6 成本估計用；留出折挑出的設定）
  $PY -m gate_sim.esl.orb_ops $CC run --workers 12 >> $LL/orb_ops.log 2>&1
  $PY -m gate_sim.esl.orb_ops $CC summary > $LL/orb_ops_summary.log 2>&1
done

# 合成片段回歸測試（不進主文；34 px 版本的設定）
$PY -m gate_sim.esl.cache $C --datasets synthetic --workers 8 >> $L/0a_cache_synthetic.log 2>&1
$PY scripts/esl/synthetic_regression.py $C > $L/synthetic_regression.log 2>&1
# 報告
$PY -m gate_sim.esl.report $C > $L/report.log 2>&1
$PY -m gate_sim.esl.report $C16 > $L16/report.log 2>&1
