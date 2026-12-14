#!/usr/bin/env bash
# VIGIL 對照方法的完整流程（gate_sim/esl/vigil.py）。每一步都會跳過已完成的部分；sweep 在閘門清單改變時要先刪掉舊結果。
set -euo pipefail
cd "$(dirname "$0")/../.."
PY=.venv/Scripts/python.exe
C="-c configs/base.yaml -c configs/esl.yaml -c configs/esl_w16.yaml"
LOG=results/esl_w16/logs
$PY -m gate_sim.esl.vigil $C frames --workers 10 >> $LOG/vigil_frames.log 2>&1
$PY -m gate_sim.esl.vigil $C train >> $LOG/vigil_train.log 2>&1
$PY -m gate_sim.esl.vigil $C scores --workers 8 >> $LOG/vigil_scores.log 2>&1
if [ "${VIGIL_RESWEEP:-0}" = "1" ]; then rm -rf results/esl_w16/vigil/sweep; fi
$PY -m gate_sim.esl.vigil $C sweep --workers 10 >> $LOG/vigil_sweep.log 2>&1
$PY -m gate_sim.esl.vigil $C analyze >> $LOG/vigil_analyze.log 2>&1
echo "vigil pipeline done"
