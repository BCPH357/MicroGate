#!/usr/bin/env bash
# 2026-12-09 使用者要求的順序：先把 16 px 從 census v2 跑到報告，接著不停直接續跑 34 px 剩下的步驟。
# （主掃描已經一次算完兩種門檻；34 px 的 census v2 與留出折表格已完成，新臉延遲做到一半，已存的影片會跳過。）
set -uo pipefail
cd "$(dirname "$0")/../.."
PY=.venv/Scripts/python.exe
export PYTHONIOENCODING=utf-8
C="-c configs/base.yaml -c configs/esl.yaml"
C16="$C -c configs/esl_w16.yaml"
L=results/esl/logs
L16=results/esl_w16/logs
mkdir -p $L16
step() { echo "[$(date +%T)] $1"; }
fail() { echo "[$(date +%T)] FAILED: $1"; exit 1; }

# ---- 16 px ----
step "16px bases";          $PY -m gate_sim.esl.analyze $C16 bases > $L16/2_bases.log 2>&1 || fail "16px bases"
step "16px v2";             $PY -m gate_sim.esl.stage_c $C16 v2 --workers 12 >> $L16/2_v2.log 2>&1 || fail "16px v2"
step "16px final";          $PY -m gate_sim.esl.analyze $C16 final > $L16/2_final.log 2>&1 || fail "16px final"
step "16px latency";        $PY -m gate_sim.esl.stage_c $C16 latency --workers 12 >> $L16/4_latency.log 2>&1 || fail "16px latency"
$PY -m gate_sim.esl.stage_c $C16 latency_summary > $L16/4_latency_summary.log 2>&1 || fail "16px latency_summary"
step "16px orb_ops";        $PY -m gate_sim.esl.orb_ops $C16 run --workers 12 >> $L16/orb_ops.log 2>&1 || fail "16px orb_ops"
$PY -m gate_sim.esl.orb_ops $C16 summary > $L16/orb_ops_summary.log 2>&1 || fail "16px orb_ops summary"
step "16px report";         $PY -m gate_sim.esl.report $C16 > $L16/report.log 2>&1 || fail "16px report"
step "REPORT16 DONE"

# ---- 34 px（續跑）----
step "34px latency (resume)"; $PY -m gate_sim.esl.stage_c $C latency --workers 12 >> $L/4_latency.log 2>&1 || fail "34px latency"
$PY -m gate_sim.esl.stage_c $C latency_summary > $L/4_latency_summary.log 2>&1 || fail "34px latency_summary"
step "34px orb_ops";        $PY -m gate_sim.esl.orb_ops $C run --workers 12 >> $L/orb_ops.log 2>&1 || fail "34px orb_ops"
$PY -m gate_sim.esl.orb_ops $C summary > $L/orb_ops_summary.log 2>&1 || fail "34px orb_ops summary"
step "34px synthetic";      $PY scripts/esl/synthetic_regression.py $C > $L/synthetic_regression.log 2>&1 || fail "34px synthetic"
step "34px report";         $PY -m gate_sim.esl.report $C > $L/report.log 2>&1 || fail "34px report"
# 16 px 報告再產生一次，讓「當機重跑紀錄」包含 34 px 續跑期間的 log
$PY -m gate_sim.esl.report $C16 > $L16/report.log 2>&1 || fail "16px report (refresh)"
step "ALL DONE"
