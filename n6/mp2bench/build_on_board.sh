#!/bin/sh
# MP2 板上原生編譯（STM32MP257F-DK，OpenSTLinux，gcc 13.4）：閘門計時程式 gate_bench、偵測器 D 計時程式 d_bench、
# VIGIL 模型計時 vigil_bench、第 2 步端到端重播 replay（2026-12-30 加；policy.c、orbroi.c 另編目的檔）。
# 由 PC 端 scripts/mp2/mp2_board.py 把 n6/gates、n6/fw/app/orbroi.*、n6/mp2bench 和 ONNX Runtime 1.19.2 的 C API 標頭檔
# 複製到板上 /root/mp2/src 後執行：  cd /root/mp2/src && sh mp2bench/build_on_board.sh
# 純量：-mcpu=cortex-a35+nosimd（關掉 Advanced SIMD，浮點照用；對應 N6 的 +nomve+nodsp）＋關自動向量化，浮點不合併乘加。
# 編完反組譯閘門的目的檔（和 gate_bench.o 裡 orbroi 的函式、d_bench 的 C 前後處理），數 NEON 向量指令 → build/mp2_simd_check.txt。
set -eu
cd "$(dirname "$0")"
mkdir -p build
CC=aarch64-ostl-linux-gcc
OD=aarch64-ostl-linux-objdump
G=../gates
CF="-O2 -std=gnu11 -D_GNU_SOURCE -Wall -Wextra -Wno-unused-parameter -mcpu=cortex-a35+nosimd -fno-tree-vectorize -fno-tree-slp-vectorize -ffp-contract=off -fno-fast-math"
INC="-I$G -I../app -include mp2_shim.h"
OBJS=""
for f in census diff16 statues kalman lk orb_kernels vigil_gate policy; do
  $CC $CF $INC -c $G/$f.c -o build/$f.o
  OBJS="$OBJS build/$f.o"
done
$CC $CF $INC -c gate_bench.c -o build/gate_bench.o          # 含 n6/fw/app/orbroi.c
$CC -o build/gate_bench build/gate_bench.o $OBJS -lm
$CC $CF -I$G -I../ort -c post_f.c -o build/post_f.o
$CC $CF -I$G -I../ort -c d_bench.c -o build/d_bench.o
$CC -o build/d_bench build/d_bench.o build/post_f.o /usr/lib/libonnxruntime.so.1 -lm
$CC $CF -I$G -I../ort -c vigil_bench.c -o build/vigil_bench.o
$CC -o build/vigil_bench build/vigil_bench.o build/vigil_gate.o /usr/lib/libonnxruntime.so.1 -lm
$CC $CF $INC -c ../app/orbroi.c -o build/orbroi.o
$CC $CF $INC -I../ort -c replay.c -o build/replay.o
$CC -o build/replay build/replay.o build/orbroi.o build/post_f.o $OBJS /usr/lib/libonnxruntime.so.1 -lm
{
  $CC --version | head -1
  echo "flags: $CF"
  echo "sources: n6/gates/{census,diff16,statues,kalman,lk,orb_kernels,vigil_gate,policy}.c + n6/fw/app/orbroi.c（RGB 版）; d_bench: post_f.c + d_bench.c 的 C 前後處理; vigil_bench.c 的輸入轉換; replay.c（重播的閘門串接、輸入轉換）"
} > build/mp2_compiler.txt
# 反組譯：閘門目的檔＋gate_bench.o 裡 orbroi 的函式＋post_f.o＋d_bench.o（d_bench 的輸入轉換迴圈）
$OD -d --no-show-raw-insn $OBJS build/post_f.o build/d_bench.o build/vigil_bench.o build/orbroi.o build/replay.o > build/gates_a35.dis
$OD -d --no-show-raw-insn build/gate_bench.o | awk '/^[0-9a-f]+ <(orbroi_|roi_luma|build|orb_lite|ncc_box|median|clampi)/{p=1} /^[0-9a-f]+ <(pc_|main|pass_|calibrate|est_ghz|efficiency_class|get_boxes|xread|read_input|flush|us|tsc)/{p=0} p' >> build/gates_a35.dis
# NEON 向量指令：運算元帶向量排列（v0.16b、v1.4s …）；另數 q 暫存器的載入／存放（128 位元搬移，不是運算）
NI=$(grep -E -c '^\s+[0-9a-f]+:\s' build/gates_a35.dis || true)
NV=$(grep -E -c '\bv[0-9]+\.(8b|16b|4h|8h|2s|4s|1d|2d|b|h|s|d)\b' build/gates_a35.dis || true)
NQ=$(grep -E -c '\b(ldr|str|ldp|stp|ldur|stur)\s+q[0-9]+' build/gates_a35.dis || true)
{
  cat build/mp2_compiler.txt
  echo "反組譯指令數：$NI"
  echo "NEON 向量指令（運算元帶向量排列）：$NV"
  grep -E '\bv[0-9]+\.(8b|16b|4h|8h|2s|4s|1d|2d|b|h|s|d)\b' build/gates_a35.dis | head -20 || true
  echo "參考：q 暫存器載入／存放（128 位元搬移）：$NQ"
} > build/mp2_simd_check.txt
cat build/mp2_simd_check.txt
echo built
