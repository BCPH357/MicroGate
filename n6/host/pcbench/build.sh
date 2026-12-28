#!/usr/bin/env bash
# PC 閘門計時程式（MSYS2 mingw64 gcc）。閘門原始碼和 N6 同一份（RGB 版，每像素 3 B，和板上相同）。
# 純量：關掉自動向量化（-fno-tree-vectorize -fno-tree-slp-vectorize），浮點不合併乘加（和 N6／PC 對照 DLL 一致）。
# 編完反組譯閘門的目的檔，檢查 x86 打包 SIMD 運算指令（SSE／AVX 的 packed 整數與浮點運算）→ build/pc_simd_check.txt。
#   PATH="/c/msys64/mingw64/bin:$PATH" bash n6/host/pcbench/build.sh
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p build
G=../../gates
CF="-O2 -std=gnu11 -Wall -Wextra -Wno-unused-parameter -fno-tree-vectorize -fno-tree-slp-vectorize -ffp-contract=off -fno-fast-math"
INC="-I$G -I../../fw/app -include pc_shim.h"
OBJS=""
for f in census diff16 statues kalman lk orb_kernels vigil_gate; do
  gcc $CF $INC -c $G/$f.c -o build/$f.o
  OBJS="$OBJS build/$f.o"
done
gcc $CF $INC -D_WIN32_WINNT=0x0A00 -c pc_bench.c -o build/pc_bench.o          # 含 n6/fw/app/orbroi.c
gcc -o build/pc_bench.exe build/pc_bench.o $OBJS -lm
{
  gcc --version | head -1
  echo "flags: $CF"
  echo "sources: n6/gates/{census,diff16,statues,kalman,lk,orb_kernels,vigil_gate}.c + n6/fw/app/orbroi.c（RGB 版）"
} > build/pc_compiler.txt
# 反組譯：閘門目的檔＋pc_bench.o 裡 orbroi 的函式（pc_bench.o 的其他函式是計時程式本身，不檢查）
objdump -d --no-show-raw-insn $OBJS > build/gates_x86.dis
objdump -d --no-show-raw-insn build/pc_bench.o | awk '/^[0-9a-f]+ <(orbroi_|roi_luma|build|orb_lite|ncc_box|median|clampi)/{p=1} /^[0-9a-f]+ <(pc_|main|pass_|calibrate|est_ghz|efficiency_class|get_boxes|xread|read_input|flush|us|tsc)/{p=0} p' >> build/gates_x86.dis
# packed 運算：整數 p*（paddb、pmaddwd、psadbw、pcmpeqb …，不含 pxor 清零與 pmovmskb 以外的搬移）、浮點 *ps／*pd（不含 movaps 等搬移）
PAT='\b(padd|psub|pmul|pmadd|psad|pavg|pcmp|pmin|pmax|pabs|pshuf|punpck|pack|psll|psrl|psra|pand|por|phadd|pmovzx|pmovsx|pblend|palignr)[a-z]*\b|\b(add|sub|mul|div|sqrt|max|min|rcp|rsqrt|cmp|hadd|dp|round|blend|shuf|unpck)(ps|pd)\b|\bcvt[a-z]*p[sdq]2|\bvp|\bv(add|sub|mul|div|fmadd)p'
N=$(grep -E -c "$PAT" build/gates_x86.dis || true)
NI=$(grep -E -c '^\s+[0-9a-f]+:\s' build/gates_x86.dis || true)
{
  cat build/pc_compiler.txt
  echo "反組譯指令數：$NI"
  echo "packed SIMD 運算指令：$N"
  grep -E "$PAT" build/gates_x86.dis | head -40 || true
  echo "--- 參考：packed 搬移／清零（movdqa/movdqu/movaps/movups/pxor 等，不是運算）"
  grep -E -c '\b(movdq[au]|movap[sd]|movup[sd]|pxor|xorp[sd]|andp[sd]|andnp[sd]|orp[sd])\b' build/gates_x86.dis || true
} > build/pc_simd_check.txt
cat build/pc_simd_check.txt | head -12
echo built
