#!/usr/bin/env bash
# PC 對照測試用的閘門函式庫（MSYS2 mingw64 gcc）。浮點不合併乘加（-ffp-contract=off），和 Python／板上一致。
# 另外用板上的旗標交叉編譯一次（只編譯、反組譯檢查沒有 Helium／DSP 打包指令），結果寫到 n6/host/build/xcheck.txt。
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p build
SRC="../gates/census.c ../gates/diff16.c ../gates/statues.c ../gates/kalman.c ../gates/lk.c ../gates/orb_kernels.c ../gates/policy.c ../gates/vigil_gate.c host_api.c"
CF="-O2 -std=c11 -Wall -Wextra -Wno-unused-parameter -ffp-contract=off -fno-fast-math -shared"
gcc $CF -DGATE_Y8 -o build/gates_y8.dll $SRC -lm
gcc $CF -o build/gates_rgb.dll $SRC -lm
gcc --version | head -1 > build/host_compiler.txt

ARM=$(ls -d /c/ST/STM32CubeIDE_*/STM32CubeIDE/plugins/com.st.stm32cube.ide.mcu.externaltools.gnu-tools-for-stm32.*win32*/tools/bin 2>/dev/null | head -1)
if [ -n "$ARM" ]; then
  XCF="-O2 -std=c11 -mcpu=cortex-m55+nomve+nodsp -mthumb -mfloat-abi=hard -ffp-contract=off -fno-fast-math -Wall -Wextra -Wno-unused-parameter"
  : > build/xcheck.txt
  "$ARM/arm-none-eabi-gcc" --version | head -1 >> build/xcheck.txt
  for f in census diff16 statues kalman lk orb_kernels policy vigil_gate; do
    "$ARM/arm-none-eabi-gcc" $XCF -c ../gates/$f.c -o build/$f.arm.o
  done
  "$ARM/arm-none-eabi-objdump" -d build/*.arm.o > build/gates_arm.dis
  # Helium（MVE）與 DSP 打包 SIMD 指令：q 暫存器、v*.i8/i16/i32/s8/u8、vctp、vldrb/vstrb、wls/dls 迴圈本身不是 SIMD（不列入）
  PAT='\bq[0-7]\b|vctp|vldr[bhw]\.|vstr[bhw]\.|\.i8\b|\.s8\b|\.u8\b|\bsadd8|\buadd8|\bssub8|\busub8|\busad8|\busada8|\bsadd16|\buadd16|\bssub16|\busub16|\bsmlad|\bsmuad|\bqadd8|\bqsub8|\bsel\b|\bsxtb16|\buxtb16|\bpkhbt|\bpkhtb'
  n=$(grep -E -c "$PAT" build/gates_arm.dis || true)
  echo "flags: $XCF" >> build/xcheck.txt
  echo "SIMD/packed instructions found: $n" >> build/xcheck.txt
  grep -E "$PAT" build/gates_arm.dis | head -20 >> build/xcheck.txt || true
  cat build/xcheck.txt
fi
echo built
