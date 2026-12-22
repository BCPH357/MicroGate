/* FSBL（P10 A5）：開機 ROM 把映像載入到 AXISRAM2 0x34180400。程式、資料、bss、堆疊都在這一塊（到 0x34200000）；
 * 資料段 LMA = VMA（映像整塊載入，不用複製）。量測韌體在 AXISRAM1，命令區 BENCH_IN（0x34150000）在這一塊下面，不重疊。 */
ENTRY(Reset_Handler)

MEMORY
{
  FSBL (xrw) : ORIGIN = 0x34180400, LENGTH = 0x7FC00
}

_estack = ORIGIN(FSBL) + LENGTH(FSBL);
_sstack = _estack - 0x4000;

SECTIONS
{
  .isr_vector : { . = ALIGN(4); KEEP(*(.isr_vector)) . = ALIGN(4); } >FSBL
  .text : { . = ALIGN(4); *(.text) *(.text*) *(.rodata) *(.rodata*) KEEP(*(.init)) KEEP(*(.fini)) . = ALIGN(4); } >FSBL
  .gnu.sgstubs : { . = ALIGN(32); *(.gnu.sgstubs*) . = ALIGN(32); } >FSBL
  .ARM.exidx : { *(.ARM.exidx*) } >FSBL
  .data : { . = ALIGN(4); _sdata = .; *(.data) *(.data*) . = ALIGN(4); _edata = .; } >FSBL
  _sidata = LOADADDR(.data);
  .bss (NOLOAD) : { . = ALIGN(4); _sbss = .; *(.bss) *(.bss*) *(COMMON) . = ALIGN(4); _ebss = .; } >FSBL
  _end = .;
  end = .;
  ASSERT(_ebss <= _sstack, "FSBL 太大，撞到堆疊")
}
