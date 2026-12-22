# STM32N6 量測韌體（P6–P9）。系統初始化、HAL、NPU runtime 用 ST Edge AI 4.1 的 NPU_Validation 專案檔（從本機 ST 安裝複製到
# cache/n6_build/st41，不進版本庫）；網路檔用 cache/n6_build/gen_deploy/out（部署版編譯，見 scripts/n6/n6_common.py）。
# 閘門（n6/gates）一律 -O2 -mcpu=cortex-m55+nomve+nodsp（純量，不用 Helium／DSP 打包指令）。
# app/ 也用同一組旗標（純量），ST 的檔案照 ST 原本的 -Os、-mcpu=cortex-m55。
ROOT    := $(abspath ../..)
ST41    ?= $(ROOT)/cache/n6_build/st41
NET     ?= $(ROOT)/cache/n6_build/gen_deploy/out
GCC_PATH ?= C:/ST/STM32CubeIDE_2.1.0/STM32CubeIDE/plugins/com.st.stm32cube.ide.mcu.externaltools.gnu-tools-for-stm32.14.3.rel1.win32_1.0.100.202602081740/tools/bin
BUILD   ?= $(ROOT)/cache/n6_build/fw

PRJ   := $(ST41)/Projects/STM32N6570-DK/Applications/NPU_Validation
DRV   := $(ST41)/Projects/STM32N6570-DK/Applications/Drivers
MW    := $(ST41)/Middlewares/ST
ATON  := $(MW)/AI/Npu/ll_aton
BSP   := $(DRV)/BSP
HAL   := $(DRV)/STM32N6xx_HAL_Driver

CC = $(GCC_PATH)/arm-none-eabi-gcc
OBJDUMP = $(GCC_PATH)/arm-none-eabi-objdump
SIZE = $(GCC_PATH)/arm-none-eabi-size

ST_SRC := \
  $(PRJ)/Core/Src/stm32n6xx_it.c $(PRJ)/Core/Src/system_clock_config.c $(PRJ)/Core/Src/misc_toolbox.c $(PRJ)/Core/Src/sysmem.c \
  $(MW)/AI/Misc/Src/syscalls.c \
  $(MW)/AI/Npu/Devices/STM32N6xx/npu_cache.c $(MW)/AI/Npu/Devices/STM32N6xx/mcu_cache.c \
  $(DRV)/CMSIS/Device/ST/STM32N6xx/Source/Templates/system_stm32n6xx_fsbl.c \
  $(addprefix $(HAL)/Src/stm32n6xx_hal,.c _bsec.c _cacheaxi.c _cortex.c _dma.c _dma_ex.c _gpio.c _i2c.c _i2c_ex.c _pwr.c _pwr_ex.c _rcc.c _rcc_ex.c _rif.c _uart.c _xspi.c) \
  $(BSP)/STM32N6570-DK/stm32n6570_discovery.c $(BSP)/STM32N6570-DK/stm32n6570_discovery_xspi.c $(BSP)/STM32N6570-DK/stm32n6570_discovery_bus.c \
  $(BSP)/Components/aps256xx/aps256xx.c $(BSP)/Components/mx66uw1g45g/mx66uw1g45g.c \
  $(addprefix $(ATON)/,ll_aton.c ll_aton_cipher.c ll_aton_dbgtrc.c ll_aton_debug.c ll_aton_lib.c ll_aton_lib_sw_operators.c \
     ll_aton_rt_main.c ll_aton_runtime.c ll_aton_util.c ll_sw_float.c ll_sw_integer.c ecloader.c ll_aton_stai_internal.c) \
  $(NET)/network.c $(NET)/stai_network.c
APP_SRC  := $(wildcard app/*.c)
GATE_SRC := $(addprefix $(ROOT)/n6/gates/,census.c diff16.c statues.c kalman.c lk.c orb_kernels.c policy.c)
ASM_SRC  := $(PRJ)/armgcc/startup_stm32n657xx.s

DEFS := -DSTM32N657xx -DUSE_FULL_LL_DRIVER -DUSER_VECT_TAB_ADDRESS -DVECT_TAB_SRAM \
  -DLL_ATON_PLATFORM=LL_ATON_PLAT_STM32N6 -DLL_ATON_OSAL=LL_ATON_OSAL_BARE_METAL -DLL_ATON_RT_MODE=LL_ATON_RT_ASYNC \
  -DLL_ATON_SW_FALLBACK -DLL_ATON_EB_DBG_INFO -DLL_ATON_DBG_BUFFER_INFO_EXCLUDED=1 \
  -DUSE_STM32N6570_DK -DSTM32N6570_DK_REV=STM32N6570_DK_C01 -DATON_STAI_API
INCS := -I$(DRV)/CMSIS/Core/Include -I$(DRV)/CMSIS/Device/ST/STM32N6xx/Include -I$(DRV)/CMSIS/Device/ST/STM32N6xx/Include/Templates \
  -I$(HAL)/Inc -I$(PRJ)/Core/Inc -I$(ATON) -I$(MW)/AI/Inc -I$(MW)/AI/Npu/Devices/STM32N6xx -I$(MW)/AI/Misc/Inc -I$(MW)/AI/Validation/Inc \
  -I$(BSP)/Components/mx66uw1g45g -I$(BSP)/Components/aps256xx -I$(BSP)/STM32N6570-DK -I$(NET) -I$(ROOT)/n6/gates -Iapp

MCU    := -mcpu=cortex-m55 -mcmse -mthumb -mfpu=auto -mfloat-abi=hard
SCALAR := -mcpu=cortex-m55+nomve+nodsp -mcmse -mthumb -mfloat-abi=hard
CF_ST  := -std=c11 $(MCU) $(DEFS) $(INCS) -Os -g3 -Wall -fdata-sections -ffunction-sections
CF_APP := -std=c11 $(SCALAR) $(DEFS) $(INCS) -O2 -g3 -Wall -Wextra -Wno-unused-parameter -fdata-sections -ffunction-sections -ffp-contract=off -fno-fast-math
CF_GATE := $(CF_APP)
LIBDIR := $(ST41)/Middlewares/ST/AI/Lib/GCC/ARMCortexM55
LDFLAGS := $(MCU) -specs=nano.specs -T$(PRJ)/armgcc/STM32N657xx.ld -L$(LIBDIR) -lc -lm -lnosys -l:NetworkRuntime1210_CM55_GCC.a \
  -Wl,--wrap=malloc -Wl,-Map=$(BUILD)/bench.map,--cref -Wl,--gc-sections -Wl,--print-memory-usage

obj = $(BUILD)/$(1)/$(notdir $(basename $(2))).o
ST_OBJ   := $(foreach s,$(ST_SRC),$(call obj,st,$(s)))
APP_OBJ  := $(foreach s,$(APP_SRC),$(call obj,app,$(s)))
GATE_OBJ := $(foreach s,$(GATE_SRC),$(call obj,gate,$(s)))
ASM_OBJ  := $(foreach s,$(ASM_SRC),$(call obj,asm,$(s)))

all: $(BUILD)/bench.elf $(BUILD)/gates_fw.dis

define rule
$(call obj,$(1),$(2)): $(2) $(wildcard app/*.h) $(wildcard $(NET)/*.h) Makefile
	@mkdir -p $$(dir $$@)
	$(CC) -c $(3) $$< -o $$@
endef
$(foreach s,$(ST_SRC),$(eval $(call rule,st,$(s),$(CF_ST))))
$(foreach s,$(APP_SRC),$(eval $(call rule,app,$(s),$(CF_APP))))
$(foreach s,$(GATE_SRC),$(eval $(call rule,gate,$(s),$(CF_GATE))))
$(foreach s,$(ASM_SRC),$(eval $(call rule,asm,$(s),$(CF_ST) -x assembler-with-cpp)))

$(BUILD)/bench.elf: $(ST_OBJ) $(APP_OBJ) $(GATE_OBJ) $(ASM_OBJ)
	$(CC) $^ $(LDFLAGS) -o $@
	$(SIZE) $@

$(BUILD)/gates_fw.dis: $(GATE_OBJ) $(APP_OBJ)
	$(OBJDUMP) -d $^ > $@

# ---- 從 flash 開機的 FSBL（P10 A5）：開機 ROM 載入到 0x34180400；只初始化 NOR、把量測韌體複製到 AXISRAM1 再跳過去 ----
OBJCOPY = $(GCC_PATH)/arm-none-eabi-objcopy
FSBL_BUILD := $(ROOT)/cache/n6_build/fsbl
FSBL_SRC := boot/fsbl.c $(DRV)/CMSIS/Device/ST/STM32N6xx/Source/Templates/system_stm32n6xx_fsbl.c \
  $(addprefix $(HAL)/Src/stm32n6xx_hal,.c _cortex.c _dma.c _dma_ex.c _gpio.c _pwr.c _pwr_ex.c _rcc.c _rcc_ex.c _xspi.c) \
  $(BSP)/STM32N6570-DK/stm32n6570_discovery_xspi.c $(BSP)/Components/mx66uw1g45g/mx66uw1g45g.c $(BSP)/Components/aps256xx/aps256xx.c
FSBL_DEFS := -DSTM32N657xx -DUSE_FULL_LL_DRIVER -DUSE_STM32N6570_DK -DSTM32N6570_DK_REV=STM32N6570_DK_C01
CF_FSBL := -std=c11 $(MCU) $(FSBL_DEFS) $(INCS) -Os -g3 -Wall -fdata-sections -ffunction-sections
fobj = $(FSBL_BUILD)/$(notdir $(basename $(1))).o
FSBL_OBJ := $(foreach s,$(FSBL_SRC),$(call fobj,$(s)))
define frule
$(call fobj,$(1)): $(1) app/boot_img.h app/bench.h Makefile boot/fsbl.ld
	@mkdir -p $$(dir $$@)
	$(CC) -c $(CF_FSBL) $$< -o $$@
endef
$(foreach s,$(FSBL_SRC),$(eval $(call frule,$(s))))

fsbl: $(FSBL_BUILD)/fsbl.bin
$(FSBL_BUILD)/fsbl.elf: $(FSBL_OBJ) boot/fsbl.ld
	$(CC) $(FSBL_OBJ) $(MCU) -specs=nano.specs -nostartfiles -Tboot/fsbl.ld -Wl,--gc-sections -Wl,-Map=$(FSBL_BUILD)/fsbl.map \
	  -Wl,--print-memory-usage -lc -lnosys -o $@
	$(SIZE) $@
$(FSBL_BUILD)/fsbl.bin: $(FSBL_BUILD)/fsbl.elf
	$(OBJCOPY) -O binary $< $@
$(BUILD)/bench.bin: $(BUILD)/bench.elf
	$(OBJCOPY) -O binary $< $@
appbin: $(BUILD)/bench.bin

.PHONY: all clean fsbl appbin

clean:
	rm -rf $(BUILD)
.PHONY: all clean
