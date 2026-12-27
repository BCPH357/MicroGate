/* VIGIL 閘門量測韌體主程式（和 n6/fw 的 main.c 相同的系統初始化）。系統初始化照 ST NPU_Validation 的 main.c（時脈 CPU 800 MHz／NPU 1 GHz 超頻、I/D cache、NPU、
 * 外部 PSRAM 與 NOR flash 記憶體映射、RISAF），只拿掉 UART 和驗證協定；量測期間不用 UART。
 *
 * 主機流程（scripts/n6/n6_bench.py）：gdb 載入 → 停在 bench_wait() → restore 命令到 BENCH_IN → 繼續 →
 * 停在 bench_done() → dump BENCH_OUT。
 *
 * P10 功率（2026-12-24）：開機時和 n6/fw 一樣關周邊（periph_off）、初始化階段標記、TIM2、DMA（n6/fw/app/pwr.c），
 * 也能從 flash 開機跑排程（MODE_SCHED，n6/fw/app/sched.c 在 VIGIL_FW 下只派送 MODE_VGATELOOP）。
 */
#include <string.h>

#include "app_config.h"
#include "main.h"
#include "misc_toolbox.h"
#include "bench.h"
#include "vbench.h"
#include "pwr.h"

volatile uint32_t g_stage;      /* 除錯用：目前階段 */

void __attribute__((noinline, used)) bench_wait(void) { __asm volatile("nop"); }
void __attribute__((noinline, used)) bench_done(void) { __asm volatile("nop"); }

static void system_setup(void)
{
    set_vector_table_addr();
    HAL_Init();
    SystemClock_Config_ResetClocks();
    system_init_post();
    SCB_EnableICache();
    SCB_EnableDCache();
    upscale_vddcore_level();
    SystemClock_Config_HSI_overdrive();
    fuse_vddio();
    CLEAR_BIT(SCB->SCR, SCB_SCR_SLEEPDEEP_Msk);
    NPU_Config();

    BSP_XSPI_NOR_Init_t flash;
    BSP_XSPI_RAM_Init(0);
    BSP_XSPI_RAM_EnableMemoryMappedMode(0);
    flash.InterfaceMode = MX66UW1G45G_OPI_MODE;
    flash.TransferRate = MX66UW1G45G_DTR_TRANSFER;
    if (BSP_XSPI_NOR_Init(0, &flash) != BSP_ERROR_NONE)
        __BKPT(0);
    BSP_XSPI_NOR_EnableMemoryMappedMode(0);
    RISAF_Config();
    set_clk_sleep_mode();
}

int main(void)
{
    system_setup();
    periph_off();                         /* LCD、背光關掉（和 n6/fw 相同） */
    prof_init();
    pwr_gpio_init();                      /* 階段標記、TIM2、DMA（MODE_VIGIL 不會用到） */
    tim_init();
    int dma_rc = dma_init();
    g_stage = 1;
    bench_wait();                         /* 主機在這裡寫入命令 */

    bench_cmd_t cmd;
    memcpy(&cmd, BENCH_IN, sizeof(cmd));
    bench_res_t *res = (bench_res_t *)BENCH_OUT;
    memset(res, 0, sizeof(*res));
    res->magic = RES_MAGIC;
    res->mode = cmd.mode;
    res->cpu_hz = HAL_RCC_GetCpuClockFreq();
    uint8_t *out = BENCH_OUT + sizeof(bench_res_t);

    if (cmd.magic != CMD_MAGIC) {
        res->status = 0xBAD0;
    } else {
        g_stage = 2;
        if (vigil_npu_init() != 0) {
            res->status = 0xBAD1;
        } else {
            switch (cmd.mode) {
            case MODE_VIGIL: run_vigil(&cmd, res, out); break;
            case MODE_VGATELOOP: run_vgateloop(&cmd, res, out); break;
            case MODE_SCHED: run_sched(&cmd, res, out); break;   /* 從 flash 開機時 FSBL 寫入這個命令 */
            case MODE_PING: res->status = 1; break;
            default: res->status = 0xBAD2; break;
            }
        }
    }
    res->info[23] = (uint32_t)dma_rc;
    g_stage = 3;
    SCB_CleanDCache();
    bench_done();
    while (1)
        __WFI();
}

void Error_Handler(void)
{
    __BKPT(1);
    while (1) {
    }
}
