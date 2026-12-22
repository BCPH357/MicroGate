/* 從 flash 開機的第一段（FSBL，P10 A5，2026-12-22）。
 *
 * 開機 ROM（BOOT0 = BOOT1 = 0）把這支程式從 NOR flash 0x70000000 載入 AXISRAM2 0x34180400 執行。它只做：
 *   1. 時脈切回 HSI、PLL 關掉（開機 ROM 可能留下的設定），XSPI2 核心時脈用 HCLK；
 *   2. 初始化 NOR（octal DTR）、記憶體映射；
 *   3. 把量測韌體映像（0x70040000）複製到 AXISRAM1 0x34000000，檢查 CRC；
 *   4. 在 BENCH_IN 寫入 MODE_SCHED 命令，關掉 XSPI2、SysTick、所有中斷，跳到量測韌體的 Reset_Handler。
 * 量測韌體自己的 SystemInit／system_setup 會重設 XSPI2、時脈，和除錯器模式一樣從頭初始化。
 *
 * 階段標記線（PE9／PE10／PE13）：FSBL 執行期間是碼 6，跳走前改回 0。
 * 失敗時碼 6 和錯誤碼交替（各約 0.5 s）：1 = NOR 初始化、2 = 記憶體映射、3 = 映像表頭、4 = 映像 CRC。
 * 不碰 OTP 熔絲（ST 範本的 OTP_Config 沒有搬過來）。 */
#include <string.h>
#include "stm32n6xx_hal.h"
#include "stm32n6570_discovery_xspi.h"
#include "bench.h"
#include "boot_img.h"

extern uint32_t _estack, _sstack, _sbss, _ebss;
void Reset_Handler(void);
void fsbl_start(void);
static void fault(void) { while (1) {} }
void SysTick_Handler(void) { HAL_IncTick(); }

typedef void (*vec_t)(void);
__attribute__((section(".isr_vector"), used)) const vec_t g_pfnVectors[16] = {
    (vec_t)(&_estack), Reset_Handler, fault, fault, fault, fault, fault, fault,
    0, 0, 0, fault, fault, 0, fault, SysTick_Handler,
};

/* 開機 ROM 不一定照向量表設 MSP：自己設，MSPLIM 先清 0 再設 */
__attribute__((naked, noreturn)) void Reset_Handler(void)
{
    __asm volatile(
        "movs r0, #0       \n"
        "msr  msplim, r0   \n"
        "ldr  r0, =_estack \n"
        "msr  msp, r0      \n"
        "ldr  r0, =_sstack \n"
        "msr  msplim, r0   \n"
        "b    fsbl_start   \n");
}

#define PH_PINS (GPIO_PIN_9 | GPIO_PIN_10 | GPIO_PIN_13)
static void code(uint32_t c)
{
    uint32_t set = ((c & 1u) ? GPIO_PIN_9 : 0u) | ((c & 2u) ? GPIO_PIN_10 : 0u) | ((c & 4u) ? GPIO_PIN_13 : 0u);
    GPIOE->BSRR = set | ((PH_PINS & ~set) << 16);
}

static void spin(uint32_t n)
{
    for (volatile uint32_t i = 0; i < n; i++) {
    }
}

static __attribute__((noreturn)) void fail(uint32_t err)
{
    while (1) {
        code(6);
        spin(4000000u);
        code(err);
        spin(4000000u);
    }
}

static void clocks_to_hsi(void)
{
    RCC_ClkInitTypeDef clk = {0};
    RCC_OscInitTypeDef osc = {0};
    __HAL_RCC_XSPI1_CLK_DISABLE();
    __HAL_RCC_XSPI2_CLK_DISABLE();
    clk.ClockType = RCC_CLOCKTYPE_CPUCLK | RCC_CLOCKTYPE_SYSCLK | RCC_CLOCKTYPE_HCLK | RCC_CLOCKTYPE_PCLK1 | RCC_CLOCKTYPE_PCLK2 |
                    RCC_CLOCKTYPE_PCLK4 | RCC_CLOCKTYPE_PCLK5;
    clk.CPUCLKSource = RCC_CPUCLKSOURCE_HSI;
    clk.SYSCLKSource = RCC_SYSCLKSOURCE_HSI;
    clk.AHBCLKDivider = RCC_HCLK_DIV2;
    clk.APB1CLKDivider = RCC_APB1_DIV1;
    clk.APB2CLKDivider = RCC_APB2_DIV1;
    clk.APB4CLKDivider = RCC_APB4_DIV1;
    clk.APB5CLKDivider = RCC_APB5_DIV1;
    if (HAL_RCC_ClockConfig(&clk) != HAL_OK)
        fault();
    osc.OscillatorType = RCC_OSCILLATORTYPE_HSI;
    osc.HSIState = RCC_HSI_ON;
    osc.HSIDiv = RCC_HSI_DIV1;
    osc.HSICalibrationValue = RCC_HSICALIBRATION_DEFAULT;
    osc.PLL1.PLLState = RCC_PLL_OFF;
    osc.PLL2.PLLState = RCC_PLL_OFF;
    osc.PLL3.PLLState = RCC_PLL_OFF;
    osc.PLL4.PLLState = RCC_PLL_OFF;
    if (HAL_RCC_OscConfig(&osc) != HAL_OK)
        fault();
    /* XSPI2 核心時脈：照 ST 範本用 IC3（PLL1 分頻）。用 HCLK 時 XSPI2 一直忙碌、逾時（2026-12-22 板上試過）。
     * PLL1 = HSI 64 MHz / 4 × 50 = 800 MHz，IC3 = 800 / 16 = 50 MHz（保守；BSP 再用預除 4 → 12.5 MHz 初始化，之後 50 MHz） */
    osc.OscillatorType = RCC_OSCILLATORTYPE_NONE;
    osc.PLL1.PLLState = RCC_PLL_ON;
    osc.PLL1.PLLSource = RCC_PLLSOURCE_HSI;
    osc.PLL1.PLLM = 4;
    osc.PLL1.PLLN = 50;
    osc.PLL1.PLLFractional = 0;
    osc.PLL1.PLLP1 = 1;
    osc.PLL1.PLLP2 = 1;
    osc.PLL2.PLLState = RCC_PLL_NONE;
    osc.PLL3.PLLState = RCC_PLL_NONE;
    osc.PLL4.PLLState = RCC_PLL_NONE;
    if (HAL_RCC_OscConfig(&osc) != HAL_OK)
        fault();
    RCC_PeriphCLKInitTypeDef pc = {0};
    pc.PeriphClockSelection = RCC_PERIPHCLK_XSPI2;
    pc.Xspi2ClockSelection = RCC_XSPI2CLKSOURCE_IC3;
    pc.ICSelection[RCC_IC3].ClockSelection = RCC_ICCLKSOURCE_PLL1;
    pc.ICSelection[RCC_IC3].ClockDivider = 16;
    if (HAL_RCCEx_PeriphCLKConfig(&pc) != HAL_OK)
        fault();
}

static __attribute__((noreturn)) void jump(uint32_t base)
{
    SysTick->CTRL = 0;
    SCB->ICSR = SCB_ICSR_PENDSTCLR_Msk;
    __disable_irq();
    for (uint32_t i = 0; i < sizeof(NVIC->ICER) / sizeof(NVIC->ICER[0]); i++) {
        NVIC->ICER[i] = 0xFFFFFFFFu;
        NVIC->ICPR[i] = 0xFFFFFFFFu;
    }
    if (SCB->CCR & SCB_CCR_DC_Msk)
        SCB_CleanDCache();
    if (SCB->CCR & SCB_CCR_IC_Msk)
        SCB_InvalidateICache();
    const uint32_t *v = (const uint32_t *)base;
    SCB->VTOR = base;
    __DSB();
    __ISB();
    uint32_t sp = v[0], pc = v[1];
    __asm volatile(
        "movs r2, #0     \n"
        "msr  msplim, r2 \n"
        "msr  msp, %0    \n"
        "cpsie i         \n"
        "bx   %1         \n" ::"r"(sp), "r"(pc) : "r2", "memory");
    while (1) {
    }
}

static void fsbl_main(void)
{
    __HAL_RCC_GPIOE_CLK_ENABLE();
    GPIO_InitTypeDef g = {0};
    GPIOE->BSRR = (uint32_t)PH_PINS << 16;
    g.Pin = PH_PINS;
    g.Mode = GPIO_MODE_OUTPUT_PP;
    g.Pull = GPIO_NOPULL;
    g.Speed = GPIO_SPEED_FREQ_LOW;
    HAL_GPIO_Init(GPIOE, &g);
    code(6);

    HAL_Init();
    clocks_to_hsi();

    /* XSPI I/O 管理器的時脈：ST 的 BSP 只在 PSRAM（XSPI1）的 MspInit 裡打開；量測韌體先初始化 PSRAM 所以沒事，
     * FSBL 只用 NOR，要自己開，不然 XSPI2 的命令一直忙碌、逾時（2026-12-22 板上遇到） */
    __HAL_RCC_XSPIM_CLK_ENABLE();
    BSP_XSPI_NOR_Init_t f;
    f.InterfaceMode = MX66UW1G45G_OPI_MODE;
    f.TransferRate = MX66UW1G45G_DTR_TRANSFER;
    if (BSP_XSPI_NOR_Init(0, &f) != BSP_ERROR_NONE)
        fail(1);
    if (BSP_XSPI_NOR_EnableMemoryMappedMode(0) != BSP_ERROR_NONE)
        fail(2);

    app_hdr_t h;
    memcpy(&h, (const void *)BOOT_APP_FLASH, sizeof(h));
    if (h.magic != APP_MAGIC || h.load != BOOT_APP_LOAD || h.size == 0u || h.size > BOOT_APP_MAX)
        fail(3);
    memcpy((void *)h.load, (const uint8_t *)BOOT_APP_FLASH + sizeof(app_hdr_t), h.size);
    if (boot_crc32((const uint8_t *)h.load, h.size) != h.crc32)
        fail(4);

    bench_cmd_t c;
    memset(&c, 0, sizeof(c));
    c.magic = CMD_MAGIC;
    c.mode = MODE_SCHED;
    memcpy(BENCH_IN, &c, sizeof(c));

    BSP_XSPI_NOR_DeInit(0);
    code(0);
    jump(h.load);
}

void fsbl_start(void)
{
    __disable_irq();
    SCB->VTOR = (uint32_t)g_pfnVectors;
    for (uint32_t i = 0; i < sizeof(NVIC->ICER) / sizeof(NVIC->ICER[0]); i++) {
        NVIC->ICER[i] = 0xFFFFFFFFu;   /* 開機 ROM 留下 IRQ 139 啟用、LPTIM4 待處理（ST NPU_Validation 的註解） */
        NVIC->ICPR[i] = 0xFFFFFFFFu;
    }
    for (uint32_t *p = &_sbss; p < &_ebss; p++)
        *p = 0u;
    SystemInit();                       /* FPU、補償單元、XSPI2／XSPIM／TIM2 重置；VTOR = g_pfnVectors */
    SCB->VTOR = (uint32_t)g_pfnVectors;
    __DSB();
    __ISB();
    __enable_irq();
    fsbl_main();
    fault();
}
