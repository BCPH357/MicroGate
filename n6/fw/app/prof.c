/* 計時（DWT 週期計數器）與 Cortex-M55 PMU（L1 D-cache refill／access，兩個 16 位元計數器用 CHAIN 鏈成 32 位元）。 */
#include "bench.h"

static uint32_t last32;
static uint64_t acc64;

void prof_init(void)
{
    CoreDebug->DEMCR |= CoreDebug_DEMCR_TRCENA_Msk;
    DWT->CYCCNT = 0;
    DWT->CTRL |= DWT_CTRL_CYCCNTENA_Msk;
    last32 = 0;
    acc64 = 0;
    ARM_PMU_Enable();
    ARM_PMU_Set_EVTYPER(0, ARM_PMU_L1D_CACHE_REFILL);
    ARM_PMU_Set_EVTYPER(1, ARM_PMU_CHAIN);
    ARM_PMU_Set_EVTYPER(2, ARM_PMU_L1D_CACHE);
    ARM_PMU_Set_EVTYPER(3, ARM_PMU_CHAIN);
    ARM_PMU_CNTR_Enable(PMU_CNTENSET_CNT0_ENABLE_Msk | PMU_CNTENSET_CNT1_ENABLE_Msk | PMU_CNTENSET_CNT2_ENABLE_Msk |
                        PMU_CNTENSET_CNT3_ENABLE_Msk);
    ARM_PMU_EVCNTR_ALL_Reset();
}

uint64_t now64(void)
{
    uint32_t c = DWT->CYCCNT;
    acc64 += (uint32_t)(c - last32);
    last32 = c;
    return acc64;
}

void pmu_reset(void) { ARM_PMU_EVCNTR_ALL_Reset(); }

static uint32_t chained(uint32_t lo_idx)
{
    uint32_t hi, lo, hi2;
    do {
        hi = ARM_PMU_Get_EVCNTR(lo_idx + 1);
        lo = ARM_PMU_Get_EVCNTR(lo_idx);
        hi2 = ARM_PMU_Get_EVCNTR(lo_idx + 1);
    } while (hi != hi2);
    return ((hi & 0xFFFFu) << 16) | (lo & 0xFFFFu);
}

uint32_t pmu_refill(void) { return chained(0); }
uint32_t pmu_access(void) { return chained(2); }

void dcache_cold(void)
{
    SCB_CleanInvalidateDCache();
    __DSB();
    __ISB();
}

void wait_until(uint64_t t)
{
    while (now64() < t)
        __WFI();
}
