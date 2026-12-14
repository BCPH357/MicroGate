# E2 補充：VIGIL 閘門的板上成本（STM32N6570-DK，CPU 800 MHz、NPU 1 GHz）

由 `python scripts/n6/vigil_bench.py all --model adapt_ami_f0_s42` 產生。閘門 = `adapt_ami_f0_s42`（stedgeai 4.1，int8，`cache/n6_build/gen_vigil/out`）；CPU 部分 `n6/gates/vigil_gate.c`（純量，`-O2 -mcpu=cortex-m55+nomve+nodsp`），量測程式 `n6/fw_vigil/app/vbench.c`。每幀從冷快取開始，縮圖 → 組輸入 → 快取同步 → NPU → 線性層一條龍。

## 單位成本（每幀，µs）

| 資料集 | 項目 | 幀數 | 平均 | P95 | 最大 | 實際讀取（L1 refill × 32 B） |
|---|---|---|---|---|---|---|
| ami | VIGIL 縮圖 320→80（CPU，4×4 整數平均） | 486.0 | 1607.44 | 1607.65 | 1607.74 | 326,984 B |
| ami | VIGIL 組 NPU 輸入 80×80×6（目前幀＋差） | 486.0 | 314.80 | 317.27 | 319.13 | 0 B |
| ami | VIGIL NPU 前快取同步 | 486.0 | 18.72 | 18.90 | 19.18 | 0 B |
| ami | VIGIL NPU 推論（卷積段＋池化） | 486.0 | 268.53 | 268.58 | 271.62 | 0 B |
| ami | VIGIL 線性層（反量化＋64 維內積） | 486.0 | 1.74 | 1.74 | 2.02 | 0 B |
| ami | 16×16 差分只比對（縮圖已在記憶體） | 486.0 | 6.03 | 6.03 | 6.27 | 0 B |
| ami | Statues 縮圖之後（相減＋4 連通，不提早結束） | 486.0 | 721.30 | 759.62 | 762.62 | 0 B |

VIGIL 每幀閘門合計（縮圖＋組輸入＋同步＋NPU＋線性層）：ami 2211.2 µs；「硬體免費縮圖」情境（去掉縮圖）：ami 603.8 µs。

## 板上和 PC 比對

| 資料集 | 片段 | 影片＠起始幀 | 幀數 | 80×80 縮圖雜湊相同 | 和 PC rgb80 快取相同 | NPU 輸出 int8 相同比例 | 最大差（int8 單位） | z 最大差 | z 平均差 | z 標準差（PC） |
|---|---|---|---|---|---|---|---|---|---|---|
| ami | 0 | IS1001a.Closeup4@10800 | 162 | 162/162 | 是 | 87.8% | 1 | 0.0588 | 0.0172 | 1.821 |
| ami | 1 | ES2005b.Closeup2@4325 | 162 | 162/162 | 是 | 88.1% | 1 | 0.0683 | 0.0169 | 1.401 |
| ami | 2 | ES2008c.Closeup2@13825 | 162 | 162/162 | 是 | 90.2% | 1 | 0.0447 | 0.0123 | 1.343 |

PC 端 = onnxruntime 跑同一個 int8 QDQ 模型（`backbone_int8.onnx`），輸出再量化成板上的 int8 刻度比較。

反組譯檢查（`results/n6/E2_vigil/disasm_check.txt`）：n6/gates/{diff16,statues,vigil_gate}.c 與 n6/fw_vigil/app/*.c（-O2 -mcpu=cortex-m55+nomve+nodsp）：1259 道指令，Helium／DSP 打包 SIMD 指令 0 道

## 編譯報告摘要

```
	npuRAM3    [0x34200000 - 0x34270000]:          0  B /    448.000 kB  (  0.00 % used) -- weights:          0  B (  0.00 % used)  activations:          0  B (  0.00 % used)
	npuRAM4    [0x34270000 - 0x342E0000]:          0  B /    448.000 kB  (  0.00 % used) -- weights:          0  B (  0.00 % used)  activations:          0  B (  0.00 % used)
	npuRAM5    [0x342E0000 - 0x34350000]:     62.500 kB /    448.000 kB  ( 13.95 % used) -- weights:          0  B (  0.00 % used)  activations:     62.500 kB ( 13.95 % used)
	npuRAM6    [0x34350000 - 0x343C0000]:          0  B /    448.000 kB  (  0.00 % used) -- weights:          0  B (  0.00 % used)  activations:          0  B (  0.00 % used)
	octoFlash  [0x77C00000 - 0x77D00000]:     23.344 kB /      1.000 MB  (  2.28 % used) -- weights:     23.344 kB (  2.28 % used)  activations:          0  B (  0.00 % used)
Total:                                            85.844 kB                                  -- weights:     23.344 kB                  activations:     62.500 kB                   
	Input [0]:     37.500 kB
	npuRAM5    [0x342E0000 - 0x34350000]: 0x342E0000-0x342EFA00
	octoFlash  [0x77C00000 - 0x77D00000]: 0x77C00000-0x77C05D60
Total number of epochs                               4
>> pure software (SW) epochs                         0
>> hybrid epochs (using both software and hardware)  0
>> pure hardware (HW or EC) epochs                   4  (implemented in 1 epoch controller blobs/meta epochs)
| epochs    2 -> 5 |  EC  |         |
```
