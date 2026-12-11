# 閘門 C 程式（STM32N6 板上用；P4）

純量 C（C11），板上用 `-O2 -mcpu=cortex-m55+nomve+nodsp -mthumb -mfloat-abi=hard -ffp-contract=off` 編譯：不用 Helium（MVE）、不用 DSP 打包 SIMD 指令。
`n6/host/build.sh` 用同樣的旗標交叉編譯並反組譯檢查（`n6/host/build/xcheck.txt`），也編出 PC 對照用的 DLL。

| 檔案 | 內容 | 和 PC 版的關係 |
|---|---|---|
| `gate_img.h` | 影像存取（板上 RGB888，PC 測試 Y8）、亮度公式、popcount | 亮度 = cv2.COLOR_RGB2GRAY（對全部 2^24 種顏色驗證相同） |
| `census.c/.h` | 框邊帶狀區域挑點（Sobel L1、貪婪最小距離）、5×5 census、Hamming 判斷 | 和 `gate_sim/census.py` 逐位元相同 |
| `diff16.c/.h` | 16×16 區塊平均、變化格數、比例門檻轉整數、框外遮罩 | 和快取 `small16.npy`、`DiffMemo` 逐位元相同 |
| `statues.c/.h` | 160×160 降採樣、前後幀差、4 連通最大區域 | 和快取 `statues.npz` 逐位元相同 |
| `policy.c/.h` | every／fixed_skip／fixed_skip_E／frame_diff_T／C+D* 的逐幀決策 | 和 `gate_sim/esl/engine.py` 逐幀相同 |
| `kalman.c/.h` | kalman 對照組（double） | 和 `gate_sim/methods/kalman.py` 的呼叫與原因相同 |
| `lk.c/.h` | 金字塔 LK（照 OpenCV 4.x 移植，含 pyrDown、Scharr） | pyrDown、Scharr 和 OpenCV 逐位元相同；追蹤狀態相同、座標差 < 0.005 px |
| `orb_kernels.c/.h` | FAST-9、Harris、IC angle、雙線性縮小、NCC（最小核心，量單位成本） | FAST 角點和 cv2.FAST 相同；其他不驗證（計畫書 4.3） |

對照結果：`results/n6/P4_gates_host.md`（由 `scripts/n6/p4_gate_check.py` 產生）；快速版測試：`tests/test_n6_gates.py`。

板上使用方式（每幀）：`r = policy_step(&p, frame)`；`r != 0` 時跑偵測器，再 `policy_keyframe(&p, frame, boxes, n)`。
census 挑點需要 `CENSUS_MAX_BAND` 個 uint32 的暫存（128 KB），只在呼叫幀用。
