# 合成片段回歸測試（不進主文）

由 `scripts/esl/synthetic_regression.py` 產生；逐片段：`results/esl/regression_synthetic.csv`。

設定 = ChokePoint 以偵測器為參考、主要目標、加限制時第 0 折留出用的設定：

- fixed (best of fixed_skip / fixed_skip_E)：cfg 21
- frame_diff + 逾時 N：cfg 110238
- Statues-style + 逾時 N：cfg 110457
- orb_ncc：cfg 109985
- D*：cfg 231
- O+D*：cfg 2059
- census A：cfg 6033
- C+D*：cfg 53331
- census B：cfg 95445
- census v2：cfg 10001359

| 片段類型 | 方法 | 片段數 | 通過 | 呼叫率 | 內容觸發 | 延遲（進場 / 第二張臉） | 上限 |
|---|---|---|---|---|---|---|---|
| cutin | fixed (best of fixed_skip / fixed_skip_E) | 3 | 3/3 | 0.344 | — | [0, 0, 0] | 29 |
| cutin | frame_diff + 逾時 N | 3 | 3/3 | 0.033 | — | [0, 0, 0] | 29 |
| cutin | Statues-style + 逾時 N | 3 | 3/3 | 0.250 | — | [0, 0, 0] | 3 |
| cutin | orb_ncc | 3 | 3/3 | 0.033 | — | [0, 0, 0] | 29 |
| cutin | D* | 3 | 3/3 | 0.344 | — | [0, 0, 0] | 29 |
| cutin | O+D* | 3 | 3/3 | 0.178 | — | [0, 0, 0] | 29 |
| cutin | census A | 3 | 3/3 | 0.033 | 0 | [0, 0, 0] | 29 |
| cutin | C+D* | 3 | 3/3 | 0.033 | 0 | [0, 0, 0] | 29 |
| cutin | census B | 3 | 3/3 | 0.033 | 0 | [0, 0, 0] | 29 |
| cutin | census v2 | 3 | 3/3 | 0.033 | 0 | [0, 0, 0] | 29 |
| enter | fixed (best of fixed_skip / fixed_skip_E) | 3 | 3/3 | 0.364 | — | [8, 8, 7] | 29 |
| enter | frame_diff + 逾時 N | 3 | 3/3 | 0.172 | — | [0, 0, 0] | 29 |
| enter | Statues-style + 逾時 N | 3 | 3/3 | 0.471 | — | [0, 0, 0] | 3 |
| enter | orb_ncc | 3 | 3/3 | 0.033 | — | [8, 8, 7] | 29 |
| enter | D* | 3 | 3/3 | 0.388 | — | [0, 0, 0] | 29 |
| enter | O+D* | 3 | 3/3 | 0.321 | — | [0, 0, 0] | 29 |
| enter | census A | 3 | 3/3 | 0.139 | 80 | [8, 8, 7] | 29 |
| enter | C+D* | 3 | 3/3 | 0.163 | 105 | [0, 0, 0] | 29 |
| enter | census B | 3 | 3/3 | 0.171 | 110 | [0, 0, 0] | 29 |
| enter | census v2 | 3 | 3/3 | 0.183 | 50 | [0, 0, 0] | 29 |
| pan | fixed (best of fixed_skip / fixed_skip_E) | 3 | 3/3 | 0.500 | — |  | 29 |
| pan | frame_diff + 逾時 N | 3 | 3/3 | 0.051 | — |  | 29 |
| pan | Statues-style + 逾時 N | 3 | 3/3 | 0.253 | — |  | 3 |
| pan | orb_ncc | 3 | 3/3 | 0.033 | — |  | 29 |
| pan | D* | 3 | 3/3 | 0.500 | — |  | 29 |
| pan | O+D* | 3 | 3/3 | 0.253 | — |  | 29 |
| pan | census A | 3 | 3/3 | 0.062 | 25 |  | 29 |
| pan | C+D* | 3 | 3/3 | 0.062 | 25 |  | 29 |
| pan | census B | 3 | 3/3 | 0.062 | 25 |  | 29 |
| pan | census v2 | 3 | 3/3 | 0.062 | 25 |  | 29 |
| second | fixed (best of fixed_skip / fixed_skip_E) | 12 | 12/12 | 0.501 | — |  / [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] | 29 |
| second | frame_diff + 逾時 N | 12 | 12/12 | 0.088 | — |  / [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] | 29 |
| second | Statues-style + 逾時 N | 12 | 12/12 | 0.283 | — |  / [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] | 3 |
| second | orb_ncc | 12 | 12/12 | 0.042 | — |  / [0, 14, 2, 0, 0, 14, 2, 0, 0, 13, 1, 0] | 29 |
| second | D* | 12 | 12/12 | 0.501 | — |  / [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] | 29 |
| second | O+D* | 12 | 12/12 | 0.266 | — |  / [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] | 29 |
| second | census A | 12 | 12/12 | 0.079 | 147 |  / [0, 14, 2, 0, 0, 14, 2, 0, 0, 13, 1, 0] | 29 |
| second | C+D* | 12 | 12/12 | 0.079 | 147 |  / [0, 14, 2, 0, 0, 14, 2, 0, 0, 13, 1, 0] | 29 |
| second | census B | 12 | 12/12 | 0.086 | 177 |  / [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] | 29 |
| second | census v2 | 12 | 12/12 | 0.099 | 88 |  / [0, 14, 2, 0, 0, 14, 2, 0, 0, 13, 1, 0] | 29 |
| static_noise | fixed (best of fixed_skip / fixed_skip_E) | 3 | 3/3 | 0.500 | — |  | 29 |
| static_noise | frame_diff + 逾時 N | 3 | 3/3 | 0.035 | — |  | 29 |
| static_noise | Statues-style + 逾時 N | 3 | 3/3 | 0.250 | — |  | 3 |
| static_noise | orb_ncc | 3 | 3/3 | 0.035 | — |  | 29 |
| static_noise | D* | 3 | 3/3 | 0.500 | — |  | 29 |
| static_noise | O+D* | 3 | 3/3 | 0.250 | — |  | 29 |
| static_noise | census A | 3 | 3/3 | 0.035 | 0 |  | 29 |
| static_noise | C+D* | 3 | 3/3 | 0.035 | 0 |  | 29 |
| static_noise | census B | 3 | 3/3 | 0.035 | 0 |  | 29 |
| static_noise | census v2 | 3 | 3/3 | 0.035 | 0 |  | 29 |
| static | fixed (best of fixed_skip / fixed_skip_E) | 3 | 3/3 | 0.500 | — |  | 29 |
| static | frame_diff + 逾時 N | 3 | 3/3 | 0.035 | — |  | 29 |
| static | Statues-style + 逾時 N | 3 | 3/3 | 0.250 | — |  | 3 |
| static | orb_ncc | 3 | 3/3 | 0.035 | — |  | 29 |
| static | D* | 3 | 3/3 | 0.500 | — |  | 29 |
| static | O+D* | 3 | 3/3 | 0.250 | — |  | 29 |
| static | census A | 3 | 3/3 | 0.035 | 0 |  | 29 |
| static | C+D* | 3 | 3/3 | 0.035 | 0 |  | 29 |
| static | census B | 3 | 3/3 | 0.035 | 0 |  | 29 |
| static | census v2 | 3 | 3/3 | 0.035 | 0 |  | 29 |
