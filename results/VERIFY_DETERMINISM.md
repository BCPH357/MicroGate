# 平行結果的確定性驗證

**為什麼要做**：這台機器在跑實驗時，Python 行程會隨機異常結束（access violation、unknown opcode、numpy 內部錯誤，詳見 REPORT.md 的「執行環境問題」）。
所有計算都是確定性的，所以把平行跑出來的影片結果，拿到單一行程重算一次、逐欄比對，就能確認當機有沒有悄悄改到數字。

**方法**：`scripts/verify_determinism.py` 重算指定影片的全部方法 × 參數 × fps（每支 4512 列），
依 (fps, method, params) 對齊後比較所有數值欄位與文字欄位。

| 資料集 | 影片 | 列數 | 數值欄位最大絕對差 | 完全相同? | 來源 |
|---|---|---|---|---|---|
| synthetic | pan_s040 | 4512 | 0.0 | 是 | 隨機抽樣 seed=0 |
| mcd_rppg | 1305_FullHDwebcam_before | 4512 | 0.0 | 是 | 隨機抽樣 seed=0 |
| mcd_rppg | 8768_FullHDwebcam_before | 4512 | 0.0 | 是 | 隨機抽樣 seed=0 |
| synthetic | static_s000 | 4512 | 0.0 | 是 | 隨機抽樣 seed=0 |
| mcd_rppg | 1115_FullHDwebcam_before | 4512 | 0.0 | 是 | 隨機抽樣 seed=1 |
| mcd_rppg | 1610_FullHDwebcam_after | 4512 | 0.0 | 是 | seed=1 抽到、因驗證行程當掉而改為逐支驗證 |
| mcd_rppg | 5441_FullHDwebcam_before | 4512 | 0.0 | 是 | 同上 |
| synthetic | cutin_s000 | 4512 | 0.0 | 是 | 同上 |
| mcd_rppg | 7176_FullHDwebcam_before | 4512 | 0.0 | 是 | 同上；這支是用 `--split`（拆成方法組 × fps）跑出來的 |

- seed=0 的驗證行程在第 5 支影片時異常結束；seed=1 的在第 2 支時異常結束（`cannot reshape array of size 2 into shape (4)`，同樣是記憶體錯誤的症狀）。
  之後改成每支影片一個行程、失敗就重跑。
- 7176 第一次比對時「最大差 42029」，原因是 `--split` 寫出的列順序不同、驗證程式按位置比；改成依鍵值對齊後完全相同。

**結論**：抽驗的 9 支影片（6 支 MCD-rPPG、3 段合成）全部逐欄完全相同。目前看到的錯誤都以「行程當掉 / 丟例外」的形式出現，
沒有發現「跑完但數字被改掉」的情形。這不能證明 126 支影片全部正確，但支持用這批結果下結論。
