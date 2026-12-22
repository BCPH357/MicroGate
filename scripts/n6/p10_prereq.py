"""P10 前置（計畫書 4.6.0）的板上檢查。在除錯器下跑（量測時才脫離除錯器）。

  pwrtest：韌體自我測試（MODE_PWRTEST）
    - TIM2 頻率（和 DWT 對照）、WFI 期間 DWT 有沒有在數
    - GPIO 階段標記寫入 0–7 後從 IDR 讀回
    - SysTick 暫停、TIM2 比較中斷喚醒的 50 個時間槽延遲
    - DMA 搬影格和 CPU 複製逐位元組比對（目前 flash 裡那個資料集的每段片段 × 3 幀）
  a4：決策一致性檢查（4.6.0 最後一項）
    - P10 路徑（DMA 搬影格、TIM2 每幀喚醒、SysTick 暫停、GPIO 標記）重跑 E4：每個資料集 3 段片段 × 6 個方法 × 3 次重播，
      設定、片段、payload 和 P9 的 E4 完全相同（scripts/n6/p9_e4.py）
    - 和既有 E4 紀錄（results/n6/E4_logs/）比：呼叫序列逐幀、呼叫幀的框逐位元、3 次重播決策相同；
      閘門、NPU 時間和既有 E4（及 E1、E2）對照；搬影格時間、時間槽延遲另報

  hold：持續負載（MODE_PWRHOLD，2026-12-22 加）：量程檢查（B2）、和電表比（B4）、量標記線電壓
    - kind 0 = 閒置 WFI，整段固定階段碼（--code 7 = 三條線都高，用電表量 CN11 pin 4/6/7 對 GND）
    - kind 1 = 偵測器連續跑（最重的持續負載）；kind 2 = 每幀都跑（依片段幀率，DMA＋偵測器）
    - 同時用 scripts/n6/p10_logger.py record 錄 INA226，再用 p10_power.py range 看

  .venv/Scripts/python.exe scripts/n6/p10_prereq.py pwrtest
  .venv/Scripts/python.exe scripts/n6/p10_prereq.py a4 [--datasets ami vw300] [--methods ...]
  .venv/Scripts/python.exe scripts/n6/p10_prereq.py hold --kind 1 --seconds 60 [--clip 0] [--code 0] [--tag range_det]
→ results/n6/P10_prereq/（hold → results/n6/P10_bench/hold_<tag>.json）
"""
from __future__ import annotations

import argparse
import hashlib
import json
import struct
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import n6_bench as B  # noqa: E402
import p9_e4 as P9  # noqa: E402
from n6_common import OUT, ROOT, flash_meta  # noqa: E402

from gate_sim.config import load_config  # noqa: E402
from gate_sim.esl.events import all_rows  # noqa: E402

DST = OUT / "P10_prereq"
LOGS = DST / "E4p_logs"
MODE_PWRTEST = 10
MODE_PWRHOLD = 11
P10_FLAG = 1
HDR = struct.Struct("<8I8I8I")          # pwrtest_hdr_t：24 個 u32
DREC = struct.Struct("<HH4Ii")          # dmatest_rec_t
PH_NAMES = ["IDLE", "DMA", "GATE", "DET", "VIGIL_NPU", "AUX", "RSV", "SYNC"]


def current_flash_ds() -> str:
    return json.loads(B.STATE.read_text())["ds"]


def pwrtest() -> dict:
    DST.mkdir(parents=True, exist_ok=True)
    B.build()
    res, data = B.run(MODE_PWRTEST, [], tag="p10_pwrtest", timeout=600)
    assert res["status"] == 1, res
    assert res["info"][0] == HDR.size and res["rec_bytes"] == DREC.size, (res["info"][0], res["rec_bytes"])
    h = HDR.unpack_from(data, 0)
    keys = ["tim_hz", "timg_hz", "tim_psc", "tim_arr", "cal_cyc", "cal_tick", "wfi_cyc", "wfi_tick"]
    out = dict(zip(keys, h[:8]))
    out["gpio_readback"] = list(h[8:16])
    out.update(dict(zip(["pace_n", "pace_late_max", "pace_late_sum", "_rsv", "dma_init_ok", "n_dma", "systick_ctrl_in",
                         "systick_ctrl_after"], h[16:24])))
    out.pop("_rsv")
    cpu = res["cpu_hz"]
    out["cpu_hz"] = cpu
    out["tim_hz_measured"] = out["cal_tick"] * cpu / out["cal_cyc"]
    out["wfi_dwt_over_tim"] = (out["wfi_cyc"] / cpu) / (out["wfi_tick"] / out["tim_hz"])
    out["pace_late_max_us"] = out["pace_late_max"] / out["tim_hz"] * 1e6
    out["pace_late_mean_us"] = out["pace_late_sum"] / max(out["pace_n"], 1) / out["tim_hz"] * 1e6
    out["gpio_ok"] = out["gpio_readback"] == list(range(8))
    rows = []
    for i in range(res["n_rec"]):
        clip, frame, mm, dt, dc, cc, rc = DREC.unpack_from(data, HDR.size + i * DREC.size)
        rows.append(dict(clip=clip, frame=frame, rc=rc, mismatch_bytes=mm, dma_us=dt / out["tim_hz"] * 1e6,
                         dma_dwt_us=dc / cpu * 1e6, cpu_copy_us=cc / cpu * 1e6))
    df = pd.DataFrame(rows)
    ds = current_flash_ds()
    df.insert(0, "dataset", ds)
    df.to_csv(DST / f"pwrtest_dma_{ds}.csv", index=False)
    out["dataset_in_flash"] = ds
    out["dma_all_identical"] = bool((df.mismatch_bytes == 0).all() and (df.rc == 0).all())
    out["dma_errors"] = res["err"]
    out["wall_s"] = res["wall_s"]
    out["elf_sha256"] = hashlib.sha256(B.ELF.read_bytes()).hexdigest()
    (DST / f"pwrtest_{ds}.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    print(json.dumps(out, indent=1, default=float))
    print(df.to_string(index=False))
    return out


def parse_p10(res, data):
    df, boxes = P9.parse(res, data)
    tl, tld = [], []
    for i in range(res["n_rec"]):
        v = P9.REC.unpack_from(data, i * P9.REC.size)
        tl.append(v[65])
        tld.append(v[66])
    df["tim_late"] = tl
    df["tim_load"] = tld
    return df, boxes


def a4(datasets, methods) -> pd.DataFrame:
    cfg = load_config([str(ROOT / c) for c in P9.CFGS])
    B.build()
    LOGS.mkdir(parents=True, exist_ok=True)
    rows = []
    for ds in datasets:
        B.flash_clips(ds)
        ref = dict(np.load(OUT / "P5_reference" / f"{ds}.npz"))
        pa = OUT / "P5_reference" / f"{ds}_census_A.npz"
        if pa.exists():
            with np.load(pa) as z:
                ref.update({k: v for k, v in z.items() if k != "n_clips"})
        tab = all_rows(cfg, ds)
        meta = flash_meta(ds)["clips"]
        for c in range(int(ref["n_clips"])):
            T = int(meta[c]["n_frames"])
            for m in [x for x in P9.METHODS if x in methods]:
                mt = m.replace("+", "p").replace("*", "s")
                tag = f"e4p_{ds}_c{c}_{mt}"
                cid = int(ref[f"c{c}_{m}_cfg"])
                if m == "orb_ncc":
                    kind = 9
                    pl = bytes(48) + ref[f"c{c}_orb_ncc_called"].astype(np.uint8).tobytes() + \
                        ref[f"c{c}_orb_ncc_reason"].astype(np.uint8).tobytes()
                else:
                    pb, pc = P9.policy_bytes(cfg, tab, cid)
                    kind = int(pc.kind)
                    pl = pb
                res, data = B.run(4, [c, kind, P9.NREP, 1, 0, P10_FLAG], pl, out_bytes=P9.NREP * T * P9.REC.size + 4096,
                                  tag=tag, timeout=1800)
                assert res["status"] == 1, (tag, res)
                df, boxes = parse_p10(res, data)
                df.insert(0, "method", m)
                df.insert(0, "clip", c)
                df.insert(0, "dataset", ds)
                df["cpu_hz"] = res["cpu_hz"]
                df["tim_hz"] = res["info"][6]
                df.to_csv(LOGS / f"{tag}.csv", index=False)
                np.savez_compressed(LOGS / f"{tag}_boxes.npz", **{f"r{r}_t{t}": boxes[i][0] for i, (r, t) in
                                                                  enumerate(zip(df.rep, df.frame)) if df.called.iloc[i]})
                old = pd.read_csv(OUT / "E4_logs" / f"e4_{ds}_c{c}_{mt}.csv")
                with np.load(OUT / "E4_logs" / f"e4_{ds}_c{c}_{mt}_boxes.npz") as z:
                    old_boxes = {k: z[k] for k in z.files}
                rows.append(compare(ds, c, m, T, res, df, boxes, old, old_boxes))
                print(json.dumps(rows[-1], ensure_ascii=False, default=float), flush=True)
    out = pd.DataFrame(rows)
    p = DST / "A4_check.csv"
    if p.exists():
        prev = pd.read_csv(p)
        prev = prev[~(prev.dataset.isin(datasets) & prev.method.isin(methods))]
        out = pd.concat([prev, out], ignore_index=True)
    out.to_csv(p, index=False)
    return out


def compare(ds, c, m, T, res, df, boxes, old, old_boxes) -> dict:
    cpu, thz = res["cpu_hz"], res["info"][6]
    reps = [df[df.rep == r].sort_values("frame") for r in range(P9.NREP)]
    called = [x.called.to_numpy().astype(bool) for x in reps]
    old0 = old[old.rep == 0].sort_values("frame")
    old_called = old0.called.to_numpy().astype(bool)
    # 呼叫幀的框：新紀錄每次重播 vs 既有紀錄第 0 次重播的同一幀
    box_ok = True
    for i, (r, t) in enumerate(zip(df.rep, df.frame)):
        if df.called.iloc[i]:
            k = f"r0_t{int(t)}"
            if k not in old_boxes or not np.array_equal(boxes[i][0], old_boxes[k]):
                box_ok = False
    g = df[df.rep == 0].sort_values("frame")
    gate_new, gate_old = g.t_gate.to_numpy() / cpu * 1e6, old0.t_gate.to_numpy() / cpu * 1e6
    cn, co = g[g.called == 1], old0[old0.called == 1]
    noncall = g.called.to_numpy() == 0
    period_us = 1e6 / float(flash_meta(ds)["clips"][c]["fps"])
    late_us = df.tim_late.to_numpy() / thz * 1e6
    return dict(
        dataset=ds, clip=c, method=m, frames=T, err=res["err"], dma_err=res["info"][8], wall_s=res["wall_s"],
        reps_identical=all(np.array_equal(called[0], x) for x in called[1:]),
        calls=int(called[0].sum()), calls_old=int(old_called.sum()),
        call_seq_mismatch=int(sum((x != old_called).sum() for x in called)),
        call_boxes_match_old=box_ok,
        gate_mean_us=float(gate_new.mean()), gate_mean_us_old=float(gate_old.mean()),
        gate_mean_rel=float(gate_new.mean() / gate_old.mean() - 1) if gate_old.mean() > 0 else float("nan"),
        gate_noncall_median_us=float(np.median(gate_new[noncall])) if noncall.any() else float("nan"),
        gate_noncall_median_us_old=float(np.median(gate_old[noncall])) if noncall.any() else float("nan"),
        npu_b_mean_ms=float(cn.t_b.mean() / cpu * 1e3) if len(cn) else float("nan"),
        npu_b_mean_ms_old=float(co.t_b.mean() / cpu * 1e3) if len(co) else float("nan"),
        det_abc_mean_ms=float((cn.t_a + cn.t_b + cn.t_c).mean() / cpu * 1e3) if len(cn) else float("nan"),
        det_abc_mean_ms_old=float((co.t_a + co.t_b + co.t_c).mean() / cpu * 1e3) if len(co) else float("nan"),
        key_mean_us=float(cn.t_key.mean() / cpu * 1e6) if len(cn) else float("nan"),
        key_mean_us_old=float(co.t_key.mean() / cpu * 1e6) if len(co) else float("nan"),
        load_dma_tim_mean_us=float(df.tim_load.mean() / thz * 1e6),
        load_dma_dwt_mean_us=float(df.t_load.mean() / cpu * 1e6),
        load_cpu_copy_mean_us_old=float(old.t_load.mean() / cpu * 1e6),
        late_mean_us=float(late_us.mean()), late_max_us=float(late_us.max()),
        late_old_mean_us=float(old.late.mean() / cpu * 1e6), late_old_max_us=float(old.late.max() / cpu * 1e6),
        frames_over_period=int((late_us > period_us).sum()),
    )


def hold(kind: int, seconds: int, code: int, clip: int, tag: str, build: bool = True) -> dict:
    dst = OUT / "P10_bench"
    dst.mkdir(parents=True, exist_ok=True)
    if build:
        B.build()
    res, _ = B.run(MODE_PWRHOLD, [kind, seconds, code, clip], tag="p10_hold", timeout=seconds + 600)
    assert res["status"] == 1, res
    i = res["info"]
    thz = i[8]
    out = dict(kind=kind, kind_name=["idle_wfi", "det_continuous", "every_frame", "e5_dma_only"][kind], seconds=seconds, code=code, clip=clip,
               ds=current_flash_ds() if kind else None, n_det=i[3], n_frames=i[4], late_max_us=i[5] / thz * 1e6,
               late_mean_us=i[6] / thz * 1e6, dur_s=i[7] / thz, tim_hz=thz, dma_err=i[9], npu_err=i[10], fps=i[11] / 1000,
               det_per_s=i[3] / (i[7] / thz), err=res["err"], elf_sha256=hashlib.sha256(B.ELF.read_bytes()).hexdigest())
    (dst / f"hold_{tag}.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False))
    return out


def main(argv=None):
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("pwrtest")
    p = sub.add_parser("hold")
    p.add_argument("--kind", type=int, required=True, choices=[0, 1, 2])
    p.add_argument("--seconds", type=int, default=60)
    p.add_argument("--code", type=int, default=0)
    p.add_argument("--clip", type=int, default=0)
    p.add_argument("--tag", default="test")
    p.add_argument("--no-build", action="store_true")
    p = sub.add_parser("a4")
    p.add_argument("--datasets", nargs="*", default=["ami", "vw300"])
    p.add_argument("--methods", nargs="*", default=P9.METHODS)
    a = ap.parse_args(argv)
    if a.cmd == "pwrtest":
        pwrtest()
    elif a.cmd == "hold":
        hold(a.kind, a.seconds, a.code, a.clip, a.tag, build=not a.no_build)
    else:
        a4(a.datasets, a.methods)


if __name__ == "__main__":
    main()
